"""Layer-at-a-time routed covariance collection for Qwen2-MoE and OLMoE.

Only one decoder layer owns GPU covariance accumulators at a time. Hidden
states are passed to the next layer from GPU, CPU, or disk storage; a resumed
in-memory run safely replays completed layers without collecting covariance.
"""

from __future__ import annotations

from copy import deepcopy
import os
import pickle
import resource
import shutil
import sys
import time
import zipfile
from pathlib import Path

import torch
from tqdm import tqdm

FORMAT = "activation-routed-covariance-v2"
LOCO_PROBE_LIMIT = 128


def atomic_torch(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(value, temporary)
    os.replace(temporary, path)


def token_batches(tokenizer, texts, batch_size=8, max_length=512, bucket=True):
    """Tokenize once; bucketing changes only batch order, not token contents."""
    encoded = tokenizer(texts, padding=False, truncation=True, max_length=max_length)
    order = list(range(len(texts)))
    if bucket:
        order.sort(key=lambda i: (len(encoded["input_ids"][i]), i))
    batches = []
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        items = [{"input_ids": encoded["input_ids"][i],
                  "attention_mask": encoded["attention_mask"][i]} for i in indices]
        batch = tokenizer.pad(items, padding=True, return_tensors="pt")
        batches.append({"input_ids": batch["input_ids"],
                        "attention_mask": batch["attention_mask"],
                        "sample_indices": indices})
    return batches


def layer_inputs(backbone, hidden, attention_mask, rotary=None):
    """Mirror both installed Transformers backbones' no-cache decoder inputs."""
    cache_position = torch.arange(hidden.shape[1], dtype=torch.long, device=hidden.device)
    position_ids = cache_position.unsqueeze(0)
    mask = backbone._update_causal_mask(attention_mask.to(hidden.device), hidden,
                                        cache_position, None, False)
    position_embeddings = (rotary or backbone.rotary_emb)(hidden, position_ids)
    return mask, position_ids, cache_position, position_embeddings


def get_execution_device(module):
    hook = getattr(module, "_hf_hook", None)
    hooks = [hook] if hook is not None else []

    while hooks:
        h = hooks.pop(0)
        device = getattr(h, "execution_device", None)

        if device is not None:
            device = (
                torch.device("cuda", device)
                if isinstance(device, int)
                else torch.device(device)
            )
            if device.type != "meta":
                return device

        hooks.extend(getattr(h, "hooks", ()))

    for param in module.parameters():
        if param.device.type != "meta":
            return param.device

    raise RuntimeError(
        "Cannot resolve module execution device"
    )


class RoutedLayerCovariance:
    """FP32 uncentered moments from actual routed expert inputs."""

    def __init__(self, block, *, profile=False, covariance=True, probe_limit=0):
        self.block = block
        self.n_experts = len(block.experts)
        self.profile = profile
        self.covariance = covariance
        self.probe_limit = probe_limit
        self.probes = {}
        self.mask = None
        self.selected = None
        self.sums = {"gate": {}, "down": {}}
        self.counts = {"gate": {}, "down": {}}
        self.events = []
        self.cpu_addmm_seconds = 0.
        self.handles = [block.gate.register_forward_hook(self._router_hook)]
        for expert_id, expert in enumerate(block.experts):
            self.handles.append(expert.gate_proj.register_forward_pre_hook(
                self._input_hook(expert_id, "gate")))
            if covariance:
                self.handles.append(expert.down_proj.register_forward_pre_hook(
                    self._input_hook(expert_id, "down")))

    def begin_batch(self, attention_mask):
        self.mask = attention_mask.reshape(-1).bool()
        self.selected = None

    def _router_hook(self, _module, _inputs, logits):
        selected = torch.topk(torch.softmax(logits.float(), dim=-1),
                              self.block.top_k, dim=-1).indices
        if self.mask is None or self.mask.numel() != selected.shape[0]:
            raise RuntimeError("router output and attention mask have different token counts")
        self.mask = self.mask.to(logits.device)
        self.selected = selected
        current = torch.bincount(selected[self.mask].reshape(-1), minlength=self.n_experts)
        # Accumulate expected totals without reading a CUDA scalar per batch.
        if not hasattr(self, "expected_total"):
            self.expected_total = current.clone()
        else:
            self.expected_total.add_(current)

    def _input_hook(self, expert_id, projection):
        def hook(_module, inputs):
            if self.selected is None:
                raise RuntimeError("expert input arrived before router output")
            _, token = torch.where(self.selected.T == expert_id)
            x = inputs[0]
            if token.numel() != x.shape[0]:
                raise RuntimeError("routed input order differs from router selection")
            valid = self.mask[token].to(x.device)
            x = x[valid].detach()
            if not x.numel():
                return
            if projection == "gate" and self.probe_limit:
                parts = self.probes.setdefault(expert_id, [])
                remaining = self.probe_limit - sum(len(part) for part in parts)
                if remaining > 0:
                    parts.append(x[:remaining].to(device="cpu", dtype=torch.bfloat16, copy=True))
            if not self.covariance:
                return
            x = x.float()
            sums = self.sums[projection]
            if expert_id not in sums:
                sums[expert_id] = torch.zeros(x.shape[1], x.shape[1],
                                             dtype=torch.float32, device=x.device)
                self.counts[projection][expert_id] = 0
            if self.profile and x.is_cuda:
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record(torch.cuda.current_stream(x.device))
                sums[expert_id].addmm_(x.T, x)
                end.record(torch.cuda.current_stream(x.device))
                self.events.append((begin, end))
            else:
                started = time.perf_counter() if self.profile else None
                sums[expert_id].addmm_(x.T, x)
                if started is not None:
                    self.cpu_addmm_seconds += time.perf_counter() - started
            self.counts[projection][expert_id] += x.shape[0]
        return hook

    def snapshot(self):
        if not hasattr(self, "expected_total"):
            raise RuntimeError("no routed batches were observed")
        expected = self.expected_total.cpu().tolist()
        experts = {}
        started = time.perf_counter()
        for expert_id in range(self.n_experts):
            expert = {}
            for projection in ("gate", "down"):
                count = self.counts[projection].get(expert_id, 0)
                if count != expected[expert_id]:
                    raise RuntimeError(f"expert {expert_id} {projection}: "
                                       f"observed {count} routed inputs, expected {expected[expert_id]}")
                if count:
                    covariance = (self.sums[projection][expert_id] / count).cpu()
                else:
                    dim = getattr(self.block.experts[expert_id], projection + "_proj").in_features
                    covariance = torch.zeros(dim, dim, dtype=torch.float32)
                expert[projection] = {"covariance": covariance, "count": count, "probe": None}
            expert["up"] = expert["gate"]
            experts[expert_id] = expert
        transfer_seconds = time.perf_counter() - started
        accumulation_seconds = self.cpu_addmm_seconds
        if self.events:
            torch.cuda.synchronize(self.sums["gate"][next(iter(self.sums["gate"]))].device)
            accumulation_seconds += sum(begin.elapsed_time(end) for begin, end in self.events) / 1000
        return {"format": FORMAT, "experts": experts, "routed_counts": expected,
                "profile": {"covariance_addmm_seconds": accumulation_seconds,
                            "covariance_transfer_seconds": transfer_seconds}}

    def probe_snapshot(self):
        probes = {i: torch.cat(parts) for i, parts in self.probes.items()}
        for i, count in enumerate(self.expected_total.tolist()):
            if min(count, self.probe_limit) != (len(probes[i]) if i in probes else 0):
                raise RuntimeError(f"held-out probe count differs from routed count for expert {i}")
        return probes

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.sums.clear()
        self.probes.clear()
        self.events.clear()
        self.mask = self.selected = self.expected_total = None


def _storage_mode(requested, backbone, batches):
    if requested != "auto":
        return requested
    device = backbone.embed_tokens.weight.device
    bytes_needed = sum(batch["input_ids"].numel() for split in batches.values()
                       for batch in split) * backbone.config.hidden_size * 2
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if free > bytes_needed * 3:
            return "gpu"
    try:
        import psutil
        if psutil.virtual_memory().available > bytes_needed * 4:
            return "cpu"
    except ImportError:
        return "cpu"
    return "disk"


def _hidden_dir(cache_dir, split, layer):
    return cache_dir / "hidden" / split / f"layer_{layer}"


class ReferenceLayerMoments:
    """Keep reference FP64 CPU sums on the same staged decoder execution path."""

    def __init__(self, block, layer, *, profile, covariance, probe_limit):
        from .base_bundle_analysis import StreamingRoutedMoments

        self.layer = layer
        self.collector = (StreamingRoutedMoments(None, [layer], probe_limit=probe_limit,
                                                profile=profile, block=block)
                          if covariance else RoutedLayerCovariance(
                              block, profile=profile, covariance=False, probe_limit=probe_limit))
        self.covariance = covariance

    def begin_batch(self, mask):
        self.collector.begin_batch(mask)

    def snapshot(self):
        self.payload = self.collector.snapshot()[self.layer]
        return {**self.payload, "profile": self.collector.profile}

    def probe_snapshot(self):
        if not self.covariance:
            return self.collector.probe_snapshot()
        return {i: parts["gate"]["probe"] for i, parts in self.payload["experts"].items()
                if parts.get("gate", {}).get("probe") is not None}

    def close(self):
        self.collector.close()


def covariance_complete(path, dimensions):
    """Validate current and legacy shards without paging in covariance matrices."""
    try:
        shard = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        experts = shard["experts"]
        fmt = shard.get("format")
        if fmt not in (None, FORMAT) or not set(experts).issubset(range(len(dimensions))):
            return False
        routed = shard.get("routed_counts")
        if fmt is None:
            routed = shard["coroute"].diagonal().tolist()
        if routed is not None and len(routed) != len(dimensions):
            return False
        for i, (gate, down) in enumerate(dimensions):
            for key, size in (("gate", gate), ("up", gate), ("down", down)):
                entry = experts.get(i, {}).get(key)
                if entry is None and fmt is None and routed[i] == 0:
                    continue
                covariance, count = entry["covariance"], entry["count"]
                if (covariance.shape != (size, size) or covariance.dtype != torch.float32
                        or not isinstance(count, int) or count < 0
                        or count != experts[i]["gate"]["count"]
                        or (routed is not None and count != routed[i])):
                    return False
        return True
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, EOFError, pickle.UnpicklingError, zipfile.BadZipFile):
        return False


def _disk_hidden_paths(directory, batches, width):
    try:
        marker = list(map(int, (directory / "COMPLETE").read_text().split()))
        paths = [directory / f"batch_{i:04d}.pt" for i in range(len(batches))]
        if not marker or marker[0] != len(paths):
            return None
        if len(marker) > 1:
            return paths if marker[1:] == [path.stat().st_size for path in paths] else None
        for path, batch in zip(paths, batches, strict=True):
            hidden = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            if hidden.shape != (*batch["input_ids"].shape, width):
                return None
        return paths
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError, zipfile.BadZipFile):
        return None


@torch.no_grad()
def collect_layerwise(backbone, batches, layers, cache_dir, *, hidden_cache="auto",
                      resume=False, profile=False, progress=print, probe_paths=None, probe_identity=None,
                      layer_device=None, collector_factory=None):
    """Process every batch through layer 0, then layer 1, and so on.

    Completed covariance files are never recomputed on resume. In-memory
    hidden states are safely replayed through completed layers after restart;
    disk mode instead resumes from the last complete hidden shard.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    selected = set(layers)
    if not selected:
        raise ValueError("at least one layer is required")
    mode = _storage_mode(hidden_cache, backbone, batches)
    if mode not in ("gpu", "cpu", "disk"):
        raise ValueError(f"unknown hidden cache mode: {mode}")
    if mode == "gpu" and not torch.cuda.is_available():
        raise ValueError("--hidden-cache gpu requires CUDA")
    dimensions = {index: [(e.gate_proj.in_features, e.down_proj.in_features)
                          for e in backbone.layers[index].mlp.experts] for index in selected}
    target = torch.device(layer_device) if layer_device is not None else None
    rotary = deepcopy(backbone.rotary_emb).to(target) if target is not None else None
    make_collector = collector_factory or (lambda block, _layer, **kw: RoutedLayerCovariance(block, **kw))
    current = {split: None for split in batches}
    starts = dict.fromkeys(batches, 0)
    finished_cov = {
        split: {index for index in selected
                if resume and covariance_complete(cache_dir / f"{split}_layer_{index}.pt", dimensions[index])}
        for split in batches
    }
    if resume:
        for split, split_batches in batches.items():
            pending = (selected - finished_cov[split]) | (set(probe_paths or ()) if split == "heldout" else set())
            if not pending:
                starts[split] = max(selected) + 1
                continue
            for prior in reversed(range(min(pending))):
                cached = _disk_hidden_paths(_hidden_dir(cache_dir, split, prior), split_batches,
                                            backbone.config.hidden_size)
                if cached is not None:
                    current[split], starts[split] = cached, prior + 1
                    break
    profiles = []
    bar = (tqdm(total=(max(selected) + 1) * sum(len(items) for items in batches.values()),
                desc="[calibrate]", unit="batch", dynamic_ncols=True,
                disable=not sys.stderr.isatty())
           if progress is print else None)
    for layer_idx in range(max(selected) + 1):
        home = backbone.layers[layer_idx]
        layer = None
        next_hidden = {}
        for split, split_batches in batches.items():
            if layer_idx < starts[split]:
                next_hidden[split] = current[split]
                if bar is not None:
                    bar.update(len(split_batches))
                continue
            cov_path = cache_dir / f"{split}_layer_{layer_idx}.pt"
            completed_cov = layer_idx not in selected or layer_idx in finished_cov[split]
            probe_path = (probe_paths or {}).get(layer_idx) if split == "heldout" else None
            output_dir = _hidden_dir(cache_dir, split, layer_idx)
            ready_hidden = (_disk_hidden_paths(output_dir, split_batches, backbone.config.hidden_size)
                            if mode == "disk" and resume else None)
            if ready_hidden is not None and completed_cov and probe_path is None:
                next_hidden[split] = ready_hidden
                if bar is not None:
                    bar.set_description_str(f"[calibrate] {split} layer {layer_idx}", refresh=False)
                    bar.update(len(split_batches))
                else:
                    progress(f"[calibrate] {split} layer {layer_idx}: resumed hidden state")
                continue
            stage_seconds = 0.
            if layer is None:
                started = time.perf_counter()
                home_device = get_execution_device(home)
                layer = (deepcopy(home).to(target) if target is not None and
                         (home_device.type != target.type or
                          (target.index is not None and home_device != target)) else home)
                device = get_execution_device(layer)
                stage_seconds = time.perf_counter() - started
            collector = (make_collector(layer.mlp, layer_idx, profile=profile, covariance=not completed_cov,
                                              probe_limit=LOCO_PROBE_LIMIT if probe_path else 0)
                         if not completed_cov or probe_path is not None else None)
            if mode == "disk":
                shutil.rmtree(output_dir, ignore_errors=True)
                output_dir.mkdir(parents=True)
            outputs = []
            forward_seconds = cache_seconds = 0.
            wall_started = time.perf_counter()
            forward_events = []
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            try:
                if bar is not None:
                    bar.set_description_str(f"[calibrate] {split} layer {layer_idx}", refresh=False)
                for batch_id, batch in enumerate(split_batches):
                    if current[split] is None:
                        embedding_device = get_execution_device(backbone.embed_tokens)
                        hidden = backbone.embed_tokens(batch["input_ids"].to(embedding_device))
                    else:
                        prior = current[split][batch_id]
                        hidden = (torch.load(prior, map_location="cpu", weights_only=True)
                                  if isinstance(prior, Path) else prior)
                        del prior
                    hidden = hidden.to(device)
                    attention_mask, position_ids, cache_position, position_embeddings = (
                        layer_inputs(backbone, hidden, batch["attention_mask"], rotary))
                    if collector is not None:
                        collector.begin_batch(batch["attention_mask"])
                    timed_cuda = profile and device.type == "cuda"
                    if timed_cuda:
                        begin = torch.cuda.Event(enable_timing=True)
                        begin.record(torch.cuda.current_stream(device))
                    started = time.perf_counter()
                    output = layer(hidden, attention_mask=attention_mask,
                                   position_ids=position_ids, past_key_value=None,
                                   output_attentions=False, output_router_logits=False,
                                   use_cache=False, cache_position=cache_position,
                                   position_embeddings=position_embeddings)[0].detach()
                    if timed_cuda:
                        end = torch.cuda.Event(enable_timing=True)
                        end.record(torch.cuda.current_stream(device))
                        forward_events.append((begin, end))
                    else:
                        forward_seconds += time.perf_counter() - started
                    started = time.perf_counter()
                    if mode == "disk":
                        path = output_dir / f"batch_{batch_id:04d}.pt"
                        atomic_torch(path, output.cpu())
                        outputs.append(path)
                    elif mode == "cpu":
                        outputs.append(output.cpu())
                    else:
                        outputs.append(output if output.is_cuda else output.to("cuda"))
                    cache_seconds += time.perf_counter() - started
                    del hidden, attention_mask, position_ids, cache_position, position_embeddings, output
                    if bar is not None:
                        bar.update(1)
                    else:
                        progress(f"[calibrate] {split} layer {layer_idx}: "
                                 f"{batch_id + 1}/{len(split_batches)}", flush=True)
                snapshot = collector.snapshot() if not completed_cov else None
                if snapshot is not None:
                    atomic_torch(cov_path, snapshot)
                if probe_path is not None:
                    atomic_torch(probe_path, {"identity": probe_identity, "layer": layer_idx,
                                             "probes": collector.probe_snapshot()})
                if mode == "disk":
                    marker = output_dir / "COMPLETE"
                    pending = marker.with_suffix(".tmp")
                    sizes = [p.stat().st_size for p in outputs]
                    pending.write_text(" ".join(map(str, [len(outputs), *sizes])))
                    os.replace(pending, marker)
                next_hidden[split] = outputs
                hidden_bytes = (sum(path.stat().st_size for path in outputs)
                                if mode == "disk" else
                                sum(tensor.numel() * tensor.element_size() for tensor in outputs))
                if forward_events:
                    forward_events[-1][1].synchronize()
                    forward_seconds = sum(begin.elapsed_time(end) for begin, end in forward_events) / 1000
                profiles.append({"split": split, "layer": layer_idx,
                                 "execution_device": str(device), "layer_transfer_seconds": stage_seconds,
                                 "wall_seconds": time.perf_counter() - wall_started,
                                 "covariance_reused": completed_cov,
                                 "forward_seconds": forward_seconds,
                                 "hidden_cache_seconds": cache_seconds,
                                 "hidden_cache_bytes": hidden_bytes,
                                 "cpu_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                                 "covariance_addmm_seconds": (snapshot["profile"]["covariance_addmm_seconds"]
                                                               if snapshot else 0.),
                                 "covariance_transfer_seconds": (snapshot["profile"]["covariance_transfer_seconds"]
                                                                  if snapshot else 0.),
                                 "gpu_peak_allocated_bytes": ([torch.cuda.max_memory_allocated(device)]
                                                              if device.type == "cuda" else []),
                                 "gpu_peak_reserved_bytes": ([torch.cuda.max_memory_reserved(device)]
                                                             if device.type == "cuda" else [])})
            finally:
                if collector is not None:
                    collector.close()
            del collector, snapshot
            current[split] = None
            if mode == "disk" and layer_idx > 0:
                # The preceding shard is no longer needed after this split's
                # next layer has completed and its output is durable.
                shutil.rmtree(_hidden_dir(cache_dir, split, layer_idx - 1), ignore_errors=True)
        current = next_hidden
        del layer
    if bar is not None:
        bar.close()
    return profiles, mode
