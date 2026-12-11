"""Read-only comparisons for Direct GPA and previously published experiments."""
import json
from collections import defaultdict
from itertools import combinations

import numpy as np

import run_global_expert_alignment as base
from rescode.qjl.global_expert_alignment import PROJECTIONS

BASELINES = ("original", "none", "permutation", "gpa256", "gpafull")
APPROXIMATIONS = ("gpaapprox", "gpaapprox_weight", "gpaapprox_weight_selective")
LABELS = dict(zip((*BASELINES, *APPROXIMATIONS, "gpa_direct_selective"),
    ("Original", "None", "Permutation", "GPA256", "Global Full GPA", "GPA Approx",
     "Weight-aware Approx", "Weight-aware Selective Approx", "Direct Selective GPA")))
PROJECTION_FIELDS = ("residual_norm_ratio", "energy_retention", "base_weight_relative_l2_fp32",
                     "base_calibration_l2_fp32", "base_heldout_l2_fp32",
                     "final_weight_relative_l2_bf16", "final_calibration_l2_bf16",
                     "final_heldout_l2_bf16")
FFN_FIELDS = ("base_ffn_relative_l2", "final_ffn_relative_l2")
STORAGE_FIELDS = ("base_bytes", "residual_bytes", "rotation_bytes", "total_bytes",
                  "original_routed_bytes", "rotation_macs_all_expert_projections")
PROFILE_FILE = "direct_optimization_summary.csv"
BACKEND_PROFILE_FILE = "direct_backend_profile.csv"
BACKEND_FIELDS = ("backend", "memory_mode_requested", "memory_mode_used", "layer",
    "projection", "rotation_rank", "active_expert_count", "batch_size_requested",
    "batch_size_used", "outer_iterations", "accepted_p_updates", "rejected_p_updates",
    "rolled_back_p_updates", "procrustes_calls", "qr_calls", "svd_fallback_count",
    "oom_retry_count", "initialization_seconds", "procrustes_seconds", "qr_seconds",
    "p_optimization_seconds", "transfer_seconds", "alignment_seconds", "peak_gpu_allocated_bytes",
    "peak_gpu_reserved_bytes", "objective_before", "objective_after", "gpu_stream_seconds",
    "initialization_stream_seconds", "line_search_seconds", "profile_mode", "line_search_mode",
    "procrustes_expert_solves", "svd_driver", "execution_device")
HISTORY_FILE = "direct_optimization_history.csv"


def _value(row, field):
    value = row.get(field)
    if value not in (None, "", "None", "N/A"):
        number = float(value)
        if np.isfinite(number):
            return number
    return None


def _mean(rows, field):
    values = [value for row in rows if (value := _value(row, field)) is not None]
    return sum(values) / len(values) if values else None


def _read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _cosine(path, field="cosine"):
    try:
        with np.load(path) as data:
            return data[field]
    except (FileNotFoundError, ValueError, KeyError):
        return None


def _reference(a, cfg, layer, key):
    """Use selective Full GPA diagnostics without opening or requiring its Q cache."""
    root = a.source_dir / "gpaapprox_weight_selective" / "selective_full_gpa"
    config = _read_json(root / f"layer_{layer}_metadata.json").get("config", {})
    groups = a.layer_groups[str(layer)]
    if (config.get("source_digest") != base.digest(cfg) or config.get("layer") != layer
            or config.get("grouping_digest") != base.digest(groups)
            or config.get("stage") != "selective_full_gpa"):
        return None
    marker = _read_json(root / f"layer_{layer}.complete.json")
    path = root / f"layer_{layer}_{key}_full.npz"
    if (marker.get("config_digest") != base.digest(config) or not path.is_file()
            or marker.get("files", {}).get(str(path)) != path.stat().st_size):
        return None
    return _cosine(path)


def _cosine_rows(a, method, rank, layers, load, references):
    rows = []
    for layer in layers:
        groups = a.layer_groups[str(layer)]
        active = sorted(i for g in groups if len(g) > 1 for i in g)
        for key in PROJECTIONS:
            before, aligned = load(layer, key)
            if before is None or aligned is None:
                continue
            full = references[layer, key]
            for scope, pairs in (
                ("all", combinations(range(len(before)), 2)),
                ("non_singleton", combinations(active, 2)),
                ("within_group", (pair for group in groups for pair in combinations(group, 2)))):
                pairs = list(pairs)
                if not pairs:
                    continue
                i, j = np.asarray(pairs).T
                low, high = float(before[i, j].mean()), float(aligned[i, j].mean())
                reference = float(full[i, j].mean()) if full is not None else None
                rows.append({"method": method, "rotation_rank": rank, "layer": layer,
                    "projection": key, "scope": scope, "expert_pairs": len(pairs),
                    "cosine_none": low, "cosine_approx": high, "cosine_full": reference,
                    "full_gpa_cosine_improvement_retention": _retention(low, high, reference)})
    return rows


def _retention(before, after, full):
    if full is not None and abs(full - before) > 1e-12:
        return (after - before) / (full - before)


def _cosine_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["scope"], row["projection"]].append(row)
        groups[row["scope"], "all"].append(row)
    summary = []
    for (scope, projection), items in groups.items():
        pairs = sum(r["expert_pairs"] for r in items)
        average = {field: (sum(row[field] * row["expert_pairs"] for row in items) / pairs
                           if all(row[field] is not None for row in items) else None)
                   for field in ("cosine_none", "cosine_approx", "cosine_full")}
        summary.append({"method": items[0]["method"], "rotation_rank": items[0]["rotation_rank"],
            "scope": scope, "projection": projection, "expert_pairs": pairs, **average,
            "full_gpa_cosine_improvement_retention": _retention(
                average["cosine_none"], average["cosine_approx"], average["cosine_full"])})
    return summary


def _cosine_fields(summary, expected_layers, rows):
    fields = {}
    for item in summary:
        key = item["projection"]
        scope = item["scope"]
        if scope == "all":
            coverage = {(r["layer"], r["projection"]) for r in rows if r["scope"] == "all"}
            if coverage != {(layer, projection) for layer in expected_layers for projection in PROJECTIONS}:
                return {}
        for field in ("cosine_approx", "cosine_none", "cosine_full", "expert_pairs",
                      "full_gpa_cosine_improvement_retention"):
            fields[f"{scope}_{key}_{field}"] = item[field]
    return fields


def _compression_rows(path, layers, residual, groups):
    data = {}
    files = {"base": "base.csv", "projection": "compression.csv", "ffn": "ffn.csv",
             "storage": "storage.csv"}
    for category, name in files.items():
        rows = [row for layer in layers for row in base.read_csv(path / f"layer_{layer}" / name)]
        if category != "base":
            rows = [row for row in rows if int(row["rank"]) == residual]
        data[category] = rows
    output = []
    for scope in ("all", "non_singleton"):
        for key in (*PROJECTIONS, "all"):
            def selected(category):
                return [r for r in data[category]
                        if (key == "all" or r.get("projection") == key)
                        and (scope == "all" or len(groups[r["layer"]][int(r["group"])]) >= 2)]
            base_rows = selected("base")
            projections = selected("projection")
            ffn = [row for row in selected("ffn") if row["split"] == "heldout"]
            row = {"scope": scope, "projection": key, "expert_rows": len(projections)}
            for field in PROJECTION_FIELDS:
                row[field] = _mean(base_rows if field.startswith("base_") else projections, field)
            row.update({f"heldout_{field}": _mean(ffn, field) for field in FFN_FIELDS})
            output.append(row)
    return output, data["storage"]


def _storage(rows):
    if not rows:
        return {}
    totals = {key: sum(int(v) for row in rows if (v := _value(row, key)) is not None)
              for key in STORAGE_FIELDS if all(_value(row, key) is not None for row in rows)}
    total, original = totals.get("total_bytes"), totals.get("original_routed_bytes")
    if total and original:
        totals.update(effective_bpw=16 * total / original, compression_ratio=original / total)
    totals["compression_seconds"] = sum(float(row["compression_seconds"]) for row in rows)
    return totals


def _compression_fields(scoped):
    fields = {}
    for row in scoped:
        if row["projection"] != "all":
            continue
        prefix = "" if row["scope"] == "all" else "non_singleton_"
        for field in PROJECTION_FIELDS:
            fields[prefix + field] = row[field]
        fields[prefix + "heldout_ffn_relative_l2"] = row["heldout_final_ffn_relative_l2"]
        fields[prefix + "heldout_base_ffn_relative_l2"] = row["heldout_base_ffn_relative_l2"]
    return fields


def _eval_fields(payload):
    if not payload:
        return {}
    result = {"evaluation_seconds": payload["evaluation_seconds"],
              "average_accuracy": payload["task_summary"]["avg"],
              "average_acc_norm": payload["task_summary"]["avg_norm"]}
    for task, accuracy, normalized in payload["task_summary"]["tasks"]:
        result[f"{task}_acc"] = accuracy
        result[f"{task}_acc_norm"] = normalized
    return result


def _matches_evaluation(payload, a, cfg, method, residual, *, approximate):
    sig = payload.get("request_signature", {})
    keys = {"method": method, ("residual_rank" if approximate else "rank"): residual,
            ("source_digest" if approximate else "config_digest"): base.digest(cfg),
            "eval_limit": a.eval_limit, "eval_batch_size": a.eval_batch_size}
    return (all(sig.get(key) == value for key, value in keys.items())
            and set(sig.get("tasks", "").split(",")) == set(a.task.split(","))
            and (not approximate or sig.get("layers") == a.layers))


def _historic_rows(a, cfg, references):
    # Published baselines are all-layer runs. Subset comparisons use their own
    # measurements and report their precise layer set.
    if a.layers != cfg["layers"] or a.layers != list(range(cfg["architecture"]["num_layers"])):
        return []
    source = a.source_dir
    output = []
    all_layers = ",".join(map(str, a.layers))

    def original(layer, key):
        return _cosine(source / "alignment_matrices" / "original" /
                       f"layer_{layer}" / key / "before/matrices.npz")

    base_rows = base.read_csv(source / "summary.csv")
    base_time = {}
    for method in BASELINES:
        results = [row for row in base_rows if row["method"] == method and
                   (method == "original" or int(row["rank"]) in a.ranks)]
        if not results:
            continue

        def get_baseline(layer, key):
            before = original(layer, key)
            if method in ("original", "none"):
                return before, before
            return before, _cosine(source / "alignment_matrices" / method /
                                       f"layer_{layer}" / key / "after/matrices.npz")

        rotation_rank = 0 if method == "none" else "dense" if method == "gpafull" else (
            256 if method == "gpa256" else "")
        cosine = _cosine_rows(a, method, rotation_rank, a.layers, get_baseline, references)
        cos_fields = _cosine_fields(_cosine_summary(cosine), a.layers, cosine)
        for row in results:
            residual = int(row["rank"])
            eval_root = source / "evaluation"
            if residual != max(cfg["ranks"]) and method != "original":
                eval_root /= "rank_extensions"
            payload = _read_json(eval_root / method / f"rank_{residual}/eval_metrics.json")
            time = _value(row, "alignment_seconds")
            base_time[method] = time
            record = {"method": method, "family": method, "rotation_rank": rotation_rank,
                      "residual_rank": residual, "layers": all_layers,
                      "completed_layers": len(a.layers), "alignment_seconds": time,
                      **cos_fields}
            if method != "original":
                for prefix, field in ((p, f) for p in ("all_", "non_singleton_") for f in
                                      (*PROJECTION_FIELDS, "heldout_ffn_relative_l2", "heldout_base_ffn_relative_l2")):
                    old = {"heldout_ffn_relative_l2": "heldout_final_ffn_relative_l2"}.get(field, field)
                    record[("" if prefix == "all_" else prefix) + field] = _value(row, prefix + old)
            for field in (*STORAGE_FIELDS, "effective_bpw", "compression_ratio", "compression_seconds"):
                record[field] = _value(row, field)
            if _matches_evaluation(payload, a, cfg, method, residual, approximate=False):
                record.update(_eval_fields(payload))
            output.append(record)

    for family in APPROXIMATIONS:
        family_root = source / family
        manifest = _read_json(family_root / "manifest.json")
        if manifest.get("source_digest") != base.digest(cfg):
            continue
        timing_rows = base.read_csv(family_root / "rotation_metrics.csv")
        for result in base.read_csv(family_root / "comparison_summary.csv"):
            name = result["method"]
            if not name.startswith(family + "_r") or int(result["completed_layers"]) != len(a.layers):
                continue
            rank, residual = int(result["rotation_rank"]), int(result["residual_rank"])
            if rank not in a.rotation_ranks or residual not in a.ranks:
                continue
            root = family_root / name

            def get_approx(layer, key):
                return original(layer, key), _cosine(
                    root / "alignment" / f"layer_{layer}_{key}/matrices.npz")

            cosine = _cosine_rows(a, name, rank, a.layers, get_approx, references)
            record = {"method": name, "family": family, "rotation_rank": rank,
                      "residual_rank": residual, "layers": all_layers, "completed_layers": len(a.layers),
                      **_cosine_fields(_cosine_summary(cosine), a.layers, cosine)}
            full_time = _value(result, "full_gpa_seconds")
            approx_time = _value(result, "rotation_approximation_seconds")
            if family != APPROXIMATIONS[-1] and base_time.get("gpafull") is not None:
                timings = [row for row in timing_rows if row["method"] == name]
                if {int(row["layer"]) for row in timings} == set(a.layers):
                    fields = ("q_minus_i_svd_seconds", "approximation_seconds",
                              "shared_setup_seconds", "weight_deviation_svd_seconds", "alignment_seconds")
                    approx_time = sum(_value(row, key) or 0. for row in timings for key in fields)
                    full_time = base_time["gpafull"]
            if full_time is not None and approx_time is not None:
                record["alignment_seconds"] = full_time + approx_time
                record["alignment_time_source"] = "published GPA plus measured approximation stages"
            if int(result.get("compressed_layers", result["completed_layers"]) or 0) == len(a.layers):
                scoped, sizes = _compression_rows(root / "compression", a.layers, residual, a.layer_groups)
                if {int(r["layer"]) for r in sizes} == set(a.layers):
                    record.update(_compression_fields(scoped), **_storage(sizes),
                                  compressed_layers=len(a.layers))
            payload = _read_json(root / "evaluation" / f"rank_{residual}/eval_metrics.json")
            if _matches_evaluation(payload, a, cfg, name, residual, approximate=True):
                record.update(_eval_fields(payload))
            output.append(record)
    return output


def _plots(a, comparison, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    out = a.output_dir / "plots"
    out.mkdir(parents=True, exist_ok=True)
    colors = dict(zip(LABELS, plt.get_cmap("tab10").colors))
    metrics = (
        ("cosine_non_singleton", "non_singleton_all_cosine_approx", "Non-singleton cosine", False),
        ("cosine_within_group", "within_group_all_cosine_approx", "Within-group cosine", False),
        ("cosine_retention", "non_singleton_all_full_gpa_cosine_improvement_retention",
         "Selective Full GPA cosine gain retained", False),
        ("residual_norm_ratio", "non_singleton_residual_norm_ratio", "Non-singleton residual norm ratio", True),
        ("heldout_projection_l2", "non_singleton_final_heldout_l2_bf16",
         "Non-singleton held-out projection L2", True),
        ("heldout_ffn_l2", "non_singleton_heldout_ffn_relative_l2", "Non-singleton held-out FFN L2", True),
        ("average_accuracy", "average_accuracy", "Average accuracy", True),
        ("accuracy_vs_bpw", "average_accuracy", "Average accuracy", True),
        ("alignment_time", "alignment_seconds", "Total measured alignment time (s)", False),
    )
    # The plot and all baselines in it use the same complete layer scope.
    complete = [r for r in comparison if r["completed_layers"] == len(a.layers)]
    for filename, field, ylabel, residual_specific in metrics:
        for residual in (a.ranks if residual_specific else [a.ranks[0]]):
            fig, ax = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
            bpw = filename == "accuracy_vs_bpw"
            rows = [r for r in complete if r["residual_rank"] == residual and _value(r, field) is not None]
            for family, label in LABELS.items():
                subset = [r for r in rows if r["family"] == family]
                if family in BASELINES and not bpw and subset:
                    ax.axhline(float(subset[0][field]), lw=1.1, ls="--",
                               color=colors[family], label=label)
                    continue
                x_field = "effective_bpw" if bpw else "rotation_rank"
                points = sorted((float(r[x_field]), float(r[field])) for r in subset
                                if _value(r, x_field) is not None)
                if points:
                    x, y = zip(*points)
                    ax.plot(x, y, "o-", color=colors[family], label=label)
            ax.set(xlabel="Effective BPW" if bpw else "Rotation rank", ylabel=ylabel)
            if residual_specific:
                ax.set_title(f"Residual rank {residual}")
            if ax.lines:
                ax.legend(fontsize=7, ncols=2)
            else:
                ax.text(.5, .5, "N/A", ha="center", va="center", transform=ax.transAxes)
            ax.grid(alpha=.2)
            suffix = f"_r{residual}" if residual_specific else ""
            fig.savefig(out / f"{filename}{suffix}.png", dpi=140)
            plt.close(fig)

    traces = defaultdict(lambda: defaultdict(list))
    for row in history:
        if _value(row, "objective") is not None:
            traces[int(row["rotation_rank"])][row["layer"], row["projection"]].append(
                (int(row["outer_iteration"]), float(row["objective"])))
    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    expected = {(str(layer), key) for layer in a.layers if any(
        len(group) > 1 for group in a.layer_groups[str(layer)]) for key in PROJECTIONS}
    complete_traces = [(rank, data) for rank, data in sorted(traces.items()) if set(data) == expected]
    end = max((len(trace) for _, data in complete_traces for trace in data.values()), default=0)
    for rank, layer_traces in complete_traces:
        # Hold the final value after early convergence so all rank curves use
        # the same iterations and the same active projections.
        series = [np.array([y for _, y in sorted(trace)]) for trace in layer_traces.values()]
        average = np.stack([np.pad(y, (0, end - len(y)), mode="edge") for y in series]).mean(axis=0)
        ax.plot(range(end), average, "o-", label=f"Rank {rank}")
    ax.set(xlabel="Outer iteration", ylabel="Mean normalized GPA objective")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if ax.lines:
        ax.legend(fontsize=8)
    else:
        ax.text(.5, .5, "N/A", ha="center", va="center", transform=ax.transAxes)
    ax.grid(alpha=.2)
    fig.savefig(out / "objective_history.png", dpi=140)
    plt.close(fig)


def write_report(a, cfg, runs):
    profiles, history, rotations, retentions, summaries, projections, comparison = (
        [], [], [], [], [], [], [])
    references = {(layer, key): _reference(a, cfg, layer, key)
                  for layer in a.layers for key in PROJECTIONS}
    for run in runs:
        method, rank, root, valid, compressed, evaluations = run
        alignment = root / "alignment"
        def load(layer, key):
            matrix = alignment / f"layer_{layer}_{key}/matrices.npz"
            with np.load(matrix) as data:
                return data["cosine_none"], data["cosine"]

        cosine = _cosine_rows(a, method, rank, valid, load, references)
        summary = _cosine_summary(cosine)
        retentions.extend(cosine)
        summaries.extend(summary)
        profile = [r for layer in valid for r in base.read_csv(
            alignment / f"layer_{layer}_optimization_summary.csv")]
        profiles.extend(profile)
        history.extend(r for layer in valid for r in base.read_csv(alignment / f"layer_{layer}_optimization_history.csv"))
        rotations.extend(r for layer in valid for r in base.read_csv(alignment / f"layer_{layer}_rotation_metrics.csv"))
        for residual in a.ranks:
            fields = {"method": method, "rotation_rank": rank, "residual_rank": residual}
            scoped, sizes = _compression_rows(root / "compression", compressed, residual, a.layer_groups)
            projections.extend({**fields, **r} for r in scoped)
            row = {**fields, "family": a.methods, "completed_layers": len(valid),
                   "compressed_layers": len(compressed), "layers": ",".join(map(str, a.layers)),
                   "alignment_seconds": (sum(float(r["alignment_seconds"]) for r in profile) if profile else None),
                   **_cosine_fields(summary, valid, cosine)}
            # A partial compression can be inspected in the per-projection
            # CSV without presenting it as a matching full-scope comparison.
            if compressed == a.layers and len(sizes) == len(a.layers):
                row.update(_compression_fields(scoped), **_storage(sizes))
                row.update(_eval_fields(evaluations.get(residual)))
            comparison.append(row)

    comparison.extend(_historic_rows(a, cfg, references))
    backend_rows = []
    for row in profiles:
        # Older sequential markers remain valid. Their unpublished profiling
        # fields stay empty rather than being represented as measured zeros.
        fallback = {"backend": "sequential", "memory_mode_used": "staged",
                    "memory_mode_requested": "staged", "batch_size_used": 1,
                    "active_expert_count": row.get("non_singleton_expert_count")}
        backend_rows.append({key: row.get(key, fallback.get(key)) for key in BACKEND_FIELDS})
    for filename, rows in (("comparison_summary.csv", comparison), (PROFILE_FILE, profiles),
        (BACKEND_PROFILE_FILE, backend_rows),
        (HISTORY_FILE, history), ("compression_summary_by_projection.csv", projections),
        ("cosine_retention_by_layer.csv", retentions), ("cosine_retention_summary.csv", summaries),
        ("rotation_metrics.csv", rotations)):
        if rows:
            report_rows = [{key: ("N/A" if value is None and key.endswith(
                ("cosine_full", "full_gpa_cosine_improvement_retention")) else value)
                for key, value in row.items()} for row in rows]
            base.save_csv(a.output_dir / filename, report_rows)
        else:
            (a.output_dir / filename).unlink(missing_ok=True)
    _plots(a, comparison, history)
    descriptions = [
        "# Direct Rank-constrained Selective GPA", "",
        "Each projection has a fixed first active anchor and one center shared by the non-singleton experts.",
        "The objective uses row-normalized weights. Compression applies FP32 rotation factors to original weights.",
        "Evaluation uses dense BF16 reconstruction. Factorized latency is available through benchmark-forward.",
        "Cosine retention uses the saved Selective Full GPA reference. N/A denotes missing or undefined values.",
        "Total alignment time for historical approximation methods covers the saved Full GPA and measured "
        "approximation stages. Shared work is charged once per rank for a stand-alone comparison.", "",
        "| Method | Rotation rank | Residual rank | Layers | Non-singleton cosine | Retention | BPW | ARC-E | ARC-C | Average |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    columns = ("non_singleton_all_cosine_approx", "non_singleton_all_full_gpa_cosine_improvement_retention",
               "effective_bpw", "arc_easy_acc", "arc_challenge_acc", "average_accuracy")
    for row in comparison:
        values = [f"{v:.4f}" if (v := _value(row, field)) is not None else "N/A" for field in columns]
        descriptions.append("| " + " | ".join([str(row[k]) for k in
            ("method", "rotation_rank", "residual_rank", "completed_layers")] + values) + " |")
    (a.output_dir / "SUMMARY.md").write_text("\n".join(descriptions) + "\n")
