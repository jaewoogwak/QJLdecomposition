"""LoCO solver support extracted from the upstream Direct GPA modules."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import time

import torch
import torch.nn.functional as F

NORM_EPS = 1e-12


@dataclass
class DirectGPAResult:
    rotations: list
    experts: list
    profile: dict
    history: list


class _Profile:
    """Stream timings resolved at the end of a fit, without per-op fences."""
    def __init__(self, device, detail):
        self.device, self.detail = device, detail
        self.events = defaultdict(list)
        self.times = Counter()
        self.counts = Counter()

    def start(self):
        if self.device.type != "cuda":
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.device))
        return event

    @contextmanager
    def measure(self, name, *, essential=False):
        enabled = essential or self.detail == "detailed"
        start = self.start() if enabled else None
        yield
        if enabled:
            if self.device.type == "cuda":
                self.events[name].append((start, self.start()))
            else:
                self.times[name] += time.perf_counter() - start

    def finish(self):
        if self.events:
            torch.cuda.synchronize(self.device)
            for name, pairs in self.events.items():
                self.times[name] = sum(a.elapsed_time(b) for a, b in pairs) / 1e3
        return self.times


def squared_losses(value, reference):
    """Match the reference FP32 square and FP64 reduction, per expert."""
    return (value - reference).square_().sum(dim=(-2, -1), dtype=torch.float64)


def _normalize(weights, batch):
    normalized = torch.stack([w.detach().to(device="cpu", dtype=torch.float32) for w in weights])
    for chunk in normalized.split(batch):
        F.normalize(chunk, dim=-1, eps=NORM_EPS, out=chunk)
    center = sum(normalized.unbind()) / len(normalized)
    energy = torch.cat([x.square().sum(dim=(-2, -1), dtype=torch.float64)
                        for x in normalized.split(batch)])
    losses = torch.cat([squared_losses(x, center) for x in normalized.split(batch)])
    return normalized, center, energy, losses


def _oom(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()
