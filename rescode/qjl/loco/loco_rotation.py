"""Exact low-rank Cayley rotations and their transient inference representation."""

from dataclasses import dataclass

import torch
from .loco_residency import move


@dataclass(frozen=True)
class LocoRuntime:
    x: torch.Tensor
    y: torch.Tensor
    h: torch.Tensor


def is_loco(rotation):
    return isinstance(rotation, dict) and rotation.get("rotation_type") == "loco"


def cayley_system(u, v):
    x = torch.cat((u, -v), dim=-1)
    y = torch.cat((v, u), dim=-1)
    eye = torch.eye(x.shape[-1], dtype=x.dtype, device=x.device)
    return x, y, eye, eye - y.mT @ x


def solve_cayley(system, eye):
    # solve_ex has an autograd implementation and avoids a host check on CUDA.
    return 2 * torch.linalg.solve_ex(system, eye.expand_as(system), check_errors=False).result


def apply_loco(t, runtime, *, transpose=False):
    x, y, h = runtime.x, runtime.y, runtime.h
    if transpose:
        x, y, h = y, x, h.mT
    return t + ((t @ x) @ h) @ y.mT


def serialize_loco(rotation, dtype):
    """Quantize the fitted factors before any reconstruction work."""
    if rotation is None:
        return None
    names = ("loco_u", "loco_v")
    return {"rotation_type": "loco", **{name: rotation[name].to(dtype=dtype) for name in names}}


@torch.no_grad()
def prepare_loco(rotation, device, dtype=torch.float32):
    if rotation["loco_u"].dtype == torch.bfloat16 or rotation["loco_v"].dtype == torch.bfloat16:
        dtype = torch.float32
    u, v = (move(rotation[name], device, dtype) for name in ("loco_u", "loco_v"))
    if u.ndim != 2 or u.shape != v.shape or not 0 < 2 * u.shape[1] <= u.shape[0]:
        raise ValueError("invalid serialized LoCO factor dimensions")
    x, y, eye, system = cayley_system(u, v)
    return LocoRuntime(x, y, solve_cayley(system, eye))


def loco_runtime_bytes(rotation):
    if not is_loco(rotation):
        return 0
    d, k = rotation["loco_u"].shape
    rank = 2 * k
    return (2 * d * rank + rank * rank) * 4


def loco_workspace_bytes(rotation, rows=1):
    """Conservative tensor workspace, including a possible FP32 input cast."""
    if not is_loco(rotation):
        return 0
    d, k = rotation["loco_u"].shape
    return 4 * rows * (3 * d + 4 * k)


def rotation_storage_bytes(rotation):
    if rotation is None:
        return 0
    return sum(rotation[name].numel() * rotation[name].element_size()
               for name in ("loco_u", "loco_v"))


def rotation_macs(rotation):
    if rotation is None:
        return 0
    width, half_rank = rotation["loco_u"].shape
    rank = 2 * half_rank
    return 2 * width * rank + rank * rank
