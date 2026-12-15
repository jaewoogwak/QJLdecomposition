"""GPU workspace planning and scoped tensor transfers from RotationCompressor."""

import torch


def available(device, fraction):
    if device.type != "cuda":
        return float("inf")
    free, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    reusable = torch.cuda.memory_reserved(device) - allocated
    return min(free + reusable, int(fraction * total) - allocated)



def move(tensor, device, dtype=None, *, non_blocking=False):
    if isinstance(device, torch.Tensor):
        dtype, device = device.dtype, device.device
    device = torch.device(device)
    dtype = dtype or tensor.dtype
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if tensor.device == device and tensor.dtype == dtype:
        return tensor
    return tensor.to(device=device, dtype=dtype, non_blocking=non_blocking)
