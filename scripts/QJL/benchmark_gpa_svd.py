"""One-off exact CUDA SVD driver timing for 256-column GPA blocks."""
import json
import time
import torch


def run(driver):
    torch.manual_seed(0)
    z = torch.randn(3, 8, 1408, 256, device="cuda", dtype=torch.float32)
    center = z[0]
    for _ in range(3):
        cross = z.transpose(-1, -2) @ center
        u, _, vh = torch.linalg.svd(cross, full_matrices=False, driver=driver)
        center = (z @ (u @ vh)).mean(0)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for _ in range(20):
        cross = z.transpose(-1, -2) @ center
        u, _, vh = torch.linalg.svd(cross, full_matrices=False, driver=driver)
        center = (z @ (u @ vh)).mean(0)
    torch.cuda.synchronize()
    return time.perf_counter() - begin


print(json.dumps({driver: run(driver) for driver in ("gesvdj", "gesvd")}, indent=2))
