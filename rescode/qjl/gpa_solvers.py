"""Numerically checked polar factors for GPA cross matrices."""

from __future__ import annotations

import math
import time

import torch


_AUTO_DRIVERS = {}


def svd_polar(matrix: torch.Tensor, driver: str = "gesvdj") -> torch.Tensor:
    kwargs = {"driver": driver} if matrix.is_cuda else {}
    left, _, right = torch.linalg.svd(matrix, full_matrices=False, **kwargs)
    return left @ right


def _cuda_seconds(action):
    if not torch.cuda.is_available():
        started = time.perf_counter()
        result = action()
        return result, time.perf_counter() - started
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = action()
    end.record()
    end.synchronize()
    return result, start.elapsed_time(end) / 1000.


def choose_svd_driver(cross: torch.Tensor, scope=None) -> tuple[str, dict]:
    """Benchmark both cuSOLVER paths once per GPU and matrix shape.

    A faster replacement must produce nearly the same polar factor as the
    established Jacobi path, because downstream sign votes are sensitive.
    """
    if not cross.is_cuda:
        return "gesvd", {"gpa_svd_driver_reason": "cpu_default"}
    shape = tuple(cross.shape[-2:])
    key = (cross.device.index, shape, scope)
    if key in _AUTO_DRIVERS:
        selected, reason = _AUTO_DRIVERS[key]
        return selected, {"gpa_svd_driver_reason": reason + "_cached"}
    sample = cross.reshape(-1, *shape)[0]
    results = {}
    factors = {}
    for driver in ("gesvdj", "gesvd"):
        try:
            svd_polar(sample, driver)  # warm up cuSOLVER and allocations
            timings = [_cuda_seconds(lambda: svd_polar(sample, driver)) for _ in range(2)]
            polar = timings[-1][0]
            elapsed = min(duration for _, duration in timings)
            orthogonality = float((polar.T @ polar - torch.eye(
                polar.shape[-1], device=polar.device)).norm() / math.sqrt(polar.shape[-1]))
            objective = float((sample * polar).sum())
            if torch.isfinite(polar).all():
                results[driver] = (elapsed, objective, orthogonality)
                factors[driver] = polar
        except RuntimeError:
            continue
    if not results:
        raise RuntimeError(f"no finite CUDA SVD driver for {shape}")
    selected = "gesvdj" if "gesvdj" in results else "gesvd"
    reason = "baseline_polar_preserved" if selected == "gesvdj" else "jacobi_unavailable"
    polar_gap = None
    if len(results) == 2:
        polar_gap = float((factors["gesvd"] - factors["gesvdj"]).norm() /
                          factors["gesvdj"].norm().clamp_min(1e-30))
        objective_gap = abs(results["gesvd"][1] - results["gesvdj"][1])
        if (polar_gap <= 1e-5 and
                objective_gap <= 1e-6 * max(abs(results["gesvdj"][1]), 1.) and
                results["gesvd"][2] < 1e-3 and
                results["gesvd"][0] < results["gesvdj"][0]):
            selected = "gesvd"
            reason = "faster_equivalent_polar"
    _AUTO_DRIVERS[key] = (selected, reason)
    return selected, {"gpa_svd_driver_reason": reason,
                      "gpa_svd_driver_polar_relative_gap": polar_gap,
                      "gpa_svd_driver_benchmark": {
                          driver: {"seconds": value[0], "objective": value[1],
                                   "orthogonality": value[2]}
                          for driver, value in results.items()}}


def _qdwh_one(matrix: torch.Tensor, max_iterations: int = 20) -> tuple[torch.Tensor, int]:
    """QR/Cholesky dynamically weighted Halley iteration for square FP32 A."""
    n = matrix.shape[0]
    identity = torch.eye(n, device=matrix.device, dtype=matrix.dtype)
    alpha = math.sqrt(float(torch.linalg.matrix_norm(matrix, ord=1)) *
                      float(torch.linalg.matrix_norm(matrix, ord=float("inf"))))
    if not math.isfinite(alpha) or alpha <= 0:
        raise RuntimeError("zero_or_nonfinite_cross")
    x = matrix / alpha
    # A conservative FP32 lower bound permits ill-conditioned full-rank input.
    lower = 1e-7
    converged = False
    for iteration in range(max_iterations):
        lower2 = lower * lower
        d = (4. * (1. - lower2) / (lower2 * lower2)) ** (1. / 3.)
        a = math.sqrt(1. + d) + .5 * math.sqrt(
            8. - 4. * d + 8. * (2. - lower2) / (lower2 * math.sqrt(1. + d)))
        b = (a - 1.) ** 2 / 4.
        c = a + b - 1.
        if c > 100.:
            scale = math.sqrt(c)
            q, _ = torch.linalg.qr(torch.cat((scale * x, identity)), mode="reduced")
            next_x = (b / c) * x + (a - b / c) / scale * (q[:n] @ q[n:].T)
        else:
            gram = identity + c * (x.T @ x)
            chol, info = torch.linalg.cholesky_ex(gram)
            if int(info.item()) != 0:
                raise RuntimeError("qdwh_cholesky_failed")
            inverse_product = torch.cholesky_solve(x.T, chol).T
            next_x = (b / c) * x + (a - b / c) * inverse_product
        change = float((next_x - x).norm() / next_x.norm().clamp_min(1e-30))
        x = next_x
        lower = min(1., lower * (a + b * lower2) / (1. + c * lower2))
        if change <= 1e-5 and lower >= .99:
            converged = True
            break
    if not converged or not torch.isfinite(x).all():
        raise RuntimeError("qdwh_not_converged")
    orthogonality = float((x.T @ x - identity).norm() / math.sqrt(n))
    if orthogonality > 5e-4:
        raise RuntimeError("qdwh_orthogonality")
    return x, iteration + 1


def polar_factor(cross: torch.Tensor, driver: str, backend: str):
    """Return batched polar factors, with exact SVD fallback for QDWH."""
    if backend == "svd":
        return svd_polar(cross, driver), {"gpa_qdwh_fallback_count": 0}
    if backend != "qdwh":
        raise ValueError(f"unknown GPA polar backend: {backend}")
    factors, reasons, iterations = [], [], []
    for matrix in cross.reshape(-1, cross.shape[-2], cross.shape[-1]).unbind(0):
        try:
            factor, count = _qdwh_one(matrix)
            iterations.append(count)
        except RuntimeError as error:
            factor = svd_polar(matrix, driver)
            reasons.append(str(error))
        factors.append(factor)
    return torch.stack(factors).reshape(cross.shape), {"gpa_qdwh_fallback_count": len(reasons),
                                  "gpa_qdwh_fallback_reasons": reasons,
                                  "gpa_qdwh_iterations": max(iterations, default=0)}
