"""Real-shape synthetic refinement timing and parity (excludes geometry setup)."""

import json
import time
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from rescode.qjl.activation_bundle_model import refine_group, refinement_geometry


def main():
    torch.manual_seed(17)
    device = "cuda"
    rows, cols, d, rank = 1408, 2048, 4096, 256
    g = torch.randn(cols, d, dtype=torch.bfloat16, device=device)
    weights = [torch.randn(rows, cols, dtype=torch.bfloat16, device=device) for _ in range(3)]
    covariances = [torch.eye(cols, device=device) for _ in range(3)]
    scales = [torch.ones(rows, device=device) for _ in range(3)]
    factors = [(torch.randn(rows, rank, dtype=torch.bfloat16, device=device) * .001,
                torch.randn(rank, cols, dtype=torch.bfloat16, device=device) * .001)
               for _ in range(3)]
    signs = torch.randn(rows, d, device=device) > 0
    geometry = refinement_geometry(weights, covariances, g)
    args = (signs, weights, covariances, scales, factors, g)
    kw = dict(sweeps=1, block_size=32, row_chunk=256,
              conflict_only=True, geometry=geometry)
    results = {}
    for label, fused in (("reference", False), ("fused_cold", True),
                         ("fused_warm", True)):
        torch.cuda.synchronize()
        started = time.perf_counter()
        result, stats = refine_group(*args, fused=fused, **kw)
        torch.cuda.synchronize()
        results[label] = {"seconds": time.perf_counter() - started,
                          "stats": stats}
        if label == "reference":
            expected = result
        else:
            results[label]["different_bits"] = int((result != expected).sum())
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
