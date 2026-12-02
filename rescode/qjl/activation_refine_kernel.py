"""Fused exact candidate and cross-term tests for Case E block refinement."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _fused_accept(signs, ecg, scales, diagonal, denominator, gram,
                      individual, proposal, candidate_counts, accepted_counts,
                      D: tl.constexpr, R: tl.constexpr, K: tl.constexpr,
                      BLOCK: tl.constexpr, ROWS: tl.constexpr,
                      START: tl.constexpr, A: tl.constexpr,
                      CONFLICT_ONLY: tl.constexpr):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        bit = tl.arange(0, BLOCK)
        valid = (row[:, None] < R) & (START + bit[None, :] < D)
        old = tl.load(signs + row[:, None] * D + START + bit[None, :],
                      valid, other=0)
        dh = -2. * old
        delta = tl.full((ROWS, BLOCK), 0., tl.float32)
        for expert in tl.static_range(K):
            scale = tl.load(scales + expert * R + row, row < R, other=0)
            amp = (A * scale[:, None]) * dh
            ec = tl.load(ecg + expert * R * D + row[:, None] * D +
                         START + bit[None, :], valid, other=0)
            diag = tl.load(diagonal + expert * D + START + bit,
                           START + bit < D, other=0)
            den = tl.load(denominator + expert)
            delta += (-2. * amp * ec + amp * amp * diag[None, :]) / den
        candidate = (delta < 0.) & valid
        if CONFLICT_ONLY:
            first = tl.load(individual + row[:, None] * D + START + bit[None, :],
                            valid, other=0)
            conflict = tl.full((ROWS, BLOCK), False, tl.int1)
            for expert in tl.static_range(1, K):
                own = tl.load(individual + expert * R * D + row[:, None] * D +
                              START + bit[None, :], valid, other=0)
                conflict |= own != first
            candidate &= conflict
        counts = tl.sum(candidate.to(tl.int32), 1)
        step = tl.where(candidate, dh, 0.)
        total = tl.full((ROWS,), 0., tl.float32)
        left = tl.arange(0, BLOCK)
        right = tl.arange(0, BLOCK)
        for expert in tl.static_range(K):
            scale = tl.load(scales + expert * R + row, row < R, other=0)
            amp = (A * scale[:, None]) * step
            ec = tl.load(ecg + expert * R * D + row[:, None] * D +
                         START + bit[None, :], valid, other=0)
            den = tl.load(denominator + expert)
            matrix = tl.load(gram + expert * D * D +
                             (START + left[:, None]) * D + START + right[None, :],
                             (START + left[:, None] < D) &
                             (START + right[None, :] < D), other=0)
            cross = tl.sum(tl.sum(amp[:, :, None] * matrix[None, :, :] *
                                  amp[:, None, :], 2), 1)
            linear = tl.sum(amp * ec, 1)
            total += (-2. * linear + cross) / den
        take = (total < -1.e-10) & (counts > 0)
        accepted = tl.where(take[:, None], step, 0.)
        tl.store(proposal + row[:, None] * BLOCK + bit[None, :], accepted,
                 row[:, None] < R)
        tl.store(signs + row[:, None] * D + START + bit[None, :], old + accepted,
                 valid)
        tl.store(candidate_counts + row, counts, row < R)
        tl.store(accepted_counts + row,
                 tl.sum((accepted != 0.).to(tl.int32), 1), row < R)

def available(signs):
    return triton is not None and signs.is_cuda


def fused_block(signs, ecg, scales, diagonal, denominator, gram, individual,
                start, a, conflict_only):
    rows, d = signs.shape
    block = min(32, d - start)
    proposal = torch.empty((rows, 32), device=signs.device, dtype=torch.float32)
    candidates = torch.empty(rows, device=signs.device, dtype=torch.int32)
    accepted = torch.empty_like(candidates)
    _fused_accept[(triton.cdiv(rows, 4),)](
        signs, ecg, scales, diagonal, denominator, gram, individual,
        proposal, candidates, accepted, d, rows, scales.shape[0], 32, 4,
        start, a, conflict_only, num_warps=8, enable_fp_fusion=False)
    return proposal[:, :block], candidates.sum(), accepted.sum()
