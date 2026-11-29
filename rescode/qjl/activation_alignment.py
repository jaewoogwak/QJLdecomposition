"""Block-wise row-normalized orthogonal alignment for activation bundles."""
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_bundle_model import BundledBaseExpert

ALIGNMENT_MAX_ITERATIONS = 10
ALIGNMENT_TOL = 1e-6


def right_rotate(x, q):
    """Right multiply by a block diagonal Q without materializing dense Q."""
    if q is None:
        return x
    b = q.shape[-1]
    if q.ndim != 3 or q.shape[-2] != b or q.shape[0] * b != x.shape[-1]:
        raise ValueError("alignment blocks do not match input dimension")
    return torch.einsum("...bi,bij->...bj",
                        x.float().reshape(*x.shape[:-1], -1, b), q.float()).reshape(x.shape)


def rotate_covariance(c, q):
    if q is None:
        return c
    result = right_rotate(right_rotate(c, q).T, q).T
    return (result + result.T) * .5


@torch.no_grad()
def block_gpa(weights, block_size, max_iterations=ALIGNMENT_MAX_ITERATIONS,
              tol=ALIGNMENT_TOL):
    """Full-row normalization, independent block GPA, anchor gauge Q_0=I."""
    if len(weights) < 2 or block_size < 1 or max_iterations < 1:
        raise ValueError("invalid alignment group, block size or iteration count")
    m, n = weights[0].shape
    if n % block_size or any(w.shape != (m, n) for w in weights):
        raise ValueError("alignment block size must divide each projection input dimension")
    b = block_size
    z = torch.stack([F.normalize(w.float(), dim=1, eps=1e-12)
                     for w in weights]).reshape(len(weights), m, n // b, b)
    z = z.permute(0, 2, 1, 3).contiguous()
    center = z[0]
    previous = None
    for iteration in range(max_iterations):
        u, _, vh = torch.linalg.svd(z.transpose(-1, -2) @ center,
                                    full_matrices=False)
        q = u @ vh
        aligned = z @ q
        center = aligned.mean(0)
        loss = float((aligned - center).square().sum() / z.square().sum().clamp_min(1e-30))
        if previous is not None and abs(previous - loss) <= tol:
            break
        previous = loss
    q = q @ q[0].transpose(-1, -2)
    return [None] + [q[i].contiguous() for i in range(1, len(weights))], {
        "alignment_iterations": iteration + 1, "alignment_gpa_loss": loss}


def similarity_metrics(weights, signs, suffix):
    pairs = list(itertools.combinations(range(len(weights)), 2))
    normalized = [F.normalize(w.float(), dim=1, eps=1e-12) for w in weights]
    row_cos = torch.cat([(normalized[i] * normalized[j]).sum(1).clamp(-1, 1)
                         for i, j in pairs])
    matrix_cos = torch.stack([F.cosine_similarity(weights[i].float().flatten(),
                                                  weights[j].float().flatten(), dim=0)
                              for i, j in pairs])
    pair_agree = sum(float((signs[i] == signs[j]).float().mean())
                     for i, j in pairs) / len(pairs)
    unanimous = float(torch.stack([(s == signs[0]) for s in signs[1:]])
                      .all(0).float().mean())
    ones = torch.stack(signs).sum(0, dtype=torch.int16)
    majority_preservation = float(torch.maximum(ones, len(signs) - ones).float().mean() / len(signs))
    return {"majority_bit_preservation_" + suffix: majority_preservation,
            "matrix_cosine_" + suffix: float(matrix_cos.mean()),
            "row_cosine_" + suffix: float(row_cos.mean()),
            "row_cosine_p10_" + suffix: float(torch.quantile(row_cos, .10)),
            "row_cosine_p50_" + suffix: float(torch.quantile(row_cos, .50)),
            "row_cosine_p90_" + suffix: float(torch.quantile(row_cos, .90)),
            "pairwise_bit_agreement_" + suffix: pair_agree,
            "unanimous_bit_ratio_" + suffix: unanimous,
            "conflicting_bit_ratio_" + suffix: 1. - unanimous}


class BlockRotation(nn.Module):
    def __init__(self, q):
        super().__init__()
        self.register_buffer("q", q.float().contiguous())

    def forward(self, x):
        return right_rotate(x, self.q).to(x.dtype)


class AlignedBundledBaseExpert(BundledBaseExpert):
    """Both base and residual factors are in aligned coordinates."""
    def __init__(self, bases, corrections, backend, rotations):
        super().__init__(bases, corrections, backend)
        self.rotations = nn.ModuleDict({key: BlockRotation(q)
                                       for key, q in rotations.items()})

    def _projection(self, key, x, z=None):
        if key in self.rotations:
            x = self.rotations[key](x)
            z = None
        return super()._projection(key, x, z)

    def forward(self, x):
        if "gate" not in self.rotations and "up" not in self.rotations:
            return super().forward(x)
        g = self._projection("gate", x)
        u = self._projection("up", x)
        return self._projection("down", F.silu(g) * u)
