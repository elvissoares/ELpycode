"""Numerical utilities shared by the whole package.

Everything works on batched ``torch`` tensors (one entry per shell), so that
the loops over shells of the C++ code become single vectorized operations.
"""
from __future__ import annotations

import torch

from . import constants as cst

DTYPE = torch.float64
DEVICE = torch.device("cpu")


def set_device(device: str | torch.device) -> None:
    """Select the device (``'cpu'`` or ``'cuda'``) used for new tensors."""
    global DEVICE
    DEVICE = torch.device(device)


def as_tensor(x, dtype=None, device=None) -> torch.Tensor:
    """Convert ``x`` to a float64 tensor on the package device."""
    return torch.as_tensor(x, dtype=dtype or DTYPE, device=device or DEVICE)


# ---------------------------------------------------------------------------
# composition helpers (X are mass fractions of the iso7 isotopes, shape [..., 7])
# ---------------------------------------------------------------------------
def _iso(values, like: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(values, dtype=like.dtype, device=like.device)


def ion_molar_abundance(X: torch.Tensor) -> torch.Tensor:
    """Y_i = sum_k X_k / A_k (inverse of the ion mean molecular weight)."""
    return (X / _iso(cst.A_ISO, X)).sum(-1)


def ion_mean_charge(X: torch.Tensor) -> torch.Tensor:
    """Mass-weighted mean charge sum_k Z_k X_k (as used by the C++ code)."""
    return (X * _iso(cst.Z_ISO, X)).sum(-1)


def electrons_per_baryon(X: torch.Tensor) -> torch.Tensor:
    """Y_e = sum_k Z_k X_k / A_k for complete ionization."""
    return (X * _iso(cst.Z_ISO, X) / _iso(cst.A_ISO, X)).sum(-1)


# ---------------------------------------------------------------------------
# linear algebra
# ---------------------------------------------------------------------------
def _shift(v: torch.Tensor, s: int, fill: float) -> torch.Tensor:
    """Return w with w[..., i] = v[..., i - s] (positive s) or v[..., i + |s|]
    (negative s), padded with ``fill``."""
    n = v.shape[-1]
    pad = torch.full(v.shape[:-1] + (min(abs(s), n),), fill, dtype=v.dtype, device=v.device)
    if s > 0:
        return torch.cat([pad, v[..., : n - s]], dim=-1) if s < n else pad
    s = -s
    return torch.cat([v[..., s:], pad], dim=-1) if s < n else pad


def tridiagonal_solve(lower: torch.Tensor, diag: torch.Tensor, upper: torch.Tensor,
                      rhs: torch.Tensor) -> torch.Tensor:
    """Solve a (batched) tridiagonal system with parallel cyclic reduction.

    ``lower[i]`` multiplies x[i-1] (lower[0] is ignored), ``upper[i]``
    multiplies x[i+1] (upper[-1] is ignored).  The reduction takes
    ceil(log2 n) fully vectorized sweeps instead of the n sequential steps of
    the Thomas algorithm (``tridag_symm`` in the C++ code), which is what
    makes it fast on torch (and on GPUs).  Stable for diagonally dominant or
    symmetric positive definite matrices, as the kinetic-energy matrix T.
    """
    n = diag.shape[-1]
    a = lower.clone()
    a[..., 0] = 0.0
    c = upper.clone()
    c[..., -1] = 0.0
    b = diag.clone()
    d = rhs.clone()
    s = 1
    while s < n:
        b_m, b_p = _shift(b, s, 1.0), _shift(b, -s, 1.0)
        a_m, a_p = _shift(a, s, 0.0), _shift(a, -s, 0.0)
        c_m, c_p = _shift(c, s, 0.0), _shift(c, -s, 0.0)
        d_m, d_p = _shift(d, s, 0.0), _shift(d, -s, 0.0)
        alpha = -a / b_m
        gamma = -c / b_p
        b = b + alpha * c_m + gamma * a_p
        d = d + alpha * d_m + gamma * d_p
        a = alpha * a_m
        c = gamma * c_p
        s *= 2
    return d / b


def symmetric_tridiagonal_matvec(diag: torch.Tensor, off: torch.Tensor,
                                 x: torch.Tensor) -> torch.Tensor:
    """y = A x for a symmetric tridiagonal A (off[i] = A[i, i+1])."""
    y = diag * x
    y[..., :-1] = y[..., :-1] + off[..., :-1] * x[..., 1:]
    y[..., 1:] = y[..., 1:] + off[..., :-1] * x[..., :-1]
    return y


def cell_index(grid: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Index i of the cell [grid[i], grid[i+1]] containing x (clamped to the
    table, so points outside are extrapolated from the border cell)."""
    i = torch.searchsorted(grid.contiguous(), x.contiguous(), right=True) - 1
    return i.clamp(0, grid.numel() - 2)
