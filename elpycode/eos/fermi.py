"""Generalized Fermi-Dirac integrals, vectorized with fixed quadratures.

    F_k(eta, beta) = int_0^inf x^k sqrt(1 + beta x / 2) / (exp(x - eta) + 1) dx

The C++ code refined trapezoid / DE rules adaptively for one (eta, beta) at a
time.  Here the same two maps are used with a fixed number of nodes, so a
whole batch of points is integrated in one tensor operation:

* eta <= 15: trapezoid rule after x = exp(t - exp(-t)), t in [-4.5, 5]
  (double-exponential decay at both ends, error ~ exp(-c/h)).
* eta > 15: tanh-sinh rule on [0, eta] and [eta, eta + 60]; the nodes cluster
  at the Fermi edge x = eta, which resolves the step.

The weight 1/(exp(x-eta)+1) is evaluated as sigmoid(eta - x) (no overflow).
``deriv=1`` returns dF_k/deta (weight sigma (1 - sigma)).  Derivatives with
respect to beta, or higher orders, can be obtained with autograd.
"""
from __future__ import annotations

import math

import numpy as np
import torch

ETA_SPLIT = 15.0
_N_TRAP = 241
_TS_H = 1.0 / 16.0
_TS_TMAX = 3.5

_cache: dict = {}


def _nodes(dtype, device):
    key = (dtype, device)
    if key not in _cache:
        t = np.linspace(-4.5, 5.0, _N_TRAP)
        h = t[1] - t[0]
        x = np.exp(t - np.exp(-t))
        w = h * x * (1.0 + np.exp(-t))
        w[0] *= 0.5
        w[-1] *= 0.5
        k = np.arange(-int(_TS_TMAX / _TS_H), int(_TS_TMAX / _TS_H) + 1) * _TS_H
        z = 0.5 * math.pi * np.sinh(k)
        # (1+u)/2 and (1-u)/2 for u = tanh(z), computed without cancellation
        lo = 1.0 / (1.0 + np.exp(-2.0 * z))
        hi = 1.0 / (1.0 + np.exp(2.0 * z))
        wts = _TS_H * 0.5 * math.pi * np.cosh(k) / np.cosh(z) ** 2 * 0.5
        T = lambda v: torch.as_tensor(v, dtype=dtype, device=device)
        _cache[key] = (T(x), T(w), T(lo), T(hi), T(wts))
    return _cache[key]


def _weight(y: torch.Tensor, deriv: int) -> torch.Tensor:
    """Fermi weight as a function of y = eta - x."""
    s = torch.sigmoid(y)
    return s if deriv == 0 else s * torch.sigmoid(-y)


def _g(k: float, x: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    return x.pow(k) * torch.sqrt(1.0 + 0.5 * beta * x)


def fermi_dirac(k: float, eta: torch.Tensor, beta: torch.Tensor, deriv: int = 0) -> torch.Tensor:
    """F_k(eta, beta) (deriv=0) or dF_k/deta (deriv=1), elementwise."""
    eta, beta = torch.broadcast_tensors(torch.as_tensor(eta), torch.as_tensor(beta))
    x, w, lo, hi, wts = _nodes(eta.dtype, eta.device)
    e = eta.unsqueeze(-1)
    b = beta.unsqueeze(-1)

    # low branch (inputs clamped so that the unused branch never produces NaN)
    el = e.clamp(max=ETA_SPLIT)
    low = (_g(k, x, b) * _weight(el - x, deriv) * w).sum(-1)

    # high branch: [0, eta] and [eta, eta + 60]
    eh = e.clamp(min=ETA_SPLIT)
    x1 = eh * lo                      # x in [0, eta], eta - x = eta * hi
    i1 = _g(k, x1, b) * _weight(eh * hi, deriv) * (eh * wts)
    x2 = eh + 60.0 * lo               # x in [eta, eta+60], eta - x = -60 * lo
    i2 = _g(k, x2, b) * _weight(-60.0 * lo, deriv) * (60.0 * wts)
    high = (i1 + i2).sum(-1)

    return torch.where(eta <= ETA_SPLIT, low, high)
