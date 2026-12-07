"""Electron thermal conductivity and total opacity.

* inside the table ``input/condall06.dat`` (Potekhin's condall06): bicubic
  interpolation in (log rho, log T) and linear interpolation in Z;
* outside: non-degenerate fit of Iben (1975) and degenerate ee + ei
  collision frequencies (Shternin & Yakovlev 2006; Potekhin et al. 1999;
  Cassisi et al. 2007), blended around the degeneracy temperature.

All functions are vectorized over shells.  The neighbour indices used for the
finite-difference derivatives of the table are clamped at the borders (the
C++ version read outside the arrays there), and exp(x) E1(x) is evaluated as
a single function so that large arguments do not give inf * 0.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from . import constants as cst
from .utils import DTYPE, DEVICE, cell_index

EULER_GAMMA = 0.5772156649015329

# bicubic interpolation weights (Numerical Recipes bcucof)
_WT = torch.tensor([
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    [-3, 0, 0, 3, 0, 0, 0, 0, -2, 0, 0, -1, 0, 0, 0, 0],
    [2, 0, 0, -2, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, -3, 0, 0, 3, 0, 0, 0, 0, -2, 0, 0, -1],
    [0, 0, 0, 0, 2, 0, 0, -2, 0, 0, 0, 0, 1, 0, 0, 1],
    [-3, 3, 0, 0, -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, -3, 3, 0, 0, -2, -1, 0, 0],
    [9, -9, 9, -9, 6, 3, -3, -6, 6, -6, -3, 3, 4, 2, 1, 2],
    [-6, 6, -6, 6, -4, -2, 2, 4, -3, 3, 3, -3, -2, -1, -1, -2],
    [2, -2, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 2, -2, 0, 0, 1, 1, 0, 0],
    [-6, 6, -6, 6, -3, -3, 3, 3, -4, 4, 2, -2, -2, -2, -1, -1],
    [4, -4, 4, -4, 2, 2, -2, -2, 2, -2, -2, 2, 1, 1, 1, 1]], dtype=DTYPE)


def expint_e1_scaled(x: torch.Tensor, n_terms: int = 30, n_cf: int = 60) -> torch.Tensor:
    """exp(x) E1(x) for x > 0 (series for x < 1, continued fraction otherwise)."""
    xs = x.clamp(max=1.0, min=1e-300)
    k = torch.arange(1, n_terms + 1, dtype=x.dtype, device=x.device)
    logfact = torch.lgamma(k + 1.0)
    terms = (-1.0) ** (k + 1) * torch.exp(k * torch.log(xs.unsqueeze(-1)) - logfact) / k
    series = (-EULER_GAMMA - torch.log(xs) + terms.sum(-1)) * torch.exp(xs)
    xl = x.clamp(min=1.0)
    tiny = 1e-300
    b = xl + 1.0
    c = torch.full_like(xl, 1.0 / tiny)
    d = 1.0 / b
    h = d
    for i in range(1, n_cf + 1):
        an = -float(i * i)
        b = b + 2.0
        d = 1.0 / (an * d + b)
        c = b + an / c
        h = h * c * d
    return torch.where(x < 1.0, series, h)


def expint_e1(x: torch.Tensor) -> torch.Tensor:
    return expint_e1_scaled(x) * torch.exp(-x)


def _iso(v, like):
    return torch.as_tensor(v, dtype=like.dtype, device=like.device)


class ThermalConductivity:
    """Electron thermal conductivity sigma (erg/cm/s/K); methods return log10."""

    def __init__(self, filename: str | None = None):
        if filename is None:
            filename = os.path.join(os.path.dirname(__file__), "..", "input", "condall06.dat")
        self.filename = os.path.abspath(filename)
        MAXT, MAXR, MAXZ = 19, 64, 15
        with open(self.filename) as fh:
            fh.readline()
            tok = np.array(fh.read().split(), dtype=float)
        block = 1 + MAXT + MAXR * (1 + MAXT)
        tok = tok[: MAXZ * block].reshape(MAXZ, block)
        self.Z = torch.as_tensor(tok[:, 0], dtype=DTYPE, device=DEVICE)
        self.T = torch.as_tensor(tok[0, 1:1 + MAXT], dtype=DTYPE, device=DEVICE)
        rows = tok[:, 1 + MAXT:].reshape(MAXZ, MAXR, 1 + MAXT)
        self.RHO = torch.as_tensor(rows[0, :, 0], dtype=DTYPE, device=DEVICE)
        self.KAP = torch.as_tensor(rows[:, :, 1:], dtype=DTYPE, device=DEVICE)   # [Z, rho, T]

    # ------------------------------------------------------------------
    def _bicubic(self, iZ, iR, iT, x1, x2):
        K, R, T = self.KAP, self.RHO, self.T
        nR, nT = R.numel(), T.numel()
        rm, r0, r1, r2 = (iR - 1).clamp(0, nR - 1), iR, iR + 1, (iR + 2).clamp(0, nR - 1)
        tm, t0, t1, t2 = (iT - 1).clamp(0, nT - 1), iT, iT + 1, (iT + 2).clamp(0, nT - 1)
        k = lambda r, t: K[iZ, r, t]
        y = torch.stack([k(r0, t0), k(r1, t0), k(r1, t1), k(r0, t1)], -1)
        y1 = torch.stack([(k(r1, t0) - k(rm, t0)) / (R[r1] - R[rm]),
                          (k(r2, t0) - k(r0, t0)) / (R[r2] - R[r0]),
                          (k(r2, t1) - k(r0, t1)) / (R[r2] - R[r0]),
                          (k(r1, t1) - k(rm, t1)) / (R[r1] - R[rm])], -1)
        y2 = torch.stack([(k(r0, t1) - k(r0, tm)) / (T[t1] - T[tm]),
                          (k(r1, t1) - k(r1, tm)) / (T[t1] - T[tm]),
                          (k(r1, t2) - k(r1, t0)) / (T[t2] - T[t0]),
                          (k(r0, t2) - k(r0, t0)) / (T[t2] - T[t0])], -1)
        y12 = torch.stack([
            (k(r1, t1) - k(r1, tm) - k(rm, t1) + k(rm, tm)) / ((R[r1] - R[rm]) * (T[t1] - T[tm])),
            (k(r2, t1) - k(r2, tm) - k(r0, t1) + k(r0, tm)) / ((R[r2] - R[r0]) * (T[t1] - T[tm])),
            (k(r2, t2) - k(r2, t0) - k(r0, t2) + k(r0, t0)) / ((R[r2] - R[r0]) * (T[t2] - T[t0])),
            (k(r1, t2) - k(r1, t0) - k(rm, t2) + k(rm, t0)) / ((R[r1] - R[rm]) * (T[t2] - T[t0]))], -1)
        d1 = (R[r1] - R[r0]).unsqueeze(-1)
        d2 = (T[t1] - T[t0]).unsqueeze(-1)
        x = torch.cat([y, y1 * d1, y2 * d2, y12 * d1 * d2], -1)
        c = (x @ _WT.to(x).T).view(x.shape[:-1] + (4, 4))
        t = ((x1 - R[r0]) / d1.squeeze(-1)).unsqueeze(-1)
        u = ((x2 - T[t0]) / d2.squeeze(-1)).unsqueeze(-1)
        p = torch.arange(4, dtype=x.dtype, device=x.device)
        return torch.einsum("...ij,...i,...j->...", c, t ** p, u ** p)

    def table(self, logrho, logT, X):
        Zin = (X * _iso(cst.Z_ISO, X)).sum(-1)
        iZ = cell_index(self.Z, Zin)
        iR = cell_index(self.RHO, logrho)
        iT = cell_index(self.T, logT)
        lo = self._bicubic(iZ, iR, iT, logrho, logT)
        hi = self._bicubic(iZ + 1, iR, iT, logrho, logT)
        return lo + (Zin - self.Z[iZ]) / (self.Z[iZ + 1] - self.Z[iZ]) * (hi - lo)

    def evaluate(self, logrho: torch.Tensor, logT: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """log10 of the electron thermal conductivity (C++
        ``Evaluate_ThermalConductivity``; arguments are log10 rho and log10 T)."""
        logrho, logT = torch.broadcast_tensors(logrho, logT)
        out = (logT > self.T[-1]) | (logrho > self.RHO[-1])
        res = self.table(logrho, logT, X)
        if bool(out.any()):
            idx = out.nonzero(as_tuple=True)
            lr, lt, Xo = logrho[idx], logT[idx], X[idx]
            Ye = (Xo * _iso(cst.Z_ISO, Xo) / _iso(cst.A_ISO, Xo)).sum(-1)
            Tdeg = 0.36 * (lr + torch.log10(Ye)) + 7.34
            a = self.nondegenerate(lr, lt, Xo)
            b = self.degenerate(lr, lt, Xo)
            blend = 5.0 * (a * (lt - 0.9 * Tdeg) + b * (1.1 * Tdeg - lt)) / Tdeg
            v = torch.where(lt > 1.1 * Tdeg, a, torch.where(lt < 0.9 * Tdeg, b, blend))
            res = res.clone()
            res[idx] = v
        return res

    # C++ name
    Evaluate_ThermalConductivity = evaluate

    # ------------------------------------------------------------------
    @staticmethod
    def nondegenerate(logrho, logT, X):
        """Iben (1975), Appendix A (ApJ 196, 525)."""
        A = _iso(cst.A_ISO, X)
        Z = _iso(cst.Z_ISO, X)
        Ye = (Z * X / A).sum(-1)
        mu_e = 1.0 / Ye
        T = 10.0 ** logT
        rho = 10.0 ** logrho
        T6 = T / 1.0e6
        delta = rho * T6 ** -1.5 / mu_e
        ld = torch.log10(delta)
        eta0 = 10.0 ** (-0.52255 + 2.0 * ld / 3.0)
        lt1 = -3.2862 + torch.log10(delta * (1 + 0.024417 * delta))
        a1 = -3.29243 + torch.log10(delta * (1 + 0.02804 * delta))
        b1 = -4.80946 + torch.log10(delta ** 2 * (1 + 9.376 / eta0 ** 2))
        logtheta = torch.where(ld <= 0.645, lt1,
                   torch.where(ld < 2.0, a1,
                   torch.where(ld > 2.5, b1, 2 * a1 * (2.5 - ld) + 2 * b1 * (ld - 2.0))))
        a2 = torch.log10(1 + 0.021876 * delta)
        b2 = torch.log10(0.4 * eta0 * (1 + 4.1124 / eta0 ** 2))
        PnkT = torch.where(ld < 1.5, 1 + 0.021876 * delta,
               torch.where(ld > 2.0, 0.4 * eta0 * (1 + 4.1124 / eta0 ** 2),
                           10.0 ** (2 * a2 * (2.0 - ld) + 2 * b2 * (ld - 1.5))))
        ndn = torch.where(delta < 40.0, 1.0 - 0.01 * delta * (2.8966 - 0.034838 * delta),
                          (1.5 / eta0) * (1.0 - 0.8225 / eta0 ** 2))
        XZ2A = (Z ** 2 * X / A).sum(-1)
        lam = 9.24735e-3 * (delta / PnkT) * T6 ** -0.5 * (mu_e * XZ2A + ndn)
        alpha = 0.5 * torch.log10(lam)
        lY = torch.where(alpha <= -3.0, 0.937 - 0.111 * alpha,
             torch.where(alpha > 0.0, 0.24 - 0.6 * alpha, 0.24 - alpha * (0.55 + 0.0689 * alpha)))
        lC = torch.where(alpha <= -2.5, 1.27 - 0.1 * alpha,
             torch.where(alpha > 0.5, 0.843 - 0.785 * alpha, 0.727 - alpha * (0.511 + 0.0778 * alpha)))
        Zc = (A[1:] * X[..., 1:]).sum(-1) / 12.0
        opac = (X[..., 0] * 10.0 ** lY + Zc * 10.0 ** lC) / (T6 * 10.0 ** logtheta)
        return torch.log10(4 * cst.a * cst.c * T ** 3 / (3 * rho * opac))

    @staticmethod
    def degenerate(logrho, logT, X):
        """Degenerate electrons: ee (Shternin & Yakovlev 2006, partially
        degenerate extension of Cassisi et al. 2007) + ei (Potekhin et al. 1999)."""
        pi, hbar, c, e, kB, me, af = math.pi, cst.hbar, cst.c, cst.e_c, cst.k_B, cst.M_e, cst.alpha_f
        A = _iso(cst.A_ISO, X)
        Zi = _iso(cst.Z_ISO, X)
        rho = 10.0 ** logrho
        T = 10.0 ** logT
        Ye = (Zi * X / A).sum(-1)
        Yi = (X / A).sum(-1)
        n_e = rho * cst.N_A * Ye
        n_i = rho * cst.N_A * Yi
        p_F = hbar * (3 * pi ** 2 * n_e) ** (1 / 3)
        k_F = p_F / hbar
        x_r = p_F / (me * c)
        gamma_r = torch.sqrt(1 + x_r ** 2)
        m_s = me * gamma_r
        v_F = p_F / m_s
        T_F = (m_s - me) * c ** 2 / kB
        omega_pe = torch.sqrt(4 * pi * e ** 2 * n_e / m_s)
        beta = x_r / gamma_r
        T_p = hbar * omega_pe / kB
        y = math.sqrt(3.0) * T_p / T
        Ac = 12.2 + 25.2 * beta ** 3
        Cc = 8.0 / 150 + 0.05714 * beta ** 4
        Bc = Ac * torch.exp((0.123636 + 0.016234 * beta ** 2) / Cc)
        D = 0.1558 * y ** (1 - 0.75 * beta)
        yb = y * beta
        I = ((10.0 / 63 - (8.0 / 315) / (1 + 0.0435 * y)) * torch.log1p(128.56 / (37.1 * y + 10.83 * y ** 2 + y ** 3)) / beta
             + beta ** 3 * (2.404 / Bc + (Cc - 2.404 / Bc) / (1 + 0.1 * yb)) * torch.log1p(Bc / (Ac * yb + yb ** 2))
             + (beta / (1.0 + D)) * (Cc + 18.52 * beta ** 2 * D / Bc) * torch.log1p(Bc / (Ac * y + 10.83 * yb ** 2 + yb ** (8 / 3))))
        nu_ee = (me * c ** 2 / hbar) * (6 * af ** 1.5 / pi ** 2.5) * x_r * y * torch.sqrt(beta) * I
        t = 25.0 * T / T_F
        b = 135.0 / math.sqrt(32.0 * pi ** 7)
        nu_ee = nu_ee * (1 + t ** 2) / (1 + t + b * t ** 2 * torch.sqrt(T / T_F))

        u2 = 13.0
        Zeff = (Zi * X).sum(-1)
        ai = (4 * pi * n_i / 3.0) ** (-1 / 3)
        Gamma = (Zeff * e) ** 2 / (ai * kB * T)
        beta = pi * af * Zeff * v_F / c
        qD = torch.sqrt(3 * Gamma) / ai
        kTF2 = (af / pi) * (torch.sqrt(1 + x_r ** 2) / x_r) * (2 * k_F) ** 2
        qi2 = qD ** 2 * (1 + 0.06 * Gamma) * torch.exp(-torch.sqrt(Gamma))
        w = u2 * (2 * k_F / qD) ** 2 * (1 + beta / 3.0)
        qs2 = (qi2 + kTF2) * torch.exp(-beta)
        s = qs2 / (2 * k_F) ** 2
        ls = torch.log((1 + s) / s)
        emw = torch.exp(-w)
        diff = expint_e1_scaled(s * w) - emw * expint_e1_scaled(s * w + w)   # e^{sw}(E1(sw)-E1(sw+w))
        L1_small_s = 0.5 * (expint_e1(w) + torch.log(w) + EULER_GAMMA)
        L2_small_s = 0.5 * (emw - 1 + w) / w
        L1_big_w = 0.5 * (ls - 1 / (s + 1))
        L2_big_w = (2 * s + 1) / (2 * s + 2) - s * ls
        L1_small_w = w * ((2 * s + 1) / (2 * s + 2) - s * ls)
        L2_small_w = w * ((1 - 3 * s - 6 * s ** 2) / (4 * s + 4) + 1.5 * ls)
        L1_gen = 0.5 * (ls + (s / (s + 1)) * (1 - emw) - (1 + s * w) * diff)
        L2_gen = 0.5 * ((emw - 1 + w) / w - (s ** 2 / (s + 1)) * (1 - emw) - 2 * s * ls + s * (2 + s * w) * diff)
        L1 = torch.where(s < 0.005, L1_small_s, torch.where(1 / w < 0.005, L1_big_w,
                         torch.where(w < 0.005, L1_small_w, L1_gen)))
        L2 = torch.where(s < 0.005, L2_small_s, torch.where(1 / w < 0.005, L2_big_w,
                         torch.where(w < 0.005, L2_small_w, L2_gen)))
        Aeff = (X * A).sum(-1)
        omega_pi = torch.sqrt(4 * pi * (Zeff * e) ** 2 * n_i / (Aeff * cst.amu))
        eta0 = 0.19 / Zeff ** (1 / 6)
        eta = kB * T / (hbar * omega_pi)
        vc = v_F / c
        Gk = (eta / torch.sqrt(eta ** 2 + eta0 ** 2)) * (1 + 0.122 * beta ** 2) \
            + 0.0105 * (1 - 1 / Zeff) * (1 + vc ** 3 * beta) * eta / (eta ** 2 + 0.0081) ** 1.5
        Lam = (L1 - vc ** 2 * L2) * Gk
        nu_ei = (4 * pi * Zeff ** 2 * e ** 4 * n_i / (p_F ** 2 * v_F)) * Lam
        nu = nu_ei + nu_ee
        kappa = (pi ** 2 / 3.0) * n_e * kB ** 2 * T / (m_s * nu)
        return torch.log10(kappa)

    # ------------------------------------------------------------------
    def opacity(self, rho, T, X):
        """Total opacity: radiative (0.2 + Kramers) combined with conduction,
        as in ``Shells::Calculate_Opacity``."""
        rad = 0.2 + 1.0e23 * rho * T ** -3.5
        sigma = 10.0 ** self.evaluate(torch.log10(rho), torch.log10(T), X)
        kcond = 4 * cst.a * cst.c * T ** 3 / (3 * rho * sigma)
        return 1.0 / (1.0 / kcond + 1.0 / rad)
