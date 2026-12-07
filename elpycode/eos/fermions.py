"""Electron-positron pairs: direct Fermi-Dirac evaluation and the tabulated
Helmholtz free energy (quintic Hermite interpolation, Timmes & Swesty 2000).

Changes with respect to the C++ ``Fermions`` / ``InterpolatedFermions``:

* all routines act on whole batches of (rho, T, Ye) at once;
* eta(n, T) is found by a vectorized safeguarded Newton method;
* thermodynamic derivatives of the direct evaluation come from autograd.
  eta(rho, T) is made differentiable by unrolling three Newton steps from the
  converged root, which makes its derivatives exact up to 7th order, so the
  3rd/4th mixed derivatives needed to build the table are exact instead of the
  Richardson-extrapolated finite differences of
  ``Fermions::Evaluate_FreeEnergyDerivatives``.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import torch

from .. import constants as cst
from ..utils import DTYPE, DEVICE
from .fermi import fermi_dirac

SQRT2 = math.sqrt(2.0)
# B_mu * N_A of the C++ code: 8 pi (m_e c / h)^3 / 3
NB = 8.0 * math.pi * (cst.M_e * cst.c / cst.h) ** 3 / 3.0
# A of the C++ code
AP = math.pi * cst.M_e ** 4 * cst.c ** 5 / (3.0 * cst.h ** 3)
MC2 = cst.M_e * cst.c ** 2


@dataclass
class Thermo:
    """Thermodynamic state of one EoS component (all fields are tensors)."""
    p: torch.Tensor
    u: torch.Tensor
    s: torch.Tensor
    dpdrho: torch.Tensor
    dpdT: torch.Tensor
    dudrho: torch.Tensor
    dudT: torch.Tensor
    dsdrho: torch.Tensor
    dsdT: torch.Tensor

    def __add__(self, other: "Thermo") -> "Thermo":
        return Thermo(*[getattr(self, f) + getattr(other, f) for f in self.__dataclass_fields__])

    @staticmethod
    def where(mask: torch.Tensor, a: "Thermo", b: "Thermo") -> "Thermo":
        return Thermo(*[torch.where(mask, getattr(a, f), getattr(b, f)) for f in a.__dataclass_fields__])


# ---------------------------------------------------------------------------
# Direct evaluation
# ---------------------------------------------------------------------------
class Fermions:
    """Ideal electron-positron gas with arbitrary degeneracy and relativity."""

    max_iter = 80

    @staticmethod
    def beta(T: torch.Tensor) -> torch.Tensor:
        return cst.k_B * T / MC2

    # --- densities as functions of (eta, beta) -------------------------------
    @staticmethod
    def number_density(eta, beta, deriv: int = 0):
        """Net electron number density n_- - n_+ (deriv=1: d/deta)."""
        ep = -eta - 2.0 / beta
        sgn = 1.0 if deriv == 0 else -1.0  # d(ep)/d(eta) = -1
        f12 = fermi_dirac(0.5, eta, beta, deriv) - sgn * fermi_dirac(0.5, ep, beta, deriv)
        f32 = fermi_dirac(1.5, eta, beta, deriv) - sgn * fermi_dirac(1.5, ep, beta, deriv)
        return 3.0 * SQRT2 * NB * beta.pow(1.5) * (f12 + beta * f32)

    @staticmethod
    def pressure(eta, beta):
        ep = -eta - 2.0 / beta
        f32 = fermi_dirac(1.5, eta, beta) + fermi_dirac(1.5, ep, beta)
        f52 = fermi_dirac(2.5, eta, beta) + fermi_dirac(2.5, ep, beta)
        return 16.0 * SQRT2 * AP * beta.pow(2.5) * (f32 + 0.5 * beta * f52)

    @staticmethod
    def energy_density(eta, beta):
        """Kinetic energy of electrons and positrons plus 2 m c^2 per positron."""
        ep = -eta - 2.0 / beta
        f32 = fermi_dirac(1.5, eta, beta) + fermi_dirac(1.5, ep, beta)
        f52 = fermi_dirac(2.5, eta, beta) + fermi_dirac(2.5, ep, beta)
        p12 = fermi_dirac(0.5, ep, beta)
        p32 = fermi_dirac(1.5, ep, beta)
        return 24.0 * SQRT2 * AP * beta.pow(1.5) * (beta * (f32 + beta * f52) + 2.0 * (p12 + beta * p32))

    # --- root finding ------------------------------------------------------
    def eta_search(self, n: torch.Tensor, T: torch.Tensor, tol: float = 1e-13) -> torch.Tensor:
        """Solve n_net(eta, beta(T)) = n for eta (no gradient)."""
        with torch.no_grad():
            beta = self.beta(T)
            lo = -1.0 / beta + 1e-12 * (1.0 + 1.0 / beta)
            hi = torch.full_like(n, 1.0e12)
            # initial guess: degenerate or non-degenerate limit
            xF = cst.hbar * (3.0 * math.pi ** 2 * n).pow(1.0 / 3.0) / (cst.M_e * cst.c)
            eta_deg = (torch.sqrt(1.0 + xF ** 2) - 1.0) / beta
            nq = 2.0 * (2.0 * math.pi * cst.M_e * cst.k_B * T / cst.h ** 2).pow(1.5)
            eta_nd = torch.log(n / nq)
            eta = torch.where(eta_deg > 2.0, eta_deg, eta_nd)
            eta = torch.maximum(torch.minimum(eta, hi), lo + 1e-3 * (1.0 / beta))
            logn = torch.log(n)
            for _ in range(self.max_iter):
                nc = self.number_density(eta, beta)
                f = torch.log(nc) - logn
                lo = torch.where(f < 0, eta, lo)
                hi = torch.where(f > 0, eta, hi)
                dfde = self.number_density(eta, beta, deriv=1) / nc
                new = eta - f / dfde
                bad = ~torch.isfinite(new) | (new <= lo) | (new >= hi)
                bis = torch.where(hi - lo > 1e3 * (1.0 + lo.abs()), torch.sqrt(lo.clamp(min=1.0) * hi), 0.5 * (lo + hi))
                new = torch.where(bad, bis, new)
                done = (new - eta).abs() <= tol * (1.0 + eta.abs())
                eta = new
                if bool(done.all()):
                    break
            return eta

    def eta_differentiable(self, rho, T, Ye, n_newton: int = 3):
        """eta(rho, T) with autograd support (unrolled Newton steps)."""
        n = rho * cst.N_A * Ye
        eta = self.eta_search(n.detach(), T.detach())
        beta = self.beta(T)
        logn = torch.log(n)
        for _ in range(n_newton):
            nc = self.number_density(eta, beta)
            eta = eta - (torch.log(nc) - logn) * nc / self.number_density(eta, beta, deriv=1)
        return eta

    # --- thermodynamics ----------------------------------------------------
    def state(self, rho, T, Ye):
        """p, specific u and specific s as differentiable functions of (rho, T)."""
        eta = self.eta_differentiable(rho, T, Ye)
        beta = self.beta(T)
        n = rho * cst.N_A * Ye
        p = self.pressure(eta, beta)
        e = self.energy_density(eta, beta)
        u = e / rho
        s = ((e + p) / T - eta * cst.k_B * n) / rho
        return p, u, s, eta

    def evaluate(self, rho, T, Ye) -> Thermo:
        rho = torch.as_tensor(rho, dtype=DTYPE).detach().clone().requires_grad_(True)
        T = torch.as_tensor(T, dtype=DTYPE).detach().clone().requires_grad_(True)
        Ye = torch.as_tensor(Ye, dtype=DTYPE)
        with torch.enable_grad():
            p, u, s, _ = self.state(rho, T, Ye)
            dp = torch.autograd.grad(p.sum(), (rho, T), retain_graph=True)
            du = torch.autograd.grad(u.sum(), (rho, T), retain_graph=True)
            ds = torch.autograd.grad(s.sum(), (rho, T))
        return Thermo(p.detach(), u.detach(), s.detach(), dp[0], dp[1], du[0], du[1], ds[0], ds[1])

    def free_energy_derivatives(self, rho, T):
        """Helmholtz free energy f = u - T s (per gram, Ye = 1) and the nine
        derivatives stored in the table: f, f_d, f_t, f_dd, f_tt, f_dt,
        f_ddt, f_dtt, f_ddtt (d: density, t: temperature)."""
        rho = torch.as_tensor(rho, dtype=DTYPE).detach().clone().requires_grad_(True)
        T = torch.as_tensor(T, dtype=DTYPE).detach().clone().requires_grad_(True)
        one = torch.ones_like(rho)
        with torch.enable_grad():
            p, u, s, _ = self.state(rho, T, one)
            f = u - T * s
            g = lambda y, x: torch.autograd.grad(y.sum(), x, create_graph=True)[0]
            fd = g(f, rho)
            ft = g(f, T)
            fdd = g(fd, rho)
            ftt = g(ft, T)
            fdt = g(fd, T)
            fddt = g(fdd, T)
            fdtt = g(fdt, T)
            fddtt = g(fddt, T)
        return [v.detach() for v in (f, fd, ft, fdd, ftt, fdt, fddt, fdtt, fddtt)]


# ---------------------------------------------------------------------------
# Tabulated free energy
# ---------------------------------------------------------------------------
def _psi(z):
    """Quintic Hermite basis functions and their first two derivatives."""
    z2, z3 = z * z, z * z * z
    z4, z5 = z3 * z, z3 * z2
    psi0 = -6 * z5 + 15 * z4 - 10 * z3 + 1
    dpsi0 = -30 * z4 + 60 * z3 - 30 * z2
    ddpsi0 = -120 * z3 + 180 * z2 - 60 * z
    psi1 = -3 * z5 + 8 * z4 - 6 * z3 + z
    dpsi1 = -15 * z4 + 32 * z3 - 18 * z2 + 1
    ddpsi1 = -60 * z3 + 96 * z2 - 36 * z
    psi2 = 0.5 * (-z5 + 3 * z4 - 3 * z3 + z2)
    dpsi2 = 0.5 * (-5 * z4 + 12 * z3 - 9 * z2 + 2 * z)
    ddpsi2 = 0.5 * (-20 * z3 + 36 * z2 - 18 * z + 2)
    return (psi0, psi1, psi2), (dpsi0, dpsi1, dpsi2), (ddpsi0, ddpsi1, ddpsi2)


def _basis(x, d):
    """Weights W[deriv][..., corner, order] for one direction.

    corner 0 is the lower grid point, corner 1 the upper one; order k
    multiplies the k-th derivative stored in the table."""
    (p0, p1, p2), (dp0, dp1, dp2), (ddp0, ddp1, ddp2) = _psi(x)
    (m0, m1, m2), (dm0, dm1, dm2), (ddm0, ddm1, ddm2) = _psi(1.0 - x)
    d2 = d * d
    W0 = torch.stack([torch.stack([p0, p1 * d, p2 * d2], -1),
                      torch.stack([m0, -m1 * d, m2 * d2], -1)], -2)
    W1 = torch.stack([torch.stack([dp0 / d, dp1, dp2 * d], -1),
                      torch.stack([-dm0 / d, dm1, -dm2 * d], -1)], -2)
    W2 = torch.stack([torch.stack([ddp0 / d2, ddp1 / d, ddp2], -1),
                      torch.stack([ddm0 / d2, -ddm1 / d, ddm2], -1)], -2)
    return W0, W1, W2


class InterpolatedFermions:
    """Pairs EoS from the tabulated free energy ``input/free_energy-pairs.dat``.

    The table holds f(rho Ye, T) per unit mass with Ye = 1 and its derivatives
    on a grid uniform in log10(rho Ye) and log10(T).  Points outside the table
    fall back to the direct ``Fermions`` evaluation (only that subset)."""

    def __init__(self, filename: str | None = None):
        if filename is None:
            filename = os.path.join(os.path.dirname(__file__), "..", "..", "input", "free_energy-pairs.dat")
        self.filename = os.path.abspath(filename)
        with open(self.filename) as fh:
            fh.readline()
            N = int(float(fh.readline().split("=")[1]))
            M = int(float(fh.readline().split("=")[1]))
        data = np.loadtxt(self.filename, comments="#").reshape(M, N, 11)
        self.logrho = torch.as_tensor(data[0, :, 0], dtype=DTYPE, device=DEVICE)
        self.logT = torch.as_tensor(data[:, 0, 1], dtype=DTYPE, device=DEVICE)
        # columns: f fd ft fdd ftt fdt fddt fdtt fddtt -> tab[order_rho, order_T, i, j]
        cols = {(0, 0): 2, (1, 0): 3, (0, 1): 4, (2, 0): 5, (0, 2): 6,
                (1, 1): 7, (2, 1): 8, (1, 2): 9, (2, 2): 10}
        tab = np.zeros((3, 3, N, M))
        for (od, ot), col in cols.items():
            tab[od, ot] = data[:, :, col].T
        self.tab = torch.as_tensor(tab, dtype=DTYPE, device=DEVICE)
        self.rho_grid = 10.0 ** self.logrho
        self.T_grid = 10.0 ** self.logT
        self.dlogrho = float(self.logrho[1] - self.logrho[0])
        self.dlogT = float(self.logT[1] - self.logT[0])
        self.direct = Fermions()

    def in_table(self, rho, T, Ye):
        lr = torch.log10(rho * Ye)
        lt = torch.log10(T)
        return (lr >= self.logrho[0]) & (lr <= self.logrho[-1]) & (lt >= self.logT[0]) & (lt <= self.logT[-1])

    def _interpolate(self, rho, T, Ye) -> Thermo:
        din = rho * Ye
        N, M = self.logrho.numel(), self.logT.numel()
        i = torch.floor((torch.log10(din) - self.logrho[0]) / self.dlogrho).long().clamp(0, N - 2)
        j = torch.floor((torch.log10(T) - self.logT[0]) / self.dlogT).long().clamp(0, M - 2)
        dd = self.rho_grid[i + 1] - self.rho_grid[i]
        dt = self.T_grid[j + 1] - self.T_grid[j]
        xd = ((din - self.rho_grid[i]) / dd).clamp(min=0.0)
        xt = ((T - self.T_grid[j]) / dt).clamp(min=0.0)
        Wd = _basis(xd, dd)
        Wt = _basis(xt, dt)
        # corner values C[..., od, ot, cd, ct]
        ii = torch.stack([i, i + 1], -1)            # [..., 2]
        jj = torch.stack([j, j + 1], -1)
        C = self.tab[:, :, ii.unsqueeze(-1), jj.unsqueeze(-2)]   # [3,3,...,2,2]
        C = C.movedim(0, -1).movedim(0, -1)                       # [...,2,2,3,3]

        def H(a, b):
            return torch.einsum("...cdot,...co,...dt->...", C, Wd[a], Wt[b])

        F = H(0, 0)
        Fd = H(1, 0)
        Ft = H(0, 1)
        Fdd = H(2, 0)
        Ftt = H(0, 2)
        Fdt = H(1, 1)
        p = din ** 2 * Fd
        dpdT = din ** 2 * Fdt
        dpdrho = Ye * (din ** 2 * Fdd + 2.0 * din * Fd)
        s = -Ft * Ye
        dsdT = -Ftt * Ye
        dsdrho = -Fdt * Ye ** 2
        u = Ye * F + T * s
        dudT = T * dsdT
        dudrho = Ye ** 2 * Fd + T * dsdrho
        return Thermo(p, u, s, dpdrho, dpdT, dudrho, dudT, dsdrho, dsdT)

    def evaluate(self, rho, T, Ye) -> Thermo:
        rho, T, Ye = torch.broadcast_tensors(rho, T, Ye)
        inside = self.in_table(rho, T, Ye)
        out = self._interpolate(rho, T, Ye)
        if bool(inside.all()):
            return out
        # direct evaluation only for the points outside the table
        idx = (~inside).nonzero(as_tuple=True)
        r, t = rho[idx], T[idx]
        d = self.direct.evaluate(r.detach(), t.detach(), Ye[idx].detach())
        # first-order surrogates keep autograd gradients of p, u, s exact
        dr, dT = r - r.detach(), t - t.detach()
        d.p = d.p + d.dpdrho * dr + d.dpdT * dT
        d.u = d.u + d.dudrho * dr + d.dudT * dT
        d.s = d.s + d.dsdrho * dr + d.dsdT * dT
        fields = {}
        for f in out.__dataclass_fields__:
            v = getattr(out, f).clone()
            v[idx] = getattr(d, f).to(v.dtype)
            fields[f] = v
        return Thermo(**fields)


def generate_pairs_table(filename: str, logrho=(-6.0, 11.0, 171), logT=(4.0, 11.0, 71),
                         chunk: int = 32) -> None:
    """Write a free-energy table in the format of ``input/free_energy-pairs.dat``
    (test1 of the C++ testbench), with exact autograd derivatives."""
    lr = np.linspace(*logrho)
    lt = np.linspace(*logT)
    LT, LR = np.meshgrid(lt, lr, indexing="ij")      # T slow, rho fast
    rho = torch.as_tensor(10.0 ** LR.ravel(), dtype=DTYPE)
    T = torch.as_tensor(10.0 ** LT.ravel(), dtype=DTYPE)
    fe = Fermions()
    out = []
    for k in range(0, rho.numel(), chunk):
        out.append(torch.stack(fe.free_energy_derivatives(rho[k:k + chunk], T[k:k + chunk]), -1))
    vals = torch.cat(out).numpy()
    with open(filename, "w") as fh:
        fh.write("# EoS grid of quantities for by Rho/mu_e and T \n")
        fh.write(f"# Number of x1 points ={len(lr)}\n# Number of x2 points ={len(lt)}\n")
        fh.write("# Rho/mu_e  T  F  dFdrho  dFdT  d2FdRho2  d2FdT2   d2FdRhodT d3FdRho2dT d3FdRhodT2 d4FdRho2dT2\n")
        for a, b, row in zip(LR.ravel(), LT.ravel(), vals):
            fh.write(f"{a:.12g}\t{b:.12g}\t" + "\t".join(f"{v:.12e}" for v in row) + "\n")
