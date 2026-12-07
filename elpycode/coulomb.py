"""Ion-ion Coulomb interactions of a fully ionized plasma.

The excess free energy of the one-component plasma (OCP) of ions with
coupling parameter Gamma = (Ze)^2 / (a_i k T) is the fit of Potekhin &
Chabrier (2000), Phys. Rev. E 62, 8554 (doi:10.1103/PhysRevE.62.8554), for
the Coulomb liquid.  It reduces to the Debye-Hueckel limit
f = -Gamma^{3/2}/sqrt(3) for Gamma << 1 and to u ~ -0.9 Gamma for Gamma >> 1.
The same function gives

* the Coulomb correction of the equation of state (``CoulombIons``), with
  the linear mixing rule F = N_A k T sum_j Y_j f(Gamma_j),
  Gamma_j = Z_j^{5/3} Gamma_e;
* the thermodynamic screening factor of the nuclear reactions,
  H_12 = f(Gamma_1) + f(Gamma_2) - f(Gamma_12) with Gamma_12 = (Z_1 + Z_2)^{5/3} Gamma_e
  (Salpeter 1954; DeWitt, Graboske & Cooper 1973).

The solid phase (Gamma > 175) is described by the liquid fit, and quantum
corrections of the ion motion are neglected.
"""
from __future__ import annotations

import math

import torch

from . import constants as cst

A1, A2 = -0.9070, 0.62954
A3 = -math.sqrt(3.0) / 2.0 - A1 / math.sqrt(A2)
B1, B2, B3, B4 = 0.00456, 211.6, -0.0001, 0.00462


def f_ocp(G: torch.Tensor) -> torch.Tensor:
    """Excess free energy per ion, F / (N k T)."""
    sq = torch.sqrt(G)
    return (A1 * (torch.sqrt(G * (A2 + G)) - A2 * torch.log(torch.sqrt(G / A2) + torch.sqrt(1.0 + G / A2)))
            + 2.0 * A3 * (sq - torch.atan(sq))
            + B1 * (G - B2 * torch.log1p(G / B2))
            + 0.5 * B3 * torch.log1p(G * G / B4))


def u_ocp(G: torch.Tensor) -> torch.Tensor:
    """Excess internal energy per ion, U / (N k T) = Gamma df/dGamma."""
    return (G.pow(1.5) * (A1 / torch.sqrt(A2 + G) + A3 / (1.0 + G))
            + B1 * G * G / (B2 + G) + B3 * G * G / (B4 + G * G))


def gdu_ocp(G: torch.Tensor) -> torch.Tensor:
    """Gamma d(u_ocp)/dGamma."""
    sq = torch.sqrt(G)
    du = (A1 * (1.5 * sq / torch.sqrt(A2 + G) - 0.5 * G * sq / (A2 + G).pow(1.5))
          + A3 * (1.5 * sq / (1.0 + G) - G * sq / (1.0 + G) ** 2)
          + B1 * (2.0 * G / (B2 + G) - G * G / (B2 + G) ** 2)
          + 2.0 * B3 * B4 * G / (B4 + G * G) ** 2)
    return G * du


def gamma_e(rho: torch.Tensor, T: torch.Tensor, Ye: torch.Tensor) -> torch.Tensor:
    """Electron coupling parameter e^2 / (a_e k T), a_e = (3 / 4 pi n_e)^{1/3}."""
    ne = rho * cst.N_A * Ye
    ae = (3.0 / (4.0 * math.pi * ne)).pow(1.0 / 3.0)
    return cst.e_c ** 2 / (ae * cst.k_B * T)


class CoulombIons:
    """Ion-ion Coulomb correction to the equation of state (linear mixing)."""

    @staticmethod
    def evaluate(rho: torch.Tensor, T: torch.Tensor, X: torch.Tensor):
        from .eos.fermions import Thermo
        Z = torch.as_tensor(cst.Z_ISO, dtype=X.dtype, device=X.device)
        A = torch.as_tensor(cst.A_ISO, dtype=X.dtype, device=X.device)
        Y = X / A                                    # mol / g of each species
        Ye = (Y * Z).sum(-1)
        Ge = gamma_e(rho, T, Ye)
        G = Ge[..., None] * Z.pow(5.0 / 3.0)         # [..., 7]
        R = cst.N_A * cst.k_B
        f = (Y * f_ocp(G)).sum(-1)
        g = (Y * u_ocp(G)).sum(-1)
        h = (Y * gdu_ocp(G)).sum(-1)
        # dGamma/drho = Gamma / (3 rho), dGamma/dT = -Gamma / T
        return Thermo(p=rho * R * T * g / 3.0, u=R * T * g, s=R * (g - f),
                      dpdrho=R * T * (g + h / 3.0) / 3.0, dpdT=rho * R * (g - h) / 3.0,
                      dudrho=R * T * h / (3.0 * rho), dudT=R * (g - h),
                      dsdrho=-R * (g - h) / (3.0 * rho), dsdT=R * (g - h) / T)


def screening_factor(rho: torch.Tensor, T: torch.Tensor, Ye: torch.Tensor, z1: float, z2: float) -> torch.Tensor:
    """Enhancement factor exp(H_12) of a reaction between charges z1 and z2."""
    Ge = gamma_e(rho, T, Ye)
    f = lambda z: f_ocp(Ge * z ** (5.0 / 3.0))
    return torch.exp(f(z1) + f(z2) - f(z1 + z2))
