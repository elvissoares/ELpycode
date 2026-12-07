"""Equation of state: ions + photons + electron-positron pairs.

``EoS.evaluate(rho, T, X)`` works on whole tensors (one value per shell) and
returns an :class:`EoSResult`.  ``id_eos`` follows the C++ code:

* 0: pressureless (dust)
* 1: polytropic gas (gamma = 7/5)
* 2: ions + photons + pairs (tabulated Helmholtz free energy)

With id_eos = 2 the ion-ion Coulomb correction of
:class:`elpycode.coulomb.CoulombIons` is included by default (``coulomb=True``);
``coulomb=False`` gives the EoS of the C++ code and of the thesis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .. import constants as cst
from ..utils import ion_molar_abundance, ion_mean_charge, electrons_per_baryon
from .fermions import Fermions, InterpolatedFermions, Thermo

__all__ = ["EoS", "EoSResult", "Ions", "Photons", "Fermions", "InterpolatedFermions", "Thermo"]


class Ions:
    """Ideal Boltzmann gas of fully ionized nuclei."""

    @staticmethod
    def evaluate(rho, T, Yi) -> Thermo:
        n = rho * cst.N_A * Yi
        p = n * cst.k_B * T
        u = 1.5 * p / rho
        # Sackur-Tetrode with the mean ion mass m = amu / Yi.  (The C++ version
        # used the specific energy in place of the energy per ion, which only
        # shifts s by a density-dependent constant; derivatives were analytic.)
        m = cst.amu / Yi
        nq = (2.0 * math.pi * m * cst.k_B * T / cst.h ** 2).pow(1.5)
        s = n * cst.k_B * (torch.log(nq / n) + 2.5) / rho
        zero = torch.zeros_like(p)
        return Thermo(p=p, u=u, s=s,
                      dpdrho=cst.N_A * Yi * cst.k_B * T, dpdT=n * cst.k_B,
                      dudrho=zero, dudT=1.5 * n * cst.k_B / rho,
                      dsdrho=-cst.k_B * cst.N_A * Yi / rho, dsdT=1.5 * cst.k_B * cst.N_A * Yi / T)


class Photons:
    """Black-body radiation in LTE."""

    @staticmethod
    def evaluate(rho, T) -> Thermo:
        p = cst.a * T ** 4 / 3.0
        u = 3.0 * p / rho
        s = (rho * u + p) / (T * rho)
        return Thermo(p=p, u=u, s=s, dpdrho=torch.zeros_like(p), dpdT=4.0 * p / T,
                      dudrho=-u / rho, dudT=4.0 * u / T, dsdrho=-s / rho, dsdT=3.0 * s / T)


@dataclass
class EoSResult:
    P: torch.Tensor
    u: torch.Tensor
    s: torch.Tensor
    dPdrho: torch.Tensor
    dPdT: torch.Tensor
    dudrho: torch.Tensor
    dudT: torch.Tensor
    dsdrho: torch.Tensor
    dsdT: torch.Tensor
    gamma: torch.Tensor
    cs: torch.Tensor
    cv: torch.Tensor
    cp: torch.Tensor


class EoS:
    def __init__(self, id_eos: int = 2, table: str | None = None, coulomb: bool = True):
        self.id_eos = id_eos
        self.coulomb = coulomb
        self._table = table
        self._pairs = None
        self.ions = Ions()
        self.photons = Photons()

    @property
    def pairs(self) -> InterpolatedFermions:
        if self._pairs is None:  # the table is read only when needed
            self._pairs = InterpolatedFermions(self._table)
        return self._pairs

    def evaluate(self, rho: torch.Tensor, T: torch.Tensor, X: torch.Tensor) -> EoSResult:
        if self.id_eos == 0:
            z = torch.zeros_like(rho * T)
            return EoSResult(*([z] * 13))

        if self.id_eos == 1:
            R = cst.N_A * cst.k_B
            gamma = 7.0 / 5.0
            K = 1.0 + (R / rho ** (gamma - 1.0)) * (T - 1.0e7)
            P = K * rho ** gamma
            cv = torch.full_like(P, R / (gamma - 1.0))
            u = (P / rho) / (gamma - 1.0)
            z = torch.zeros_like(P)
            return EoSResult(P=P, u=u, s=z, dPdrho=gamma * rho ** (gamma - 1.0) + R * (T - 1.0e7), dPdT=R * rho,
                             dudrho=P / rho ** 2, dudT=cv, dsdrho=z, dsdT=z,
                             gamma=torch.full_like(P, gamma), cs=torch.sqrt(gamma * P / rho),
                             cv=cv, cp=gamma * cv)

        if self.id_eos == 2:
            Yi = ion_molar_abundance(X)
            Ye = electrons_per_baryon(X)
            th = self.ions.evaluate(rho, T, Yi) + self.photons.evaluate(rho, T) + self.pairs.evaluate(rho, T, Ye)
            if self.coulomb:
                from ..coulomb import CoulombIons
                th = th + CoulombIons.evaluate(rho, T, X)
            gamma = (rho / th.p) * th.dpdrho
            cs = torch.sqrt(th.dpdrho - th.dpdT * th.dsdrho / th.dsdT)
            return EoSResult(P=th.p, u=th.u, s=th.s, dPdrho=th.dpdrho, dPdT=th.dpdT,
                             dudrho=th.dudrho, dudT=th.dudT, dsdrho=th.dsdrho, dsdT=th.dsdT,
                             gamma=gamma, cs=cs, cv=th.dudT, cp=th.dudT + th.dpdT / rho)

        raise ValueError(f"unknown id_eos = {self.id_eos}")

    # composition helpers kept with the C++ names
    Ion_MolarAbundance = staticmethod(ion_molar_abundance)
    Ion_MeanCharge = staticmethod(ion_mean_charge)
    ElectronsPerBaryons = staticmethod(electrons_per_baryon)
