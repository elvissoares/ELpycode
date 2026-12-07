"""iso7 alpha-chain nuclear network (4He, 12C, 16O, 20Ne, 24Mg, 28Si, 56Ni).

Rates from Caughlan & Fowler (1988), except 40Ca(a,g)44Ti and its inverse
(Woosley et al. 1978), as in the C++ ``Nuclear_Network``.

Differences from the C++ implementation:

* every routine acts on a batch of shells (``rho``, ``T`` of shape [B],
  ``X`` of shape [B, 7]);
* the composition-independent rates are evaluated once per call of
  :meth:`NuclearNetwork.integrate` (rho and T are frozen during the
  operator-split burning step), only the Si<->Ni rates are re-evaluated;
* the stiff system is integrated by a batched 4th-order Rosenbrock method
  (Shampine 1982 coefficients) with an independent adaptive step for every
  shell; finished or inert shells are dropped from the active set;
* two Jacobian entries of the C++ code are corrected: d(dX_He/dt)/dX_Ni used
  the enum value ``rni2si`` instead of ``rate[rni2si]``, and
  d(dX_Ne/dt)/dX_Mg had the wrong sign (checked against autograd in the tests);
* NSE (Saha equations for He/Si/Ni) is solved by a vectorized bisection in
  log space, without overflow at low temperature.
"""
from __future__ import annotations

import math

import torch

from . import constants as cst
from .utils import DTYPE, electrons_per_baryon

HE4, C12, O16, NE20, MG24, SI28, NI56 = range(7)

REACTIONS = ("rcag", "roga", "r3a", "rg3a", "r1212", "r1216", "r1616", "roag",
             "rnega", "rneag", "rmgga", "rmgag", "rsiga", "rcaag", "rtiga",
             "rsi2ni", "rni2si")


def _A(like):
    return torch.as_tensor(cst.A_ISO, dtype=like.dtype, device=like.device)


def _B(like):
    return torch.as_tensor(cst.B_ISO, dtype=like.dtype, device=like.device)


class NuclearNetwork:
    """Batched iso7 network.

    ``screening``: ``"thermo"`` (default), False (no screening, as in the C++
    runs and the thesis) or True (the linear factor 1 + H of the C++ code,
    disabled there).  ``"thermo"`` is the thermodynamic enhancement exp(H_12), H_12 = f(Gamma_1) + f(Gamma_2) -
    f(Gamma_12), with the Coulomb free energy of :mod:`elpycode.coulomb`
    (weak to strong screening).  Only the forward (capture and fusion) rates
    are screened, as in the C++ code."""

    def __init__(self, screening: bool | str = "thermo"):
        self.screening = screening

    # ------------------------------------------------------------------
    # reaction rates
    # ------------------------------------------------------------------
    def temperature_rates(self, rho: torch.Tensor, T: torch.Tensor) -> dict:
        """All rates that do not depend on the composition."""
        TT9 = T * 1.0e-9
        T9r = TT9
        T9 = TT9.clamp(max=10.0)
        T912 = torch.sqrt(T9)
        T913 = T9.pow(1.0 / 3.0)
        T923 = T913 * T913
        T943 = T9 * T913
        T953 = T9 * T923
        T932 = T9 * T912
        T92 = T9 * T9
        T93 = T9 * T92
        T9r32 = T9r * torch.sqrt(T9r)
        T9i = 1.0 / T9
        T9i13 = 1.0 / T913
        T9i23 = 1.0 / T923
        T9i32 = 1.0 / T932
        T9ri = 1.0 / T9r
        exp = torch.exp
        r = {}

        # triple alpha
        r2abe = 7.40e5 * T9i32 * exp(-1.0663 * T9i) + 4.164e9 * T9i23 * exp(-13.49 * T9i13 - T92 / 0.009604) * \
            (1.0 + 0.031 * T913 + 8.009 * T923 + 1.732 * T9 + 49.883 * T943 + 27.426 * T953)
        rbeac = 130.0 * T9i32 * exp(-3.3364 * T9i) + 2.510e7 * T9i23 * exp(-23.57 * T9i13 - T92 / 0.055225) * \
            (1.0 + 0.018 * T913 + 5.249 * T923 + 0.650 * T9 + 19.176 * T943 + 6.034 * T953)
        tail = 0.1 * 1.35e-7 * T9i32 * exp(-24.811 * T9i)
        low = 0.01 + 0.2 * (1.0 + 4.0 * exp(-(0.025 * T9i).pow(3.263))) / (1.0 + 4.0 * exp(-(T9 / 0.025).pow(9.227)))
        term = torch.where(T9 > 0.08, 2.90e-16 * r2abe * rbeac + tail, 2.90e-16 * r2abe * rbeac * low + tail)
        r["r3a"] = term * rho * rho / 6.0
        r["rg3a"] = 2.0e20 * T9r32 * exp(-84.424 * T9ri) * term

        # 12C + 12C
        T9a = T9 / (1.0 + 0.0396 * T9)
        term = 4.27e26 * T9a.pow(5.0 / 6.0) * T9i32 * exp(-84.165 / T9a.pow(1.0 / 3.0) - 2.12e-3 * T93)
        r["r1212"] = 0.5 * rho * term

        # 12C + 16O (only for T9 >= 0.5)
        T9c = T9.clamp(min=0.5)
        T9a = T9c / (1.0 + 0.055 * T9c)
        T9a13 = T9a.pow(1.0 / 3.0)
        term = 1.72e31 * T9a.pow(5.0 / 6.0) * T9c.pow(-1.5) * exp(-106.594 / T9a13) / \
            (exp(-0.18 * T9a * T9a) + 1.06e-3 * exp(2.562 * T9a13 * T9a13))
        r["r1216"] = torch.where(T9 >= 0.5, rho * term, torch.zeros_like(term))

        # 16O + 16O
        term = 7.10e36 * T9i23 * exp(-135.93 * T9i13 - 0.629 * T923 - 0.445 * T943 + 0.0103 * T92)
        r["r1616"] = 0.5 * rho * term

        # 12C(a,g)16O and inverse
        term = 1.04e8 * exp(-32.120 * T9i13 - T92 / 12.222016) / (T92 * (1.0 + 0.0489 * T9i23) ** 2) \
            + 1.76e8 * exp(-32.120 * T9i13) / (T92 * (1.0 + 0.2654 * T9i23) ** 2) \
            + 1.25e3 * T9i32 * exp(-27.499 * T9i) + 1.43e-2 * T92 * T93 * exp(-15.541 * T9i)
        term = 1.7 * term
        r["rcag"] = rho * term
        r["roga"] = 5.13e10 * T9r32 * exp(-83.111 * T9ri) * term

        # 16O(a,g)20Ne and inverse
        term = 9.37e9 * T9i23 * exp(-39.757 * T9i13 - T92 / 2.515396) \
            + 62.1 * T9i32 * exp(-10.297 * T9i) + 538.0 * T9i32 * exp(-12.226 * T9i) + 13.0 * T92 * exp(-20.093 * T9i)
        r["roag"] = rho * term
        r["rnega"] = 5.65e10 * T9r32 * exp(-54.937 * T9ri) * term

        # 20Ne(a,g)24Mg and inverse
        t1 = 4.11e11 * T9i23 * exp(-46.766 * T9i13 - T92 / 4.923961) * \
            (1.0 + 0.009 * T913 + 0.882 * T923 + 0.055 * T9 + 0.749 * T943 + 0.119 * T953)
        t2 = 5.27e3 * T9i32 * exp(-15.869 * T9i) + 6.51e3 * T912 * exp(-16.223 * T9i)
        t3 = 0.1 * (42.1 * T9i32 * exp(-9.115 * T9i) + 32.0 * T9i23 * exp(-9.383 * T9i))
        term = (t1 + t2 + t3) / (1.0 + 5.0 * exp(-18.960 * T9i))
        r["rneag"] = rho * term
        r["rmgga"] = 6.01e10 * T9r32 * exp(-108.059 * T9ri) * term

        # 24Mg(a,g)28Si and inverse
        t1 = 47.8 * T9i32 * exp(-13.506 * T9i) + 2.38e3 * T9i32 * exp(-15.218 * T9i) \
            + 2.47e2 * T932 * exp(-15.147 * T9i) + 0.1 * (1.72e-9 * T9i32 * exp(-5.028 * T9i)
                                                         + 1.25e-3 * T9i32 * exp(-7.929 * T9i)
                                                         + 24.3 * T9i * exp(-11.523 * T9i))
        term = t1 / (1.0 + 5.0 * exp(-15.882 * T9i))
        r["rmgag"] = rho * term
        r["rsiga"] = 6.27e10 * T9r32 * exp(-115.862 * T9ri) * term

        # 40Ca(a,g)44Ti and inverse
        term = 4.66e24 * T9i23 * exp(-76.435 * T9i13 * (1.0 + 1.650e-2 * T9 + 5.973e-3 * T92 - 3.889e-4 * T93))
        r["rcaag"] = rho * term
        r["rtiga"] = 6.843e10 * T9r32 * exp(-59.510 * T9ri) * term

        # prefactors of the 28Si <-> 56Ni rates (evaluated where T9 > 2.5)
        T9s = T9.clamp(min=2.5)
        r["_si2ni_fac"] = T9s.pow(-4.5) * exp(239.42 / T9s - 74.741) * rho ** 3 * r["rcaag"]
        r["_ni2si_fac"] = T9s.pow(4.5) * exp(-274.12 / T9s + 74.914) * r["rtiga"] / rho ** 3
        r["_hot"] = T9 > 2.5
        r["_rho"], r["_T"] = rho, T
        return r

    @staticmethod
    def composition_rates(r: dict, Y: torch.Tensor) -> dict:
        """Add the Si<->Ni rates (and their Y-derivatives) to a rate dict."""
        yhe = Y[..., HE4].clamp(min=1.0e-300)
        on = r["_hot"] & (Y[..., C12] + Y[..., O16] <= 0.004)
        z = torch.zeros_like(yhe)
        si2ni = r["_si2ni_fac"] * yhe ** 3 * Y[..., SI28]
        ni2si_raw = r["_ni2si_fac"] / yhe ** 3
        capped = ni2si_raw >= 1.0e20
        ni2si = ni2si_raw.clamp(max=1.0e20)
        out = dict(r)
        out["rsi2ni"] = torch.where(on, si2ni, z)
        out["rni2si"] = torch.where(on, ni2si, z)
        out["rsi2nida"] = torch.where(on, 3.0 * r["_si2ni_fac"] * yhe ** 2 * Y[..., SI28], z)
        out["rsi2nidsi"] = torch.where(on, r["_si2ni_fac"] * yhe ** 3, z)
        out["rni2sida"] = torch.where(on & ~capped, -3.0 * ni2si / yhe, z)
        return out

    def calculate_rates(self, rho, T, Y) -> dict:
        return self._screen(self.composition_rates(self.temperature_rates(rho, T), Y), Y)

    def _screen(self, r: dict, Y: torch.Tensor) -> dict:
        if self.screening == "thermo":
            return self.thermodynamic_screening(r, Y)
        if self.screening:
            return self.electron_screening(r, Y)
        return r

    @staticmethod
    def thermodynamic_screening(r: dict, Y: torch.Tensor) -> dict:
        from .coulomb import screening_factor
        Z = cst.Z_ISO
        Ye = (Y * torch.as_tensor(Z, dtype=Y.dtype, device=Y.device)).sum(-1)
        rho, T = r["_rho"], r["_T"]
        sf = lambda z1, z2: screening_factor(rho, T, Ye, z1, z2)
        out = dict(r)
        out["r3a"] = r["r3a"] * sf(2.0, 2.0) * sf(2.0, 4.0)        # 4He + 4He -> 8Be, 8Be + 4He
        for key, z1, z2 in (("r1212", Z[1], Z[1]), ("r1216", Z[1], Z[2]), ("r1616", Z[2], Z[2]),
                            ("rcag", Z[1], Z[0]), ("roag", Z[2], Z[0]), ("rneag", Z[3], Z[0]),
                            ("rmgag", Z[4], Z[0]), ("rcaag", 20.0, Z[0])):
            if key in out:
                out[key] = r[key] * sf(z1, z2)
        return out

    @staticmethod
    def electron_screening(r: dict, Y: torch.Tensor) -> dict:
        Z = cst.Z_ISO
        Ye = (Y * torch.as_tensor(Z, dtype=Y.dtype, device=Y.device)).sum(-1)
        rho, T = r["_rho"], r["_T"]

        def f(z1, z2):
            return 1.0 + 0.205 * ((z1 + z2) ** (5 / 3) - z1 ** (5 / 3) - z2 ** (5 / 3)) * (Ye * rho).pow(1 / 3) / (T * 1e-6)

        out = dict(r)
        for key, z1, z2 in (("r3a", Z[0], Z[0]), ("r1212", Z[1], Z[1]), ("r1216", Z[1], Z[2]),
                            ("r1616", Z[2], Z[2]), ("rcag", Z[1], Z[0]), ("roag", Z[2], Z[0]),
                            ("rneag", Z[3], Z[0]), ("rmgag", Z[4], Z[0]), ("rcaag", 20.0, Z[0])):
            out[key] = r[key] * f(z1, z2)
        return out

    # ------------------------------------------------------------------
    # right-hand side and Jacobian
    # ------------------------------------------------------------------
    @staticmethod
    def _ydot(r: dict, Y: torch.Tensor) -> torch.Tensor:
        he, c, o, ne, mg, si, ni = Y.unbind(-1)
        dhe = (3.0 * c * r["rg3a"] - 3.0 * he ** 3 * r["r3a"] - c * he * r["rcag"] + c * c * r["r1212"]
               + 0.5 * c * o * r["r1216"] + o * r["roga"] + o * o * r["r1616"] - o * he * r["roag"]
               + ne * r["rnega"] - ne * he * r["rneag"] + mg * r["rmgga"] - mg * he * r["rmgag"]
               + si * r["rsiga"] - 7.0 * r["rsi2ni"] * he + 7.0 * r["rni2si"] * ni)
        dc = (he ** 3 * r["r3a"] - c * r["rg3a"] + o * r["roga"] - c * he * r["rcag"]
              - 2.0 * c * c * r["r1212"] - c * o * r["r1216"])
        do = (-o * r["roga"] + c * he * r["rcag"] - c * o * r["r1216"] - 2.0 * o * o * r["r1616"]
              - o * he * r["roag"] + ne * r["rnega"])
        dne = c * c * r["r1212"] + o * he * r["roag"] - ne * r["rnega"] + mg * r["rmgga"] - ne * he * r["rneag"]
        dmg = 0.5 * c * o * r["r1216"] - mg * r["rmgga"] + ne * he * r["rneag"] + si * r["rsiga"] - mg * he * r["rmgag"]
        dsi = (0.5 * c * o * r["r1216"] + o * o * r["r1616"] - si * r["rsiga"] + mg * he * r["rmgag"]
               - he * r["rsi2ni"] + ni * r["rni2si"])
        dni = he * r["rsi2ni"] - ni * r["rni2si"]
        return torch.stack([dhe, dc, do, dne, dmg, dsi, dni], -1)

    @staticmethod
    def _ydot_jacobian(r: dict, Y: torch.Tensor) -> torch.Tensor:
        """K[..., i, j] = d(dY_i/dt)/dY_j."""
        he, c, o, ne, mg, si, ni = Y.unbind(-1)
        K = torch.zeros(Y.shape + (7,), dtype=Y.dtype, device=Y.device)
        K[..., HE4, HE4] = (-9.0 * he * he * r["r3a"] - c * r["rcag"] - o * r["roag"] - ne * r["rneag"]
                            - mg * r["rmgag"] - 7.0 * r["rsi2ni"] - 7.0 * r["rsi2nida"] * he
                            + 7.0 * r["rni2sida"] * ni)
        K[..., HE4, C12] = 3.0 * r["rg3a"] - he * r["rcag"] + 2.0 * c * r["r1212"] + 0.5 * o * r["r1216"]
        K[..., HE4, O16] = r["roga"] + 0.5 * c * r["r1216"] + 2.0 * o * r["r1616"] - he * r["roag"]
        K[..., HE4, NE20] = r["rnega"] - he * r["rneag"]
        K[..., HE4, MG24] = r["rmgga"] - he * r["rmgag"]
        K[..., HE4, SI28] = r["rsiga"] - 7.0 * r["rsi2nidsi"] * he
        K[..., HE4, NI56] = 7.0 * r["rni2si"]

        K[..., C12, HE4] = 3.0 * he * he * r["r3a"] - c * r["rcag"]
        K[..., C12, C12] = -r["rg3a"] - he * r["rcag"] - 4.0 * c * r["r1212"] - o * r["r1216"]
        K[..., C12, O16] = r["roga"] - c * r["r1216"]

        K[..., O16, HE4] = c * r["rcag"] - o * r["roag"]
        K[..., O16, C12] = he * r["rcag"] - o * r["r1216"]
        K[..., O16, O16] = -r["roga"] - c * r["r1216"] - 4.0 * o * r["r1616"] - he * r["roag"]
        K[..., O16, NE20] = r["rnega"]

        K[..., NE20, HE4] = o * r["roag"] - ne * r["rneag"]
        K[..., NE20, C12] = 2.0 * c * r["r1212"]
        K[..., NE20, O16] = he * r["roag"]
        K[..., NE20, NE20] = -r["rnega"] - he * r["rneag"]
        K[..., NE20, MG24] = r["rmgga"]

        K[..., MG24, HE4] = ne * r["rneag"] - mg * r["rmgag"]
        K[..., MG24, C12] = 0.5 * o * r["r1216"]
        K[..., MG24, O16] = 0.5 * c * r["r1216"]
        K[..., MG24, NE20] = he * r["rneag"]
        K[..., MG24, MG24] = -r["rmgga"] - he * r["rmgag"]
        K[..., MG24, SI28] = r["rsiga"]

        K[..., SI28, HE4] = mg * r["rmgag"] - r["rsi2ni"] - r["rsi2nida"] * he + r["rni2sida"] * ni
        K[..., SI28, C12] = 0.5 * o * r["r1216"]
        K[..., SI28, O16] = 0.5 * c * r["r1216"] + 2.0 * o * r["r1616"]
        K[..., SI28, MG24] = he * r["rmgag"]
        K[..., SI28, SI28] = -r["rsiga"] - r["rsi2nidsi"] * he
        K[..., SI28, NI56] = r["rni2si"]

        K[..., NI56, HE4] = r["rsi2ni"] + r["rsi2nida"] * he - r["rni2sida"] * ni
        K[..., NI56, SI28] = r["rsi2nidsi"] * he
        K[..., NI56, NI56] = -r["rni2si"]
        return K

    def calculate_derivatives(self, rho, T, X) -> torch.Tensor:
        """dX/dt for mass fractions X [..., 7]."""
        A = _A(X)
        Y = X / A
        return A * self._ydot(self.calculate_rates(rho, T, Y), Y)

    def calculate_jacobian(self, rho, T, X) -> torch.Tensor:
        """d(dX_i/dt)/dX_j, shape [..., 7, 7]."""
        A = _A(X)
        Y = X / A
        K = self._ydot_jacobian(self.calculate_rates(rho, T, Y), Y)
        return K * (A.unsqueeze(-1) / A.unsqueeze(-2))

    # ------------------------------------------------------------------
    # energetics
    # ------------------------------------------------------------------
    @staticmethod
    def energy_generated(dXdt: torch.Tensor) -> torch.Tensor:
        """Specific nuclear energy generation rate (erg/g/s) from dX/dt."""
        return (cst.N_A * _B(dXdt) * cst.keV2erg * dXdt / _A(dXdt)).sum(-1)

    @staticmethod
    def energy_generated_integrated(X, Xi, dt) -> torch.Tensor:
        """Mean energy generation rate over dt from the change Xi -> X."""
        return (-cst.N_A * _B(X) * cst.keV2erg * (Xi - X) / (_A(X) * dt)).sum(-1)

    # ------------------------------------------------------------------
    # nuclear statistical equilibrium
    # ------------------------------------------------------------------
    @staticmethod
    def nuclear_statistical_equilibrium(rho, T, n_iter: int = 100) -> torch.Tensor:
        """He/Si/Ni NSE composition from the Saha equations, shape [..., 7]."""
        rho, T = torch.broadcast_tensors(torch.as_tensor(rho, dtype=DTYPE), torch.as_tensor(T, dtype=DTYPE))
        B = cst.B_ISO
        kT = cst.k_B * T
        lx = math.log(5.943e33) + 1.5 * torch.log(T / 1.0e9) - torch.log(rho * cst.N_A)
        ln_r1 = math.log(5.03071e16) + 13.0 * lx + (14 * B[0] - B[6]) * cst.keV2erg / kT   # He/Ni
        ln_r2 = math.log(8.28237e6) + 6.0 * lx + (7 * B[0] - B[5]) * cst.keV2erg / kT      # He/Si

        def f(ly):
            return torch.exp(14.0 * ly - ln_r1) + torch.exp(ly) + torch.exp(7.0 * ly - ln_r2) - 1.0

        lo = torch.full_like(rho, -700.0)
        hi = torch.zeros_like(rho)
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            pos = f(mid) > 0
            hi = torch.where(pos, mid, hi)
            lo = torch.where(pos, lo, mid)
        ly = 0.5 * (lo + hi)
        X = torch.zeros(rho.shape + (7,), dtype=rho.dtype, device=rho.device)
        X[..., HE4] = torch.exp(ly)
        X[..., SI28] = torch.exp(7.0 * ly - ln_r2)
        X[..., NI56] = 1.0 - X[..., SI28] - X[..., HE4]
        return X

    @staticmethod
    def nse_timescale(rho, T):
        """Time to reach NSE, as in the C++ code (s)."""
        return rho.pow(0.2) * torch.exp(1.797e11 / T - 40.5)

    # ------------------------------------------------------------------
    # stiff integration
    # ------------------------------------------------------------------
    # Shampine (1982) Rosenbrock coefficients (Numerical Recipes 'stiff')
    GAM = 1.0 / 2.0
    A21, A31, A32 = 2.0, 48.0 / 25.0, 6.0 / 25.0
    C21, C31, C32 = -8.0, 372.0 / 25.0, 12.0 / 5.0
    C41, C42, C43 = -112.0 / 125.0, -54.0 / 125.0, -2.0 / 5.0
    B1, B2, B3, B4 = 19.0 / 9.0, 1.0 / 2.0, 25.0 / 108.0, 125.0 / 108.0
    E1, E2, E3, E4 = 17.0 / 54.0, 7.0 / 36.0, 0.0, 125.0 / 108.0
    SAFETY, GROW, PGROW, SHRNK, PSHRNK, ERRCON = 0.9, 1.5, -0.25, 0.5, -1.0 / 3.0, 0.1296

    def integrate(self, X0: torch.Tensor, rho: torch.Tensor, T: torch.Tensor, dt,
                  atol: float = 1.0e-8, rtol: float = 1.0e-6, h0=1.0e-9,
                  max_steps: int = 100000):
        """Burn every shell for a time dt at fixed (rho, T).

        Returns (X, h_next): the new mass fractions [B, 7] and the last
        accepted step size of each shell (to restart the next call)."""
        X0 = torch.as_tensor(X0, dtype=DTYPE)
        rho = torch.as_tensor(rho, dtype=DTYPE).expand(X0.shape[:-1])
        T = torch.as_tensor(T, dtype=DTYPE).expand(X0.shape[:-1])
        nb = X0.shape[0]
        A = _A(X0)
        dt = torch.as_tensor(dt, dtype=DTYPE).expand(nb).clone()
        y = X0 / A                                   # integrate molar abundances Y
        r_T = self.temperature_rates(rho, T)
        t = torch.zeros(nb, dtype=DTYPE)
        h = torch.as_tensor(h0, dtype=DTYPE).expand(nb).clone()
        hnext = h.clone()
        active = dt > 0
        eye = torch.eye(7, dtype=DTYPE)
        # tolerances expressed for X = A Y
        steps = 0
        while bool(active.any()):
            steps += 1
            if steps > max_steps:
                raise RuntimeError("NuclearNetwork.integrate: too many steps")
            idx = active.nonzero(as_tuple=True)[0]
            rs = {k: (v[idx] if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in r_T.items()}
            ys, ts, hs, dts = y[idx], t[idx], h[idx], dt[idx]
            hs = torch.minimum(hs, dts - ts)

            def rhs(Y):
                rr = self._screen(self.composition_rates(rs, Y), Y)
                return self._ydot(rr, Y), rr

            f0, rr0 = rhs(ys)
            K = self._ydot_jacobian(rr0, ys)
            hcol = hs.unsqueeze(-1)
            M = eye / (self.GAM * hs).view(-1, 1, 1) - K
            LU, piv = torch.linalg.lu_factor(M)
            solve = lambda b: torch.linalg.lu_solve(LU, piv, b.unsqueeze(-1)).squeeze(-1)
            g1 = solve(f0)
            f2, _ = rhs(ys + self.A21 * g1)
            g2 = solve(f2 + self.C21 * g1 / hcol)
            f3, _ = rhs(ys + self.A31 * g1 + self.A32 * g2)
            g3 = solve(f3 + (self.C31 * g1 + self.C32 * g2) / hcol)
            g4 = solve(f3 + (self.C41 * g1 + self.C42 * g2 + self.C43 * g3) / hcol)
            ynew = ys + self.B1 * g1 + self.B2 * g2 + self.B3 * g3 + self.B4 * g4
            err = self.E1 * g1 + self.E2 * g2 + self.E3 * g3 + self.E4 * g4
            scale = atol + rtol * torch.maximum(ys.abs(), ynew.abs()) * A
            errmax = (err * A / scale).abs().amax(-1)
            errmax = torch.where(torch.isfinite(errmax), errmax, torch.full_like(errmax, 1e10))
            ok = errmax <= 1.0
            grow = torch.where(errmax > self.ERRCON, self.SAFETY * errmax.clamp(min=1e-30).pow(self.PGROW),
                               torch.full_like(errmax, self.GROW))
            shrink = torch.maximum(self.SAFETY * errmax.pow(self.PSHRNK), torch.full_like(errmax, self.SHRNK))
            y[idx] = torch.where(ok.unsqueeze(-1), ynew, ys)
            t[idx] = torch.where(ok, ts + hs, ts)
            hn = torch.where(ok, hs * grow, hs * shrink)
            # keep the natural step (not the one clipped at the end of dt)
            h[idx] = torch.where(ok & (hs < h[idx]) & (ts + hs >= dts), h[idx], hn)
            hnext[idx] = torch.where(ok, hs * grow, hnext[idx])
            active[idx] = t[idx] < dt[idx] * (1.0 - 1.0e-12)
        self.last_steps = steps
        return y * A, hnext
