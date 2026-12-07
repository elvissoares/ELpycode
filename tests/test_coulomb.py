"""Ion-ion Coulomb correction of the EoS and thermodynamic screening."""
import math

import pytest
import torch

from elpycode import EoS, NuclearNetwork, Star
from elpycode import constants as cst
from elpycode.coulomb import CoulombIons, f_ocp, gdu_ocp, screening_factor, u_ocp
from conftest import t

CO = [0, 0.5, 0.5, 0, 0, 0, 0]


def test_ocp_fit_limits_and_consistency():
    G = torch.logspace(-3, 3, 25)
    dlog = 1e-4
    u_num = (f_ocp(G * (1 + dlog)) - f_ocp(G * (1 - dlog))) / (2 * dlog)
    assert ((u_num - u_ocp(G)) / u_ocp(G)).abs().max() < 1e-6
    h_num = (u_ocp(G * (1 + dlog)) - u_ocp(G * (1 - dlog))) / (2 * dlog)
    assert ((h_num - gdu_ocp(G)) / gdu_ocp(G).abs()).abs().max() < 1e-6
    g = t(1e-4)                                   # Debye-Hueckel
    assert float(f_ocp(g) / (-g ** 1.5 / math.sqrt(3))) == pytest.approx(1.0, abs=1e-3)
    assert float(u_ocp(t(170.0)) / 170.0) == pytest.approx(-0.88, abs=0.02)   # strongly coupled OCP


def test_coulomb_eos_derivatives_and_thermodynamics():
    X = torch.tensor([CO] * 3)
    rho, T = t([1e6, 1e8, 1e10]), t([3e9, 1e8, 4e7])
    th = CoulombIons.evaluate(rho, T, X)
    eps = 1e-6
    num = lambda fn, x: (fn(x * (1 + eps)) - fn(x * (1 - eps))) / (2 * eps * x)
    checks = {"dpdrho": num(lambda r: CoulombIons.evaluate(r, T, X).p, rho),
              "dpdT": num(lambda x: CoulombIons.evaluate(rho, x, X).p, T),
              "dudrho": num(lambda r: CoulombIons.evaluate(r, T, X).u, rho),
              "dudT": num(lambda x: CoulombIons.evaluate(rho, x, X).u, T),
              "dsdrho": num(lambda r: CoulombIons.evaluate(r, T, X).s, rho),
              "dsdT": num(lambda x: CoulombIons.evaluate(rho, x, X).s, T)}
    for name, ref in checks.items():
        assert ((getattr(th, name) - ref) / ref).abs().max() < 1e-6, name
    F = lambda r: (lambda c: c.u - T * c.s)(CoulombIons.evaluate(r, T, X))
    assert ((rho ** 2 * num(F, rho) - th.p) / th.p).abs().max() < 1e-7       # p = rho^2 dF/drho
    full = EoS(2, coulomb=True).evaluate(rho, T, X)
    ideal = EoS(2, coulomb=False).evaluate(rho, T, X)
    rel = (full.P - ideal.P) / ideal.P
    assert bool((rel < 0).all()) and float(rel.abs().max()) < 0.03            # a few per cent softer


def test_coulomb_makes_massive_white_dwarfs_denser():
    rc = {}
    for flag in (False, True):
        star = Star(140, 1.40 * cst.M_Sun, 3e7, 3e7, CO, coulomb=flag)
        star.hydrostatic_equilibrium(rtol=1e-8, potential="helmholtz")
        rc[flag] = float(star.shell.Rho[0])
    assert rc[True] > 1.2 * rc[False]


def test_thermodynamic_screening():
    # weak limit: H = (G12^1.5 - G1^1.5 - G2^1.5)/sqrt(3)
    rho, T, Ye = t(1e2), t(1e9), t(0.5)
    from elpycode.coulomb import gamma_e
    Ge = float(gamma_e(rho, T, Ye))
    H = (12 ** 2.5 - 2 * 6 ** 2.5) * Ge ** 1.5 / math.sqrt(3)
    assert float(screening_factor(rho, T, Ye, 6.0, 6.0)) == pytest.approx(math.exp(H), rel=1e-3)
    # carbon detonation conditions: 20-40 % enhancement of 12C + 12C
    s = screening_factor(t([7e6, 3e7]), t([3e9, 3e9]), t([0.5, 0.5]), 6.0, 6.0)
    assert bool((s > 1.15).all() & (s < 1.45).all())
    X = torch.tensor([CO]); A = torch.as_tensor(cst.A_ISO)
    r0 = NuclearNetwork(screening=False).calculate_rates(t([1.5e7]), t([3e9]), X / A)
    r1 = NuclearNetwork(screening="thermo").calculate_rates(t([1.5e7]), t([3e9]), X / A)
    ratio = float(r1["r1212"] / r0["r1212"])
    assert ratio == pytest.approx(float(screening_factor(t(1.5e7), t(3e9), t(0.5), 6.0, 6.0)), rel=1e-12)
    assert float(r1["rg3a"] / r0["rg3a"]) == 1.0                         # inverse rates unscreened


def test_screening_is_used_in_the_integration():
    """The stiff integrator must burn with the same (screened) rates as
    calculate_derivatives."""
    X0 = torch.tensor([CO])
    rho, T, dt = t([1.5e7]), t([2.5e9]), 1e-9
    for scr in (False, "thermo"):
        net = NuclearNetwork(screening=scr)
        X1, _ = net.integrate(X0, rho, T, dt)
        rate = (X1 - X0)[0, 1] / dt
        ref = net.calculate_derivatives(rho, T, X0)[0, 1]
        assert float(rate / ref) == pytest.approx(1.0, rel=1e-4)
