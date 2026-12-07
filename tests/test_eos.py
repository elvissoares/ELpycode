"""EoS tests (C++ testbench test1/test2) and regression against the C++ code."""
import math

import pytest
import torch

from elpycode.eos import EoS, Fermions, InterpolatedFermions
from elpycode.eos.fermi import fermi_dirac
from conftest import t


@pytest.fixture(scope="module")
def table():
    return InterpolatedFermions()


@pytest.mark.parametrize("k", [0.5, 1.5, 2.5])
def test_fermi_dirac_nondegenerate_limit(k):
    eta = t(-25.0)
    ref = math.gamma(k + 1) * math.exp(-25.0) * (1 - math.exp(-25.0) / 2 ** (k + 1))
    assert float(fermi_dirac(k, eta, t(0.0))) == pytest.approx(ref, rel=1e-7)


@pytest.mark.parametrize("k", [0.5, 1.5, 2.5])
def test_fermi_dirac_degenerate_limit(k):
    eta = 1.0e3
    ref = eta ** (k + 1) / (k + 1) * (1 + math.pi ** 2 * k * (k + 1) / (6 * eta ** 2)
                                      + 7 * math.pi ** 4 * (k + 1) * k * (k - 1) * (k - 2) / (360 * eta ** 4))
    assert float(fermi_dirac(k, t(eta), t(0.0))) == pytest.approx(ref, rel=1e-10)


def test_fermi_dirac_relativistic_closed_form():
    # F_{1/2} + beta F_{3/2} at eta >> 1 is the number integral; check against
    # the exact T = 0 value: int_0^eta x^{1/2} (1 + beta x/2)^{1/2} (1 + beta x) dx
    eta, beta = 2.0e4, 0.05
    x = torch.linspace(0, 1, 200001) * eta
    f = torch.sqrt(x) * torch.sqrt(1 + 0.5 * beta * x) * (1 + beta * x)
    exact0 = torch.trapezoid(f, x)
    val = fermi_dirac(0.5, t(eta), t(beta)) + beta * fermi_dirac(1.5, t(eta), t(beta))
    assert float(val) == pytest.approx(float(exact0), rel=1e-6)


@pytest.mark.parametrize("eta", [-5.0, 0.0, 3.0, 14.9, 15.1, 50.0, 1.0e3])
def test_fermi_dirac_eta_derivative_matches_autograd(eta):
    e = t(eta).requires_grad_(True)
    beta = t(0.3)
    F = fermi_dirac(1.5, e, beta)
    g, = torch.autograd.grad(F, e)
    assert float(fermi_dirac(1.5, t(eta), beta, deriv=1)) == pytest.approx(float(g), rel=1e-6)


def test_fermi_dirac_continuous_at_split():
    a = fermi_dirac(1.5, t(15.0 - 1e-9), t(0.1))
    b = fermi_dirac(1.5, t(15.0 + 1e-9), t(0.1))
    assert float(a) == pytest.approx(float(b), rel=1e-9)


def test_direct_fermions_thermodynamic_consistency():
    """test2: Maxwell relations of the direct (non-tabulated) pairs EoS."""
    fe = Fermions()
    rho = t([1e2, 1e5, 1e7, 1e9, 1e6])
    T = t([1e7, 1e8, 3e8, 1e9, 2e10])
    th = fe.evaluate(rho, T, torch.full_like(rho, 0.5))
    assert torch.allclose(th.dsdrho, -th.dpdT / rho ** 2, rtol=1e-8)
    assert torch.allclose(th.dudrho, (th.p - T * th.dpdT) / rho ** 2, rtol=1e-6, atol=0)
    assert torch.allclose(th.dudT, T * th.dsdT, rtol=1e-8)


def test_direct_fermions_derivatives_match_finite_differences():
    fe = Fermions()
    rho, T, Ye = t([1e7, 3e9]), t([3e8, 5e9]), t([0.5, 0.5])
    th = fe.evaluate(rho, T, Ye)
    h = 1e-6
    dp = (fe.evaluate(rho * (1 + h), T, Ye).p - fe.evaluate(rho * (1 - h), T, Ye).p) / (2 * h * rho)
    assert torch.allclose(th.dpdrho, dp, rtol=1e-6)


def test_table_reproduces_nodes(table):
    i = torch.tensor([20, 80, 120, 150])
    j = torch.tensor([30, 40, 50, 60])
    rho = 10 ** table.logrho[i] * (1 + 1e-13)
    T = 10 ** table.logT[j] * (1 + 1e-13)
    th = table._interpolate(rho, T, torch.ones_like(rho))
    assert torch.allclose(th.p, rho ** 2 * table.tab[1, 0, i, j], rtol=1e-10)


def test_table_close_to_direct(table):
    rho = t([1e2, 1e5, 1e7, 1e9, 3e9])
    T = t([1e7, 1e8, 3e8, 1e9, 5e9])
    Ye = torch.full_like(rho, 0.5)
    a = table._interpolate(rho, T, Ye)
    b = Fermions().evaluate(rho, T, Ye)
    assert torch.allclose(a.p, b.p, rtol=1e-4)
    assert torch.allclose(a.u, b.u, rtol=1e-3)


def test_table_falls_back_outside(table):
    rho, T, Ye = t([1e8, 1e8]), t([1e9, 3e11]), t([0.5, 0.5])   # second point above the table
    th = table.evaluate(rho, T, Ye)
    ref = Fermions().evaluate(rho[1:], T[1:], Ye[1:])
    assert float(th.p[1]) == pytest.approx(float(ref.p[0]), rel=1e-12)


# values printed by the C++ EoS (eos.cpp, id_eos = 2, X_C = X_O = 0.5)
CPP_EOS = [
    # rho, T, P, u, cs, cv, dudrho
    (1e2, 1e7, 4.90968786958369e+16, 738215285747139, 28575903.9658442, 70944589.6415951, 207815380004.715),
    (1e5, 1e8, 8.59165358990874e+20, 1.32734062909888e+16, 118313689.139966, 51551860.9008929, 53624045349.8306),
    (1e7, 3e8, 8.72875064313058e+23, 1.65250127876072e+17, 355987160.613357, 22855000.1467783, 8373394678.88514),
    (1e9, 1e9, 4.93717027241084e+26, 1.27001517161954e+18, 815117000.557218, 17809436.510041, 484704779.068282),
    (3e9, 5e9, 2.28677959917229e+27, 2.02555448584665e+18, 1012633998.21945, 39511886.3564216, 226962693.197378),
    (1e8, 4e7, 2.15334387604999e+25, 4.8757561575914e+17, 543432329.06376, 9893406.60014416, 2150809018.45857),
]


def test_eos_matches_cpp(co):
    ref = t(CPP_EOS)
    eos = EoS(2, coulomb=False)
    r = eos.evaluate(ref[:, 0], ref[:, 1], co.expand(len(ref), 7))
    for k, name in enumerate(["P", "u", "cs", "cv", "dudrho"]):
        assert torch.allclose(getattr(r, name), ref[:, 2 + k], rtol=1e-9), name


def test_eos_differentiable_in_density(co):
    """Autograd through the table gives dP/drho."""
    eos = EoS(2, coulomb=False)
    rho = t([1e6, 1e8]).requires_grad_(True)
    T = t([1e8, 1e9])
    r = eos.evaluate(rho, T, co.expand(2, 7))
    g, = torch.autograd.grad(r.P.sum(), rho)
    assert torch.allclose(g, r.dPdrho.detach(), rtol=1e-8)
