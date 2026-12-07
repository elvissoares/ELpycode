"""Thermal conductivity tests (C++ testbench test5) and regression against C++."""
import pytest
import torch

from elpycode.conductivity import ThermalConductivity, expint_e1, expint_e1_scaled
from conftest import t


@pytest.fixture(scope="module")
def cond():
    return ThermalConductivity()


def test_expint():
    x = t([1e-3, 0.1, 0.5, 1.0, 2.0, 10.0, 50.0])
    ref = t([6.33153936413615, 1.82292395841939, 0.559773594776161, 0.219383934395520,
             0.0489005107080611, 4.15696892968532e-06, 3.78326402955045e-24])
    assert torch.allclose(expint_e1(x), ref, rtol=1e-12)
    # no overflow for large arguments
    assert float(expint_e1_scaled(t(1e5))) == pytest.approx(1.0 / (1e5 + 1), rel=1e-9)


# log10(sigma) printed by the C++ code for X_C = X_O = 0.5
CPP_COND = [(-3, 5, 6.8575), (0, 6, 9.5405), (3, 7, 12.4185), (6, 8, 15.8975),
            (7.5, 8.5, 17.2405972638681), (9, 9, 18.297), (9.9, 8, 18.0015387920808),
            (10.5, 8, 18.3515199604668), (6, 9.5, 17.8690742956015), (8, 10, 19.3307920162737),
            (4, 9.2, 16.9771951370165)]


def test_conductivity_matches_cpp(cond, co):
    ref = t(CPP_COND)
    val = cond.evaluate(ref[:, 0], ref[:, 1], co.expand(len(ref), 7))
    # the degenerate branch uses an exact E1 (C++: trapezoid quadrature)
    assert torch.allclose(val, ref[:, 2], rtol=1e-6)


def test_conductivity_continuous_across_table_border(cond):
    X = t([0.0, 1.0, 0, 0, 0, 0, 0]).expand(2, 7)
    lr = t([7.0, 7.0])
    lt = t([9.0 - 1e-9, 9.0 + 1e-9])        # T table ends at log T = 9
    v = cond.evaluate(lr, lt, X)
    assert abs(float(v[1] - v[0])) < 0.15


def test_conductivity_scan_finite(cond):
    """test5: carbon conductivity on a (rho, T) scan, as in the testbench."""
    lr = torch.arange(-5.5, 12.0, 0.05)
    X = t([0.0, 1.0, 0, 0, 0, 0, 0]).expand(len(lr), 7)
    for lt in (5.0, 6.0, 7.0, 8.0, 9.0, 10.0):
        v = cond.evaluate(lr, torch.full_like(lr, lt), X)
        assert torch.isfinite(v).all()


def test_opacity_limits(cond, co):
    rho = t([1e-2, 1e8])
    T = t([1e8, 1e7])
    kap = cond.opacity(rho, T, co.expand(2, 7))
    # electron scattering + Kramers dominates at low density, conduction at high density
    assert float(kap[0]) == pytest.approx(0.2 + 1e23 * 1e-2 * 1e8 ** -3.5, rel=1e-3)
    assert float(kap[1]) < 1e-3
