"""Star tests: regression against the C++ code, conservation laws and the
dynamical tests of the C++ testbench (free fall, Sod shock, Sedov blast)."""
import math
import os

import pytest
import torch

from elpycode import OutDynamics, Star, read_initial_condition
from elpycode import constants as cst
from conftest import t

SHELLS = [0, 1, 50, 100, 200, 231]


@pytest.fixture
def case_a(input_path):
    """Case A, 232 shells, with the physics of the C++ runs."""
    return Star(initial_condition=os.path.join(input_path, "CaseA-N232-onepeak.dat"),
                coulomb=False, screening=False)


def test_reads_initial_condition(case_a, input_path):
    assert case_a.Nshells == 232
    assert case_a.eos.id_eos == 2
    assert case_a.gravity and case_a.reactions and case_a.luminosity and case_a.art_viscosity
    assert case_a.tau == 0.0 and not case_a.use_nse and not case_a.composition_energy
    star = Star(initial_condition=os.path.join(input_path, "CaseA-N232-onepeak.dat"))
    assert star.eos.coulomb and star.network.screening == "thermo"        # defaults
    M, R, V, T, X = read_initial_condition(os.path.join(input_path, "CaseA-N232-onepeak.dat"))
    assert float(case_a.Mass) == pytest.approx(float(M.sum()))
    assert torch.equal(case_a.shell.Rout, R) and torch.equal(case_a.shell.X, X)
    assert torch.equal(case_a.shell.Xi, X)


def test_init_keywords_and_errors(input_path):
    star = Star(initial_condition=os.path.join(input_path, "CaseA-N116-onepeak.dat"),
                gravity=False, luminosity=False, tau=2e-3, use_nse=True, composition_energy=True)
    assert star.Nshells == 116 and star.tau == 2e-3
    assert not star.gravity and not star.luminosity and star.use_nse and star.composition_energy
    with pytest.raises(ValueError):
        Star()
    with pytest.raises(ValueError):
        Star(10, cst.M_Sun, 1e7, 1e7, initial_condition="x.dat")


def test_interior_matches_cpp(case_a):
    s = case_a.shell
    assert float(case_a.gravitational_energy()) == pytest.approx(-8.0959189736763e+50, rel=1e-11)
    assert float(case_a.internal_energy()) == pytest.approx(5.6201824675185e+50, rel=1e-11)
    assert float(case_a.Luminosity) == pytest.approx(1.1430809327001e+34, rel=1e-9)
    case_a.dRdt()
    case_a.dRdotdt()
    case_a.thermal_conduction_equation()
    ref = t([  # Rho, P, kappa, L, dRdotdt, dTdt from the C++ code
        [84041430.600364, 1.6958568284268e+25, 2.3970643459197e-06, 3.6358887552291e+30, 14660003.342273, 3.4071505084538e-08],
        [81668486.290537, 1.6303873686361e+25, 2.5360274871234e-06, 1.8074772887499e+31, 7009125.0280821, 1.6860602432145e-07],
        [45288555.900458, 7.2180669986178e+24, 1.0976353974941e-05, 4.7851395078341e+31, -274585515.02468, 4.6434753538389e-07],
        [26711661.693866, 3.4510872963693e+24, 4.2854708725843e-05, 6.2711602012356e+31, 292417587.18644, 5.5516249214887e-07],
        [4912669.4925579, 3.0137713394481e+23, 0.0017929988153258, -1.0061635626831e+32, 14763050.149402, -6.8379011552852e-07],
        [204641.9744132, 2.3309782386399e+21, 0.059080406235556, -4.0568243043011e+33, -3361296444.4246, -8.7087927308501e-06]])
    j = torch.tensor(SHELLS)
    got = torch.stack([s.Rho[j], s.P[j], s.kappa[j], s.L[j], s.dRdotdt[j], s.dTdt[j]], -1)
    assert torch.allclose(got[:, :4], ref[:, :4], rtol=1e-10)
    assert torch.allclose(got[:, 4:], ref[:, 4:], rtol=1e-8)


def test_hydro_step_matches_cpp(case_a):
    case_a.reactions = False
    s = case_a.shell
    case_a.time_integration(0.0, 1e-4, 1e-8, 1e-10, 1)
    ref = t([[30453800.0733, 1465.9882924608], [38554300.035046, 700.9281308228],
             [127261998.62889, -27385.693169879], [176684001.45947, 29136.996210861],
             [295980000.07381, 1476.2871501488], [422922983.40521, -327724.50112327]])
    j = torch.tensor(SHELLS)
    assert torch.allclose(s.Rout[j], ref[:, 0], rtol=1e-11)
    assert torch.allclose(s.Rdot_out[j], ref[:, 1], rtol=1e-5)


def test_coupled_step_converges(case_a):
    """Burning + hydro + heat (id 3).  The converged temperature of the hottest
    shell; the C++ code reaches it only with rtol <= 1e-6 (4.76576e9 K)."""
    s = case_a.shell
    case_a.time_integration(0.0, 1e-4, 1e-6, 1e-8, 3)
    assert float(s.T[226]) == pytest.approx(4.765866e9, rel=1e-4)
    assert float(s.X[226, 1]) == pytest.approx(0.001325415676, rel=1e-5)


def test_adiabatic_energy_conservation(case_a):
    """K + Vg + U is conserved without burning and luminosity."""
    case_a.reactions = False
    case_a.luminosity = False
    case_a.update_interior()
    E = lambda: float(case_a.kinetic_energy() + case_a.gravitational_energy() + case_a.internal_energy())
    E0, Vg0 = E(), abs(float(case_a.gravitational_energy()))
    tt, dt = 0.0, 1e-4
    while tt < 0.01:
        tt, dt = case_a.time_integration(tt, dt, 1e-8, 1e-10, 3)
    assert float(case_a.kinetic_energy()) > 0
    assert abs(E() - E0) / Vg0 < 1e-7


def test_free_fall_homologous_collapse(co):
    """test12: pressureless uniform sphere against the analytic free fall."""
    R0, rho0 = 1e9, 1e7
    M = rho0 * cst.four_pi_o3 * R0 ** 3
    star = Star(100, M, rho0, 1e7, co, id_eos=0)
    star.art_viscosity = False
    star.reactions = False
    star.luminosity = False
    star.update_interior()
    s = star.shell
    tt, dt, tend = 0.0, 1e-3, 0.5
    while tend - tt > 1e-12:
        tt, dt = star.time_integration(tt, min(dt, tend - tt), 1e-9, 1e-11, 1)
    x = float(s.Rout[-1]) / R0
    t_analytic = math.sqrt(R0 ** 3 / (2 * cst.G * M)) * (math.sqrt(x * (1 - x)) + math.acos(math.sqrt(x)))
    assert t_analytic == pytest.approx(tt, rel=1e-7)
    q = (torch.arange(1, 101) / 100.0) ** (1 / 3)
    assert (s.Rout / s.Rout[-1] / q - 1).abs().max() < 1e-10


def test_sod_shock(co):
    """test13 (reduced): density jump 1 : 1/8, no gravity, hydro only (id 1)
    as in the C++ testbench."""
    n = 200
    star = Star(n, cst.M_Sun, 1e7, 1e4, co)
    star.reactions = False
    star.luminosity = False
    star.gravity = False
    s = star.shell
    rho = torch.where(torch.arange(n) < n // 5, t(1e7), t(0.125e7))
    s.Rout = (torch.cumsum(s.M / rho, 0) / cst.four_pi_o3) ** (1 / 3)
    star.update_interior()
    R0 = s.Rout.clone()
    P0 = s.P.clone()
    tt, dt = 0.0, 1e-4
    while tt < 0.05:
        tt, dt = star.time_integration(tt, dt, 1e-6, 1e-8, 1)
    assert float(star.kinetic_energy()) > 0
    # the interface moves outwards, a rarefaction enters the dense core and a
    # shock (compression, Q > 0) runs into the light envelope
    i = n // 5
    assert float(s.Rout[i - 1]) > float(R0[i - 1])
    assert float(s.P[i - 2]) < float(P0[i - 2])
    assert float(s.Q[i:].max()) > 0
    assert float(s.P[i + 1]) > float(P0[i + 1])


def test_sedov_blast_energy_injection(co):
    """test14 (reduced): constant energy injection in the central shell."""
    star = Star(100, cst.M_Sun, 1e7, 1e4, co)
    star.reactions = False
    star.luminosity = False
    star.gravity = False
    star.update_interior()
    s = star.shell
    s.Eps[0] = 1.0e4 * s.u[0]
    E = lambda: float(star.kinetic_energy() + star.internal_energy())
    E0 = E()
    tt, dt = 0.0, 1e-6
    while tt < 5e-5:
        tt, dt = star.time_integration(tt, dt, 1e-6, 1e-8, 3)
    injected = float(s.Eps[0] * s.M[0]) * tt
    assert (E() - E0) == pytest.approx(injected, rel=1e-3)
    assert float(s.Rdot_out[0]) > 0


def test_hydrostatic_equilibrium(co):
    """Case B model of Nomoto (1982), as built by caseB.cpp."""
    star = Star(131, 1.31 * cst.M_Sun, 3.0e8, 1.0e7, co)
    s = star.shell
    a = torch.arange(131, dtype=torch.float64)
    s.T = 10 ** (7.80 - 0.03 * a / 109.0)
    s.X[109:] = t([1.0, 0, 0, 0, 0, 0, 0])
    s.T[130] = 10 ** 7.55
    s.T[109] = 10 ** 9.5
    star.update_interior()
    star.hydrostatic_equilibrium(rtol=1e-10)
    E = float(star.gravitational_energy() + star.internal_energy())
    assert E < -3.75015e50                     # lower than the C++ Powell result
    # at fixed T the force balance F = 0 holds for the Helmholtz potential
    star.hydrostatic_equilibrium(rtol=1e-10, potential="helmholtz")
    F = star.f_vector()
    assert (F.abs() / (4 * math.pi * s.Rout ** 2 * s.P)).max() < 1e-9


def test_shell_view(co):
    star = Star(10, cst.M_Sun, 1e7, 1e8, co)
    star.shell[3].T = 2e8
    assert float(star.shell.T[3]) == 2e8
    assert float(star.shell[3].M) == pytest.approx(cst.M_Sun / 10)


def test_io_roundtrip(tmp_path, co):
    star = Star(20, cst.M_Sun, 1e7, 1e8, co)
    fn = str(tmp_path / "ic.dat")
    star.write_initial_condition(fn)
    M, R, V, T, X = read_initial_condition(fn)
    assert torch.allclose(R, star.shell.Rout, rtol=1e-5)
    with OutDynamics(star, str(tmp_path) + "/") as out:
        out.all_variables(0.0)
    assert os.path.getsize(tmp_path / "temperature.dat") > 0
    assert os.path.getsize(tmp_path / "energy.dat") > 0


# ---------------------------------------------------------------------------
# energy-conserving NSE and composition term (not in the C++ code)
# ---------------------------------------------------------------------------
def _binding(X):
    A = torch.as_tensor(cst.A_ISO)
    B = torch.as_tensor(cst.B_ISO)
    return cst.N_A * cst.keV2erg * (X * B / A).sum(-1)


def _hot_ash_star():
    star = Star(4, 0.05 * cst.M_Sun, 6e7, 6.5e9, [0, 0, 0, 0, 0, 1, 0])
    star.gravity = star.luminosity = star.art_viscosity = False
    s = star.shell
    s.T = t([6.5e9, 7.0e9, 6.0e9, 6.8e9])
    s.X = star.network.nuclear_statistical_equilibrium(t([6e7] * 4), t([6.0e9, 6.5e9, 6.0e9, 6.0e9]))
    star.update_interior()
    return star


def test_nse_energy_conserving():
    """T* conserves u - b at fixed density, and T* = T for matter already in
    NSE at T."""
    star = _hot_ash_star()
    s = star.shell
    Xs, Ts = star.nse_energy_conserving(s.Rho, s.T, s.X)
    e0 = star.eos.evaluate(s.Rho, s.T, s.X).u - _binding(s.X)
    e1 = star.eos.evaluate(s.Rho, Ts, Xs).u - _binding(Xs)
    assert ((e1 - e0) / e0.abs()).abs().max() < 1e-12
    assert float(Ts[2]) == pytest.approx(float(s.T[2]), rel=1e-12)
    assert (Xs - star.network.nuclear_statistical_equilibrium(s.Rho, Ts)).abs().max() < 1e-14


def test_nse_shells_skip_network_and_dt_limit():
    """With use_nse, shells with tau_NSE <= dt_hyd get X_NSE(T*), T = T*,
    Eps = 0, and no longer limit the time step."""
    star = _hot_ash_star()
    star.use_nse = True
    s = star.shell
    Xs, Ts = star.nse_energy_conserving(s.Rho, s.T, s.X)
    star._dt_nonse = 1e-3
    assert bool((star.network.nse_timescale(s.Rho, s.T) <= star._dt_nonse).all())
    star.nuclear_reactions(1e-6)
    assert torch.equal(star._in_nse, torch.ones(4, dtype=torch.bool))
    assert (s.T - Ts).abs().max() < 1e-6 * float(Ts.max())
    assert (s.X - Xs).abs().max() < 1e-12
    assert float(s.Eps.abs().max()) == 0.0
    star.single_step()
    tnse = float(star.network.nse_timescale(s.Rho, s.T).min())
    assert star.time_step(3) > 0.3 * tnse


def test_composition_energy_closes_burning_balance():
    """One helium-burning step at rest: the temperature equation must turn
    the released energy b(X1) - b(X0) into u(T1, X1) - u(T0, X0).  Without
    the composition term the ion-number change makes it miss by ~5%."""
    resid = {}
    for flag in (False, True):
        star = Star(4, 0.05 * cst.M_Sun, 1e7, 1.5e9, [1, 0, 0, 0, 0, 0, 0])
        star.gravity = star.luminosity = star.art_viscosity = False
        star.composition_energy = flag
        star.update_interior()
        s = star.shell
        u0, dt = s.u.clone(), 1e-9
        star.nuclear_reactions(dt)
        star.update_interior()
        star.thermal_conduction_equation()
        u1 = star.eos.evaluate(s.Rho, s.T + s.dTdt * dt, s.X).u
        resid[flag] = float(((u1 - u0) / (s.Eps * dt) - 1).abs().max())
    assert resid[False] > 1e-2
    assert resid[True] < 1e-5
