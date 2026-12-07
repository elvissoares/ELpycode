"""Nuclear network tests (C++ testbench test3) and regression against C++."""
import pytest
import torch

from elpycode.thermonuclear import NuclearNetwork
from conftest import t


@pytest.fixture(scope="module")
def net():
    """Network of the C++ code (no screening), for the regression tests."""
    return NuclearNetwork(screening=False)


def test_derivatives_match_cpp(net):
    X = t([0.1, 0.2, 0.3, 0.1, 0.1, 0.1, 0.1]).expand(3, 7)
    rho = t([1e7, 1e9, 2e9])
    T = t([5e8, 3e9, 6e9])
    ref = t([[-0.109955396876424, 0.104404712895825, -0.0175223367835029, 0.0176579321794395,
              0.00538047729335976, 3.46112913020402e-05, 0],
             [-36151300.5501721, -3300487.71559267, -16627748.199192, -114298152.830779,
              138431762.989053, 31945926.3066826, 0],
             [18498548691.1553, -118170057543.146, -3423125392.62373, 91966310418.1135,
              6795909217.559, 4332414608.9417, 0]])
    d = net.calculate_derivatives(rho, T, X)
    assert torch.allclose(d, ref, rtol=1e-10, atol=1e-30)


def test_jacobian_matches_autograd(net):
    g = torch.Generator().manual_seed(1)
    X = torch.rand(6, 7, generator=g)
    X = X / X.sum(-1, keepdim=True)
    X[3] = t([0.3, 0.001, 0.001, 0.0, 0.01, 0.5, 0.188])   # 28Si <-> 56Ni active
    rho = t([1e7, 1e8, 1e9, 2e9, 5e8, 1e9])
    T = t([5e8, 1e9, 3e9, 5e9, 8e9, 1.2e10])
    J = net.calculate_jacobian(rho, T, X)
    Ja = torch.func.vmap(torch.func.jacrev(lambda x, r, tt: net.calculate_derivatives(r, tt, x)))(X, rho, T)
    scale = Ja.abs().amax((-1, -2), keepdim=True)
    assert ((J - Ja).abs() / scale).max() < 1e-12


def test_derivatives_conserve_mass(net):
    g = torch.Generator().manual_seed(2)
    X = torch.rand(5, 7, generator=g)
    X = X / X.sum(-1, keepdim=True)
    d = net.calculate_derivatives(t([1e7, 1e8, 1e9, 3e9, 1e9]), t([5e8, 2e9, 3e9, 5e9, 7e9]), X)
    assert d.sum(-1).abs().max() < 1e-12 * d.abs().max()


def _explosive(net, X, rho0, T0, N=150, t0=1e-6, tf=0.1):
    """Adiabatic-expansion burning of testbench test3 (rho ~ exp(-t/t_hd),
    T ~ exp(-t/3t_hd)), with rho and T frozen on log-spaced intervals."""
    thd = 446.0 / torch.sqrt(rho0)
    tprev, h = 0.0, torch.full(rho0.shape, 1e-9)
    for k in range(N + 1):
        tk = t0 * (tf / t0) ** (k / N)
        X, h = net.integrate(X, rho0 * torch.exp(-tprev / thd), T0 * torch.exp(-tprev / (3 * thd)), tk - tprev, h0=h)
        tprev = tk
    return X


def test_explosive_burning_matches_cpp(net):
    X = torch.zeros(3, 7)
    X[0, 1] = X[0, 2] = 0.5       # carbon-oxygen, rho=1e9, T=3e9
    X[1, 0] = 1.0                 # helium, rho=1e8, T=3e9
    X[2, 5] = 1.0                 # silicon, rho=1e9, T=5e9
    Xf = _explosive(net, X, t([1e9, 1e8, 1e9]), t([3e9, 3e9, 5e9]), N=300)
    # C++ Odeint<StepperSie> on the same intervals
    ref = t([[1.46132349e-24, 4.909316448e-09, 0.4937454848, 0.0007225879195, 0.2854361256, 0.2200957968, 0],
             [0.008106519935, 9.750871081e-05, 1.198894711e-07, 8.219612688e-08, 3.162746923e-07,
              0.0009949238567, 0.9908005308],
             [1.798036118e-12, 5.952061591e-07, 6.161194212e-05, 4.888997139e-09, 4.929369995e-05,
              0.7970704622, 0.2027622432]])
    assert torch.allclose(Xf.sum(-1), torch.ones(3), atol=1e-10)
    major = ref > 1e-3
    assert torch.allclose(Xf[major], ref[major], rtol=5e-4)


def test_batched_integration_equals_individual(net):
    X = torch.zeros(4, 7)
    X[:, 1] = X[:, 2] = 0.5
    rho = t([1e9, 1e9, 5e8, 2e9])
    T = t([1e8, 2e9, 3e9, 4e9])     # first shell is inert
    Xb, _ = net.integrate(X, rho, T, 1e-3)
    for k in range(4):
        Xk, _ = net.integrate(X[k:k + 1], rho[k:k + 1], T[k:k + 1], 1e-3)
        assert torch.allclose(Xb[k], Xk[0], rtol=1e-12, atol=1e-18)


def test_energy_generation_consistency(net):
    X = t([0.0, 0.5, 0.5, 0, 0, 0, 0]).expand(1, 7)
    rho, T = t([1e9]), t([2.5e9])
    dt = 1e-13
    Xf, _ = net.integrate(X, rho, T, dt, h0=dt / 10)
    eps_int = net.energy_generated_integrated(Xf, X, dt)
    eps = net.energy_generated(net.calculate_derivatives(rho, T, X))
    assert float(eps_int) == pytest.approx(float(eps), rel=1e-3)


def test_nse(net):
    rho = 10 ** torch.linspace(6, 10, 41)
    X = net.nuclear_statistical_equilibrium(rho, t(6e9))
    assert torch.allclose(X.sum(-1), torch.ones(41), atol=1e-12)
    assert (X >= 0).all()
    assert (X[1:, 0] < X[:-1, 0]).all()          # less helium at higher density
    # C++ NuclearStatisticalEquilibrium (zbrent) at rho = 1e7, 1e8, 1e9
    ref = t([[0.570587298076, 0.0522394497015, 0.377173252222],
             [0.071585922214, 0.0255586120452, 0.902855465741],
             [0.00848978794159, 0.00843377080327, 0.983076441255]])
    Xr = net.nuclear_statistical_equilibrium(t([1e7, 1e8, 1e9]), t(6e9))
    assert torch.allclose(Xr[:, [0, 5, 6]], ref, rtol=1e-9)
