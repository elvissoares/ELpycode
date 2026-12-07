# Implementation notes

The Python package keeps the classes of the C++ code and their methods (also
under the C++ names, e.g. `Update_Interior`, `Gravitational_Energy`,
`Time_Integration`, `HydrostaticEquilibrium`). This page lists where each part
lives, what changed in the algorithms, and where the code differs from the
equations as printed in the thesis.

## From C++ to Python

| C++ | Python | notes |
|---|---|---|
| `cpp_constants_CGS.hpp` | `elpycode.constants` | same values |
| `stellar_structure_equations.hpp` | `elpycode.structure` | vectorized functions of ξ |
| `struct Shells` (array of structs) | `elpycode.star.Shells` (struct of arrays) | `star.shell[j].T` still works |
| `class Star` | `elpycode.star.Star` | |
| `eos.cpp`, `eos/fermions.cpp`, `eos/fermi.cpp` | `elpycode.eos`, `elpycode.eos.fermions`, `elpycode.eos.fermi` | |
| `thermonuclear.cpp` | `elpycode.thermonuclear.NuclearNetwork` | |
| `conductivity.cpp` | `elpycode.conductivity.ThermalConductivity` | |
| `user_IO.hpp` (`OutDynamics`) | `elpycode.io` | same file formats |
| `util/tridag.hpp` | `elpycode.utils.tridiagonal_solve` | cyclic reduction |
| `util/stepperfehlb.hpp`, `odeint.hpp` | torchdiffeq | `method="fehlberg2"` is RKF1(2) |
| `util/steppersie.hpp` | `NuclearNetwork.integrate` | batched Rosenbrock |
| `util/mins_ndim.hpp` (Powell) | `Star.hydrostatic_equilibrium` | Newton + exact Hessian |
| `delayed.cpp` | `scripts/delayed.py` | |
| `testbench.cpp` | `tests/` | pytest |

`accretion.cpp`, `caseA.cpp`, `caseB.cpp` and `initialcondition.cpp` are drivers
that can be written in a few lines with the Python API (see
[Getting started](getting-started.md#building-a-star)).

## Algorithmic changes

* **Vectorization.** Every quantity of `Shells` is a tensor; `update_interior`,
  the EoS, the opacities, the luminosity, the forces and the energies have no
  Python loop over shells.
* **Tridiagonal systems** by parallel cyclic reduction, $\lceil\log_2 N\rceil$
  vectorized sweeps.
* **Time integration** with torchdiffeq (default `dopri5`), restarted from the
  last accepted step, with absolute tolerances scaled per kind of variable. The
  RHS returns a large finite derivative for unphysical trial states (shell
  crossing), so the step is rejected and shrunk instead of aborting.
* **Burning**: batched 4th-order Rosenbrock integration with an independent step
  per shell, temperature-dependent rates evaluated once per call, batched LU
  factorizations, inactive shells dropped from the active set, and the step of
  each shell remembered between calls.
* **NSE**: vectorized bisection in $\log X_{\rm He}$, free of overflow at low
  temperature.
* **Fermi–Dirac integrals** with fixed quadratures, a vectorized Newton search
  for η, and autograd derivatives; the free-energy table can be regenerated with
  exact 3rd and 4th derivatives.
* **Conductivity**: neighbour indices of the bicubic stencil clamped at the
  borders; $e^xE_1(x)$ evaluated as one stable function.
* **Hydrostatic equilibrium** by Newton–Levenberg iterations with the exact
  tridiagonal Hessian of the energy (three Hessian-vector products).
* **Differentiability**: `EoS.evaluate`, the network RHS and
  `Star.equilibrium_energy` can be differentiated with respect to ρ, T, X or the
  radii.

## Corrections with respect to the C++ code

* Two entries of the iso7 Jacobian: $\partial\dot X_{\rm He}/\partial X_{\rm Ni}$
  used the enum value `rni2si` instead of `rate[rni2si]`, and
  $\partial\dot X_{\rm Ne}/\partial X_{\rm Mg}$ had the wrong sign. The Jacobian
  is now checked against automatic differentiation. (The Jacobian only affects
  the efficiency and stability of the stiff solver, not the solution.)
* The ion entropy uses the Sackur–Tetrode expression with the energy per ion;
  the C++ code used the specific energy, which shifted $s$ by a
  density-dependent constant (its derivatives were analytic and correct).
* `TimeStep` now takes the minimum of the acceleration and CFL limits over all
  shells (the C++ loop overwrote them with the last shell).
* `Read_InitialCondition` summed the masses with an off-by-one index.
* Table lookups of the conductivity no longer read outside the arrays near the
  borders.

## Differences between the thesis text and the code

* **Luminosity (4.37).** The thesis divides the outgoing temperature difference
  by $R_{i+1} - R_i$; the code (C++ and Python) uses the thickness of the shell
  itself, $R_i - R_{i-1}$, and evaluates $\kappa\rho$ in shell $i$. In the code
  `shell.L` is the net heat gained by the shell and enters the temperature
  equation with a plus sign, i.e. $\dot Q = -q\dot V + m\epsilon + L_i$.
* **Integrator (§4.6.1).** The thesis used RKF1(2); the default here is
  `dopri5`. RKF1(2) is available as `Star(method="fehlberg2")`.
* **Time-step factor (4.64).** β = 0.3 for `id_dynamics = 3`, 0.25 for the
  reduced systems, as in the C++ code.
* **EoS table (§4.3).** The text mentions bilinear interpolation; the code uses
  the biquintic Hermite interpolation of Appendix A.
* **Artificial viscosity (§4.2).** The code uses Eq. (4.32) with $q_0^2 = 1.2$
  and excludes the central shell; Eq. (4.33) is not implemented, so the
  free-fall test runs without viscosity.
* **Network (4.47–4.48).** See the note in
  [Thermonuclear reactions](physics/nuclear-reactions.md#the-iso7-network).
* **Hydrostatic equilibrium.** The initial models were built by minimizing
  $\Omega + U$ at fixed T (`potential="internal"`, the default). At fixed T the
  zero-force state of Eq. (4.20) is the minimum of $\Omega + \sum m_i f_i$ with
  $f = u - Ts$ (`potential="helmholtz"`); for the hot shells of Case B the two
  differ appreciably.

## Optional schemes not in the C++ code

Four options of `Star` change the physics or the numerical scheme with
respect to the C++ code:

| keyword | default | C++ / thesis | effect |
|---|---|---|---|
| `coulomb` | `True` | `False` | ion-ion Coulomb correction of the EoS ([Equation of state](physics/equation-of-state.md#ion-ion-coulomb-interactions)) |
| `screening` | `"thermo"` | `False` | plasma screening of the reaction rates ([Thermonuclear reactions](physics/nuclear-reactions.md#plasma-screening)) |
| `use_nse` | `False` | `False` | energy-conserving NSE in the hot ash (below) |
| `composition_energy` | `False` | `False` | composition term of the energy equation (below) |

`Star(..., coulomb=False, screening=False)` reproduces the C++ code; the
regression tests against the C++ values and the notebooks that reproduce the
figures of the thesis use these settings. The driver `scripts/delayed.py`
turns on the last two options with `--nse` and `--econs`.

### Coulomb correction and screening

Both use the free energy of the one-component plasma of Potekhin & Chabrier
(2000) (`elpycode/coulomb.py`). They were added to reproduce the accreting white
dwarf models of Nomoto (1982): without the Coulomb term the 1.40 M☉ models
are five times less dense at the centre than Nomoto's, and in Case A the
carbon detonation triggered by the helium detonation dies out at shell masses
of 0.001 M☉. With both terms the initial models agree with Nomoto's central
and helium-shell densities to ~0.1 dex, and the carbon detonation of Case A
forms and converges with resolution: after 0.06 s the front is at $M_r$ =
0.938 and 0.944 M☉ for shells of 0.002 and 0.001 M☉ (0.953 M☉ for
0.0005 M☉, computed with the linear screening factor of the C++ code). With
the Coulomb term alone the front is at 0.945 M☉ (0.001 M☉ shells): the
denser initial model is what the detonation needed.

The screening factors enter the stiff integration of the network; evaluating
them makes the burning step about three times slower.

### Energy-conserving NSE (`Star.use_nse`, `--nse`)

In the C++ code the network is always integrated, and the time step is
limited to $0.3\,\tau_{\rm NSE}$ of the hottest shell, with
$\tau_{\rm NSE} = \rho^{0.2}\exp(1.797\times10^{11}/T - 40.5)$ s. In the
double-detonation model of Chapter 6 (Case A, 116 shells, $\tau = 0$) the
ash behind the carbon detonation reaches $T \approx 6.5\times10^9$ K at
$\rho \approx 6\times10^7$ g cm⁻³. There the step falls to a few
$10^{-6}$ s, and the explicit coupling between the network and the
temperature becomes unstable: within each step the composition relaxes to the
equilibrium of the frozen $T$, the released or absorbed heat pushes $T$ the
other way, and $\epsilon$ alternates between $\pm 4\times10^{22}$ erg g⁻¹ s⁻¹
from one shell to the next. $T$ climbs to $7\times10^9$ K and the hydro
integrator fails (step underflow) at $t \approx 0.21$ s.

With `use_nse = True`, `Star.nuclear_reactions` treats as NSE the shells that
equilibrate within a hydrodynamic step, $\tau_{\rm NSE} \le 0.3\min(\Delta
t_R, \Delta t_{\rm acc}, \Delta t_{\rm dyn}, \Delta t_{\rm cv})$ (the limits
of §4.6.2 that do not depend on the burning; using $\Delta t_T$ or the step
itself would be circular, since the oscillation shrinks them). For these
shells `Star.nse_energy_conserving` finds the temperature $T^*$ at which the
NSE composition conserves the specific thermal plus nuclear energy at fixed
density,

$$
u\big(\rho, T^*, X_{\rm NSE}(\rho, T^*)\big) - b\big(X_{\rm NSE}(\rho, T^*)\big)
= u(\rho, T, X) - b(X), \qquad b = N_A\sum_i \frac{B_i X_i}{A_i},
$$

by bisection (the left side grows with $T^*$). The shell gets $X = X_{\rm
NSE}(T^*)$ and $T = T^*$, its $\epsilon$ is set to zero for the hydro step,
and it is left out of the $\tau_{\rm NSE}$ limit. This implicit coupling is
stable. The $\tau = 0$ model now runs to $t = 1$ s in about 8 minutes on two
CPU threads.

### Composition term of the energy equation (`Star.composition_energy`, `--econs`)

The temperature equation (4.27)–(4.28) has no term for the change of the
internal energy with composition. With operator splitting, the burning step
changes $X$ at fixed $T$, and $u(\rho, T, X)$ changes with the number of ions
(and, in general, with $Y_e$), which $\epsilon M$ alone does not supply.
Burning C/O to ⁵⁶Ni lowers the number of ions by a factor of 4, and in the
$\tau = 0$ model the total energy then falls short of $E_0 + E_{\rm nuc}$ by
4.4% of $E_{\rm nuc}$ ($7\times10^{49}$ erg). With
`composition_energy = True` the temperature equation also gets

$$
\dot U_X = -\,M\,\frac{u(\rho, T, X_{\rm new}) - u(\rho, T, X_{\rm old})}{\Delta t}
$$

for the shells burned by the network (NSE shells need no such term). The
energy deficit drops to 0.24% of $E_{\rm nuc}$. When $\tau > 0$ the term is
added directly, without delay, since it is part of the internal energy and
not of the heat being thermalized.

### Effect on the $\tau = 0$ model

Final yields at $t = 1$ s (M☉) compared with Table 6.1 of the thesis:

| | ⁴He | ¹²C | ¹⁶O | ²⁰Ne | ²⁴Mg | [²⁸Si] | [⁵⁶Ni] | $E_{\rm nuc}$ (erg) | $\Delta E/E_{\rm nuc}$ |
|---|---|---|---|---|---|---|---|---|---|
| thesis | 0.030 | 0.006 | 0.029 | 5.6(−6) | 0.011 | 0.206 | 0.886 | 1.8(51) | |
| `--nse` | 0.027 | 0.0066 | 0.028 | 5.9(−6) | 0.011 | 0.211 | 0.877 | 1.70(51) | −4.4% |
| `--nse --econs` | 0.029 | 0.0065 | 0.025 | 5.2(−6) | 0.0086 | 0.206 | 0.885 | 1.70(51) | −0.24% |

$\Delta E = (K + \Omega + U) - (K + \Omega + U)_0 - E_{\rm nuc}$. The tests
`test_nse_energy_conserving`, `test_nse_shells_skip_network_and_dt_limit`
and `test_composition_energy_closes_burning_balance` cover both schemes.

## Performance

On two CPU threads the coupled dynamics of the 232-shell Case A model runs
about 2.5 times faster than the C++ build with OpenMP, and the integration is
converged at looser tolerances. One right-hand-side evaluation (EoS,
opacities, luminosity, forces and the tridiagonal solve for 232 shells) takes
about 6 ms on CPU.
