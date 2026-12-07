# Validation and verification

*Thesis §4.7 and the C++ `testbench.cpp`. Code: `tests/`.*

The code must reproduce a spherically symmetric star and the processes of a
supernova explosion. The tests of the thesis are reproduced by the pytest suite
(`python -m pytest tests`, about 40 s), together with comparisons against
numbers printed by the original C++ code for the same input files.

## Free-fall collapse

A homogeneous, pressureless sphere initially at rest has the analytic solution
([Colgate & White 1966](references.md#colgate1966))

$$
\begin{aligned}
\left(\frac{8\pi G\rho_0}{3}\right)^{1/2}(t - t_0) =\;&
\left(1 - \frac{R}{R_0}\right)^{1/2}\left(\frac{R}{R_0}\right)^{1/2}\\
&+ \arcsin\left(1 - \frac{R}{R_0}\right)^{1/2},
\end{aligned}
\tag{4.65}
$$

with $\rho_0$, $R_0$ the initial density and radius. With $N = 100$ shells,
`id_eos = 0` and no artificial viscosity, Elpycode follows the analytic solution
until the density has grown by eight orders of magnitude. Homogeneity is kept
throughout — a homologous collapse with $\rho \propto R^{-3}$.

![Free fall](figures/thesis/fig4_2.png)

*Thesis Fig. 4.2 for $\rho_0 = 10^7$ g cm⁻³ and $R_0 = 10^9$ cm: (a) outer
radius against the analytic solution; (b) density against time, up to
1.9 × 10⁻⁴ s before the free-fall time
$t_{\rm ff} = (3\pi/32G\rho_0)^{1/2} = 0.6643$ s; (c) density profiles at the
times of the thesis figure, whose edge follows $\rho = \rho_0(R_0/R)^3$
(notebook `examples/ch4_7_1_free_fall.ipynb`).*

`tests/test_star.py::test_free_fall_homologous_collapse` checks the time at
$R/R_0 = x$ against Eq. (4.65) to 10⁻⁷ and the homology of all shells to 10⁻¹⁰.

## Sod's shock problem

The spherical extension of the Sod shock tube ([Sod 1978](references.md#sod1978))
starts from two constant states at rest: $\rho = 10^7$ g cm⁻³ inside and
$\rho = 1.25\times10^6$ g cm⁻³ outside the interface, with the complete EoS.
There is no analytic solution; the aim is to keep the oscillations produced by
the discontinuity under control with the artificial viscosity. The test checks
that the interface moves out, a rarefaction enters the dense region and a shock
(with $q > 0$) runs into the light envelope (`test_sod_shock`).

![Sod shock](figures/thesis/fig4_3.png)

*Thesis Fig. 4.3: (a) density, (b) pressure and (c) velocity profiles with
1000 shells, one solar mass of C/O and an outer radius of 1.07 $R_\oplus$
(notebook `examples/ch4_7_2_sod_shock.ipynb`). The thesis caption gives
$t = 0.125$ and 0.25 s, but its curves match the times at which the C++
testbench saves the profiles, $t = 0.15$ and 0.30 s, which are used here: the
shock is at 0.44 and 0.53 $R_\oplus$ and the peak velocity is 3.6 and
3.9 × 10⁸ cm s⁻¹. The small spikes at the head of the rarefaction are also in
the thesis figure.*

## Explosive nuclear burning

In explosive burning, matter heated and compressed by a shock to $T_{\rm sh}$ and
$\rho_{\rm sh}$ then expands adiabatically as a radiation-dominated gas
([Fowler & Hoyle 1964](references.md#fowler1964)) on the free-fall timescale
$\tau_{\rm hyd} = (24\pi G\rho)^{-1/2}$:

$$
T(t) = T_{\rm sh}\exp(-t/3\tau_{\rm hyd}),\qquad
\rho(t) = \rho_{\rm sh}\exp(-t/\tau_{\rm hyd}).
\tag{4.66–4.67}
$$

![Helium burning](figures/thesis/fig4_4.png)

*Thesis Fig. 4.4: pure ⁴He, $T_{\rm sh} = 3\times10^9$ K,
$\rho_{\rm sh} = 10^8$ g cm⁻³. (a) Mass fractions; (b) energy generation rate.
Helium burns to the iron group ($X_{\rm Ni} = 0.99$ at 0.1 s); the burning is
exothermic.*

![Carbon-oxygen burning](figures/thesis/fig4_5.png)

*Thesis Fig. 4.5: ½ ¹²C + ½ ¹⁶O, $T_{\rm sh} = 3\times10^9$ K,
$\rho_{\rm sh} = 10^9$ g cm⁻³. Carbon burns away in ~10⁻⁴ s, leaving ¹⁶O,
²⁴Mg and the silicon group; no ⁵⁶Ni forms before the matter cools.*

![Silicon burning](figures/thesis/fig4_6.png)

*Thesis Fig. 4.6: pure ²⁸Si, $T_{\rm sh} = 5\times10^9$ K,
$\rho_{\rm sh} = 10^9$ g cm⁻³. Silicon burning is endothermic before
2.6 × 10⁻⁶ s (vertical line) and exothermic afterwards; 20% of the mass ends as
⁵⁶Ni.*

All three cases agree with [Timmes et al. (2000)](references.md#timmes2000b)
and with the thesis (notebook `examples/ch4_7_3_explosive_burning.ipynb`).
Panel (b) of each figure shows, as in the thesis, the energy generation rate
averaged over each output interval $\Delta t$,
$\langle\epsilon_{\rm nuc}\rangle_{\Delta t}$
(`NuclearNetwork.energy_generated_integrated`), with the instantaneous rate
from $dX/dt$ (`NuclearNetwork.energy_generated`) as a thin gray line; the two
coincide. The instantaneous rate has to be evaluated at the $(\rho, T)$ at
which the interval was burned: in silicon burning ²⁸Si and ⁵⁶Ni are in
quasi-equilibrium, and evaluating the composition at the slightly lower
temperature of the end of the interval overestimates the net rate by up to a
factor of 100.

`test_explosive_burning_matches_cpp` integrates the three cases on 300
log-spaced intervals and compares the final major mass fractions with the C++
`Odeint<StepperSie>` result to 5 × 10⁻⁴.

## Conservation of energy

Without reactions and luminosity, $E = K + \Omega + U$ is conserved
(Eq. 4.31). Evolving the 232-shell Case A model for 10 ms
(`test_adiabatic_energy_conservation`) keeps $|\Delta E|/|\Omega| < 10^{-7}$;
for the Sedov-like test, the energy gained equals the energy injected,
$\epsilon M t$, to 10⁻³ (`test_sedov_blast_energy_injection`).

## Microphysics and comparison with the C++ code

| test | reference | agreement |
|---|---|---|
| EoS $p, u, c_s, c_v, \partial u/\partial\rho$ at 6 points | C++ `EoS::Evaluate` | 10⁻⁹ |
| Maxwell relations, direct pairs EoS | exact identities | 10⁻⁸ |
| Fermi–Dirac integrals | Sommerfeld / non-degenerate limits | 10⁻⁷–10⁻¹⁰ |
| network RHS $dX/dt$ | C++ `Calculate_Derivatives` | 10⁻¹⁰ |
| network Jacobian | automatic differentiation | 10⁻¹² |
| NSE composition | C++ `NuclearStatisticalEquilibrium` | 10⁻⁹ |
| conductivity, 11 points in and out of the table | C++ `Evaluate_ThermalConductivity` | 10⁻⁶ |
| $\Omega$, $U$, $L$, ρ, p, κ of Case A | C++ `Star` | 10⁻¹⁰ |
| $\ddot R$, $\dot T$ of Case A | C++ `dRdotdt`, `ThermalConductionEquation` | 10⁻⁸ |
| one hydrodynamic step (id 1) | C++ `Time_Integration` | 10⁻¹¹ in R |
| first coupled step (id 3), hottest shell | converged solution | 10⁻⁴ |

The last row deserves a comment: for the first coupled step of Case A the
temperature of the burning shell converges to $4.766\times10^9$ K. The C++
code reaches this value only with `rtol ≤ 1e-6`; with its default `rtol = 1e-4`
it gives $4.25\times10^9$ K, whereas Elpycode is converged to 10⁻³ already at
`rtol = 1e-4`, thanks to the scaled absolute tolerances
([Integration](numerics/time-integration.md)).

The consistency of the tabulated EoS is shown in
[Appendix A](appendix-a-eos.md#thermodynamic-consistency).
