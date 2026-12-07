# Delayed thermalization in thermonuclear supernovae

*Thesis Chapter 6. Code: `Star.tau`, `Star.dQddt`, `Star.thermal_conduction_equation`,
`scripts/delayed.py`.*

The outburst of a Type Ia supernova is caused by nuclear burning in
microscopically thin layers, propagating either conductively as a subsonic
deflagration or by shock compression as a supersonic detonation
([Landau & Lifshitz 1987](references.md#landau1987)). These fronts are
hydrodynamically unstable; they can be stabilized by a nonlinear cellular
structure or become fully turbulent, increasing the flame surface and the total
burning rate ([Zeldovich et al. 1985](references.md#zeldovich1985)). Neither
flames nor detonations can be resolved on stellar scales, so they are
represented by numerical models ([Hillebrandt & Niemeyer 2000](references.md#hillebrandt2000)).

Phenomenological models based on these modes of propagation fit most of the
observations remarkably well, but they assume spherical symmetry on all scales
and include intrinsically non-spherical effects, such as convective mixing, only
in parametrized form. The laminar deflagration speed in the dense interior is by
far too small to unbind the star and produce the ≳ 0.5 $M_\odot$ of ⁵⁶Ni
needed to power the light curve ([Timmes & Woosley 1992](references.md#timmes1992)),
so an acceleration of the front by some unknown mechanism had to be assumed
([Hillebrandt & Niemeyer 1997](references.md#hillebrandt1997)). Matter behind
the deflagration front also suffers Rayleigh–Taylor and other instabilities,
which [Woosley (1990)](references.md#woosley1990) represented by a fractal flame
surface; still, the models did not resolve all relevant length scales.

## Retardation effects in hydrodynamic calculations

Even state-of-the-art 3D simulations cannot reconstruct the microscopic fluid
motion. Fluid elements of order 1 km³ are assumed to be in thermodynamic
equilibrium — homogeneous, without gradients. In a highly unstable regime,
however, the motion on scales smaller than the fluid element can be very
complex, and it thermalizes only on finite timescales. Equilibrium inside the
element is a good approximation only if the thermalization time is negligible
compared with the hydrodynamic time.

In one-dimensional models many degrees of freedom are hidden inside each shell.
Transient processes — convective mixing, vortices, collective motion and other
instabilities on ever smaller scales — must delay the thermalization of the
burning matter, and this retardation affects the propagation of the flame or
detonation. The heat produced by these microscopically irreversible processes
takes some time to be equilibrated as heat in the matter. The entropy balance is
therefore modified to

$$
T\frac{dS}{dt} = [\dot Q] - L ,
\tag{6.1}
$$

where the original heat source — dissipative work plus nuclear energy
generation,

$$
\dot Q = -q\frac{dV}{dt} + \epsilon M ,
\tag{6.2}
$$

is replaced by the delayed source

$$
[\dot Q](t) = \int_{-\infty}^t G(t, t')\,\dot Q(t')\,dt' ,
\tag{6.3}
$$

$G(t, t')$ being the probability that heat dissipated by turbulence or generated
by reactions at time $t'$ appears as heat at time $t$. The effect is larger the
more macroscopic the hydrodynamic cell, as in present supernova calculations.

The form of $G$ depends on how the microscopic motion turns into heat, which is
not known. It should, however,

1. be normalized, $\int_{-\infty}^\infty G(t, t')\,dt' = 1$;
2. depend only on $t - t'$ (a Markovian retardation process);
3. vanish for large $t - t'$;
4. be characterized, to leading order, by a single relaxation time τ.

The two simplest kernels satisfying these conditions are
$G = \delta(t - t' - \tau)$ (6.4) and

$$
G(t, t') = \frac1\tau\,e^{-(t - t')/\tau}.
\tag{6.5}
$$

The exponential kernel turns the integral (6.3) into a differential equation,

$$
\frac{d[\dot Q]}{dt} = \frac1\tau\left(\dot Q - [\dot Q]\right),
\tag{6.6}
$$

similar to the Maxwell–Cattaneo equation for dissipative currents (thesis
Eq. 2.50).

![Delayed heat](figures/delayed_kernel.png)

*A Gaussian heat source centred at 0.4 s with width 0.03 s and its delayed
versions for τ = 100 and 200 ms (thesis Fig. 6.1). The longer the delay, the
lower and broader the distribution; all deposit the same total energy.*

### Implementation

For `star.tau > 0` the state vector of the integration includes
$[\dot Q]_i$ for every shell (`shell.Qd`), evolved by

$$
\frac{d[\dot Q]_i}{dt} = \frac{-q_i\,\dot V_i + \epsilon_iM_i - [\dot Q]_i}{\tau}
\qquad(\texttt{Star.dQddt}),
$$

and the temperature equation (4.27) uses $[\dot Q]_i$ in place of
$-q\dot V + \epsilon M$:

$$
C_{v,i}\frac{dT_i}{dt} = -\left(\frac{\partial U}{\partial\rho}\right)_{T,i}\dot\rho_i - p_i\dot V_i + [\dot Q]_i + L_i .
$$

With `star.tau = 0` the instantaneous source is used. `star.tau` is in
seconds; the driver `scripts/delayed.py` takes it in milliseconds.

```python
star = Star(initial_condition="input/CaseA-N116-onepeak.dat",
            tau=3.0e-3,               # 3 ms
            use_nse=True, composition_energy=True)
t, dt = 0.0, 1e-4
while t < 1.2:
    t, dt = star.time_integration(t, dt, 1e-4, 1e-6, id_dynamics=3)
```

!!! note "Running the models"
    With the default settings (the C++ scheme) the $\tau = 0$ model fails at
    $t \approx 0.21$ s: the explicit coupling of the network and the
    temperature becomes unstable in the hot NSE ash behind the carbon
    detonation. Run it with `python scripts/delayed.py 0 --nse --econs`, which
    turns on the energy-conserving NSE and the composition term of the energy
    equation described in
    [Implementation notes](implementation-notes.md#optional-schemes-not-in-the-c-code).

## Sub-Chandrasekhar supernovae

The thesis computes several models differing only in τ. The progenitor is a
sub-Chandrasekhar white dwarf of 1.08 $M_\odot$ with equal mass fractions of ¹²C
and ¹⁶O, plus 0.08 $M_\odot$ of accreted helium, 1.16 $M_\odot$ in total,
described by $N = 116$ shells of 0.01 $M_\odot$ (`input/CaseA-N116-onepeak.dat`).
It follows the Case A model of [Nomoto (1982)](references.md#nomoto1982), with
helium accreted at $\dot M = 3\times10^{-8}\,M_\odot\,{\rm yr}^{-1}$ and ignited
near the surface, at $M_r = 1.13\,M_\odot$. The initial model is in hydrostatic
equilibrium, and the helium burning produces a large overpressure and a
temperature peak of $3\times10^9$ K in that shell.

![Initial model](figures/initial_model.png)

*Initial temperature, pressure and composition of the 116-shell Case A model
read by Elpycode (thesis Fig. 6.4, curve 1).*

### Shock propagation

Nuclear burning raises the temperature and, because of the strong electron
degeneracy, the energy generation rate. Heat transport is negligible compared
with $\epsilon$, so the heat stays in the burning region and the temperature
grows on the timescale $\tau_{\rm nuc} = c_pT/\epsilon$. When $\tau_{\rm nuc}$
becomes shorter than the dynamical time $\tau_{\rm dyn} = (24\pi G\rho)^{-1/2}$,
the runaway becomes a deflagration (the temperature at
$\tau_{\rm nuc} = \tau_{\rm dyn}$ is the deflagration temperature), releasing the
nuclear energy rapidly and forming a shock.

The off-centre ignition creates an overpressure that launches two shocks, one
inward and one outward, initially with $P_{\rm sh}/P_0 \sim 800$ inward and
$\sim 40$ outward. They ignite the fuel by compressional heating, forming
self-sustained combustion fronts — detonations — that move supersonically and
burn the medium before it can expand. Their speed depends mainly on the ratio of
the energy released per unit mass to the internal energy, $\epsilon/u_0$, and
the delayed thermalization can change this ratio, damping the shock.

For τ = 0 the outgoing shock reaches $T_{\rm sh} \approx 2\times10^9$ K, far
above the deflagration temperature of helium, so helium burns to NSE and a
helium detonation (He-DW) propagates outward. The inward shock first crosses the
0.05 $M_\odot$ of helium below the ignited shell as a helium detonation; on
reaching the CO core it is still strong enough to deflagrate carbon
($T_{\rm sh} > T_{\rm def}({\rm C})$), and a carbon detonation (C-DW)
propagates inward, incinerating the core to NSE composition. The double
detonation is self-consistent: both precursor shocks keep $T_{\rm sh}$ above
$T_{\rm def}({\rm He})$ and $T_{\rm def}({\rm C})$.

With a delay the evolution changes gradually. For τ = 2 ms both the inward
detonation and the outgoing shock are slower than for τ = 0, but the carbon
detonation still incinerates the whole star. The double detonation does not
always form: for τ = 4 ms the helium flash is still explosive
($P_{\rm sh}/P_0 \sim 600$, $T_{\rm sh} \sim 4\times10^9$ K, above
$T_{\rm def}({\rm He}) = 1.3\times10^8$ K) and a helium detonation propagates
outward, but the inward shock is damped by the delayed thermalization:
$T_{\rm sh}$ falls below $T_{\rm def}({\rm C}) = 1.3\times10^9$ K and the
detonation ceases. The shock entering the CO core becomes too weak at
$M_r = 1.0\,M_\odot$ to ignite carbon. For τ > 4 ms the combustion is
restricted to the helium layers, the total energy of the CO core remains
negative, and there is no supernova.

### Energetics and nucleosynthesis

The double-detonation nucleosynthesis is simple. The inward carbon detonation
incinerates the CO core to NSE composition (⁴He, ²⁸Si and ⁵⁶Ni in iso7);
electron captures are too slow to neutronize it, so the NSE composition becomes
⁵⁶Ni as the matter expands and cools. The outward helium detonation also turns
most of the helium zone into ⁵⁶Ni, and the He–CO transition layer, where
α-captures proceed only partially at low density, produces the intermediate-mass
elements such as ²⁸Si. This pattern holds up to τ = 3 ms; for larger τ the ⁵⁶Ni
production collapses because the carbon detonation fails.

Results of the thesis (C++ ELcode, 116 shells):

| τ (ms) | M[⁴He] | M[¹²C] | M[¹⁶O] | M[²⁰Ne] | M[²⁴Mg] | M[²⁸Si] | M[⁵⁶Ni] | v(⁵⁶Ni) (km/s) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.030 | 0.006 | 0.029 | 5.62(−6) | 0.011 | 0.206 | 0.886 | 1.7(4) |
| 1.0 | 0.025 | 0.006 | 0.015 | 6.87(−6) | 2.36(−4) | 0.226 | 0.896 | 1.7(4) |
| 2.0 | 0.020 | 0.006 | 0.032 | 4.63(−6) | 0.010 | 0.220 | 0.878 | 1.6(4) |
| 3.0 | 0.021 | 0.006 | 0.059 | 6.11(−6) | 0.029 | 0.216 | 0.835 | 1.6(4) |
| 3.5 | 0.015 | 0.461 | 0.535 | 4.93(−4) | 0.044 | 0.049 | 0.056 | 1.5(4) |
| 4.0 | 0.015 | 0.480 | 0.536 | 0.001 | 0.034 | 0.040 | 0.054 | 1.5(4) |
| 4.5 | 0.015 | 0.495 | 0.542 | 0.001 | 0.028 | 0.037 | 0.042 | 1.5(4) |
| 5.0 | 0.015 | 0.506 | 0.541 | 0.001 | 0.022 | 0.036 | 0.039 | 1.5(4) |

*Thesis Table 6.1. Masses in $M_\odot$; numbers in parentheses are powers of
ten; $v(^{56}{\rm Ni})$ is the velocity of the ejecta shell that bounds 99 % of
the ⁵⁶Ni mass.*

The main observable affected by the ⁵⁶Ni mass is the peak luminosity, which
correlates with the explosion energy — the nuclear energy released minus the
initial binding energy:

| τ (ms) | $E_{\rm bin}$ (erg) | $E_{\rm nuc}$ (erg) | $E_{\rm exp}$ (erg) |
|---|---|---|---|
| 0 | 2.4 × 10⁵⁰ | 1.8 × 10⁵¹ | 1.6 × 10⁵¹ |
| 1.0 | 2.4 × 10⁵⁰ | 1.9 × 10⁵¹ | 1.7 × 10⁵¹ |
| 2.0 | 2.4 × 10⁵⁰ | 1.8 × 10⁵¹ | 1.6 × 10⁵¹ |
| 3.0 | 2.4 × 10⁵⁰ | 1.7 × 10⁵¹ | 1.5 × 10⁵¹ |
| 3.5 | 2.4 × 10⁵⁰ | 2.9 × 10⁵⁰ | 5.2 × 10⁴⁹ |
| 4.0 | 2.4 × 10⁵⁰ | 2.6 × 10⁵⁰ | 1.6 × 10⁴⁹ |
| 4.5 | 2.4 × 10⁵⁰ | 2.3 × 10⁵⁰ | — |
| 5.0 | 2.4 × 10⁵⁰ | 2.2 × 10⁵⁰ | — |
| 10.0 | 2.4 × 10⁵⁰ | 1.8 × 10⁵⁰ | — |

*Thesis Table 6.2.*

In the output of Elpycode these quantities are in `nickel.dat`, `silicon.dat`
(mass fractions of every shell), `mass.dat` and `energy.dat` (kinetic,
gravitational, internal and nuclear energies).

## Discussion

The delay assumes that the conversion of microscopic kinetic and nuclear energy
into heat is not instantaneous on the timescales of the explosion: irreversible
entropy is transferred gradually to collective degrees of freedom acting on
smaller scales. Since hydrodynamic calculations divide the system into
macroscopic fluid elements, these retardation effects should be present however
small the elements are, because at some stage of the thermalization they are
larger than some of the collective modes. The size of the effect in realistic
systems was not addressed, but the schematic calculation shows that it can
strongly influence the hydrodynamic evolution and the observables.

The signature of the retardation is the variation of the ⁵⁶Ni mass produced by
the detonation of the CO material, with consequences for the ejecta velocity,
kinetic and explosion energies. From τ = 0 to 3 ms the velocity of the shell
bounding 99 % of the ⁵⁶Ni is almost the same, ~17 000 km s⁻¹, and about
0.88 $M_\odot$ of ⁵⁶Ni is synthesized — enough to power the light curve of a
SN I. For τ > 3 ms less than ~0.06 $M_\odot$ of ⁵⁶Ni is produced, below the
~0.2 $M_\odot$ required ([Wheeler & Harkness 1990](references.md#wheeler1990)).

The sharp transition is associated with the sound-crossing (Courant–Friedrichs)
time of a shell, $\tau_{\rm CFL} = \delta R/c_s \approx 4$ ms, which correlates
with the transition from a double detonation of the sub-Chandrasekhar white
dwarf to a single outward helium detonation. This coupling of timescales
deserves a more careful study.

!!! warning "Resolution"
    With only $N = 116$ shells the artificial viscosity may be overestimated and
    damp the shocks. A run with $N = 1160$ shells without delay showed important
    differences in the outermost shells, which become unbound earlier: 116
    shells are not enough to describe the external layers in detail. The model is
    intended to be schematic.

The retardation effects are not proposed as a solution of the
deflagration-to-detonation transition problem in one-dimensional models;
realistic models need many more shells and ingredients, such as the interaction
of shocks with turbulence, and multidimensional calculations may behave quite
differently. The point is that the relative importance of the retardation
effects should persist in multidimensional calculations. The results refer to a
single initial condition; other progenitors, and radiative-transfer models of
light curves and spectra, are needed to discriminate between scenarios
([Soares, Kodama & de Mello Neto 2017](references.md#soares2017b)).
