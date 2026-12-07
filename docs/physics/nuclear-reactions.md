# Thermonuclear reactions

*Thesis §3.3 and §4.5. Code: [`elpycode.thermonuclear`](../api.md#nuclear-network).*

Nuclear reactions determine the nucleosynthesis of stellar explosions and the
ignition and burning of accreting stars ([José & Iliadis 2011](../references.md#jose2011);
[Arnett 1996](../references.md#arnett1996)). The ignition conditions are
sensitive to the ¹²C and ¹⁶O abundances and to the reaction rates
([Niemeyer & Woosley 1997](../references.md#niemeyer1997)). In the dense cores
of white dwarfs the rates are also affected by plasma screening
([Salpeter & van Horn 1969](../references.md#salpeter1969)); Elpycode
concentrates on the reaction network itself, and a weak-screening factor is
available as an option (`NuclearNetwork(screening=True)`). The presentation
follows [Iliadis (2007)](../references.md#iliadis2007) and
[Clayton (1983)](../references.md#clayton1983).

## Reaction rates

For a reaction $a(b,c)d$ between particles with rest mass, the rate per unit
volume is

$$
r_{ab} = (1 + \delta_{ab})^{-1}\, n_a n_b \langle\sigma v\rangle_{ab},
\tag{3.37}
$$

where the Kronecker delta avoids counting pairs of identical particles twice.
Stellar nuclei (except in neutron stars) are non-degenerate and
non-relativistic, with a Maxwell–Boltzmann distribution of relative velocities,
so

$$
\lambda_{ab} \equiv \langle\sigma v\rangle_{ab} = \left(\frac{8}{\pi m_{ab}}\right)^{1/2}
\frac{1}{(k_BT)^{3/2}}\int_0^\infty E\,\sigma(E)\,e^{-E/k_BT}\,dE ,
\tag{3.38}
$$

with $E$ the centre-of-mass energy and $m_{ab}$ the reduced mass. For a
photodisintegration $a(\gamma,c)d$ the photon number follows the Planck law and
the decay constant,

$$
\lambda_{a\gamma} = \frac{8\pi}{h^3c^2}\int_{E_t}^\infty \frac{E^2}{e^{E/k_BT} - 1}\,\sigma(E)\,dE ,
\tag{3.40}
$$

does not depend on density ($E_t = -Q$ is the threshold energy).

At low energies the cross section is factored as

$$
\sigma(E) = \frac{e^{-bE^{-1/2}}}{E}\,S(E), \qquad b = \sqrt{2m_{ab}}\,\pi Z_aZ_b e^2/\hbar ,
\tag{3.46}
$$

which removes the Coulomb-barrier (Gamow) factor and the geometrical factor
$1/E$, leaving the slowly varying astrophysical $S$-factor.

![Rate integrands](../figures/thesis/fig3_5.png)

*Thesis Fig. 3.5: (a) the Maxwell–Boltzmann factor $(k_BT)^{-3/2}Ee^{-E/k_BT}$
of the fusion rate (3.38) in the Sun's core, a nova and a supernova, with maxima
at $E = k_BT$ = 1.3, 26 and 86 keV; (b) the Planck factor
$E^2/(e^{E/k_BT} - 1)$ of the photodisintegration rate (3.40).* The product of the
Maxwell–Boltzmann factor and the Gamow factor is peaked at

$$
E_0 = \left(\frac{b}{2}\right)^{2/3}(k_BT)^{2/3},
\qquad \Delta = \frac{4}{\sqrt3}\sqrt{E_0 k_BT},
\tag{3.49–3.50}
$$

the most effective energy for non-resonant reactions and the width of the
Gamow window.

![Gamow peak](../figures/thesis/fig3_6.png)

*Thesis Fig. 3.6 for ¹²C(α,γ)¹⁶O at $T = 2\times10^8$ K: (a) the
Maxwell–Boltzmann factor, the Gamow factor and their product; (b) the Gamow
peak and its Gaussian approximation, $E_0 = 0.32$ MeV and $\Delta = 0.17$ MeV.* Correcting for the asymmetry of the peak and the energy
dependence of $S$ ([Fowler, Caughlan & Zimmerman 1967](../references.md#fowler1967)),
the non-resonant rates take the analytic form

$$
N_A\langle\sigma v\rangle = \frac{C_1}{T_9^{2/3}}\,e^{-C_2/T_9^{1/3}}
\left(1 + C_3T_9^{1/3} + C_4T_9^{2/3} + C_5T_9 + C_6T_9^{4/3} + C_7T_9^{5/3}\right),
\tag{3.56}
$$

to which narrow resonances (Breit–Wigner, Eq. 3.54) are added incoherently.
Elpycode uses the total rates tabulated by
[Caughlan & Fowler (1988)](../references.md#caughlan1988), with $T_9$ limited to
10 in the forward rates, and ⁴⁰Ca(α,γ)⁴⁴Ti and its inverse from Woosley et al.
(1978), as in the iso7 network of [Timmes et al. (2000)](../references.md#timmes2000b).

### Plasma screening

*Not used in the thesis (it was disabled in the C++ code); on by default in the
Python version (`NuclearNetwork(screening="thermo")`, `Star(screening="thermo")`).*

The surrounding charges lower the Coulomb barrier and enhance the rate of a
reaction between charges $Z_1$ and $Z_2$ by a factor $e^{H_{12}}$. Elpycode uses
the thermodynamic expression of [Salpeter (1954)](../references.md#salpeter1954)
and [DeWitt, Graboske & Cooper (1973)](../references.md#dewitt1973), in which
$H_{12}$ is the change of the Coulomb free energy when the two nuclei merge
into one of charge $Z_1 + Z_2$,

$$
H_{12} = f(\Gamma_1) + f(\Gamma_2) - f(\Gamma_{12}), \qquad
\Gamma_{12} = (Z_1+Z_2)^{5/3}\,\Gamma_e,
$$

with the same OCP free energy $f$ as the Coulomb correction of the
[equation of state](equation-of-state.md#ion-ion-coulomb-interactions). The
expression covers weak ($H \propto \Gamma^{3/2}$), intermediate and strong
screening. For ¹²C + ¹²C the enhancement is 1.19, 1.26 and 1.37 at
$T = 3\times10^9$ K and $\rho = 7\times10^6$, $1.5\times10^7$ and
$3\times10^7$ g cm⁻³. The triple-α rate gets the factors of ⁴He + ⁴He and
⁴He + ⁸Be; only the forward (fusion and capture) rates are screened, as in
the C++ code. `screening=True` selects the linear factor $1 + H$ of the C++
code, `screening=False` no screening.

## Abundance evolution and energy generation

For several simultaneous processes (fusion, β-decays, photodisintegrations) the
abundance of nucleus $a$ evolves as

$$
\begin{aligned}
\frac{dn_a}{dt} =\;& \Big[\sum_{c,d} n_cn_d\langle\sigma v\rangle_{c(d,b)a} + \sum_f\lambda_{f(\beta)a}n_f + \sum_g\lambda_{g(\gamma)a}n_g\Big]\\
&- \Big[\sum_b n_bn_a\langle\sigma v\rangle_{a(b,x)y} + \sum_h\lambda_{a(\beta)h}n_a + \sum_k\lambda_{a(\gamma)k}n_a\Big].
\end{aligned}
\tag{3.45}
$$

Because the density changes during explosive nucleosynthesis, the network is
written for the mass fractions $X_a$ (Elpycode integrates the molar abundances
$Y_a = X_a/A_a$). Energy carried by electrons, positrons and γ-rays stays in the
plasma, while neutrinos escape and their energy must be subtracted from the
$Q$-value.

### The iso7 network

Networks with hundreds of isotopes are too expensive for hydrodynamics, so
Elpycode uses the iso7 network of [Timmes, Hoffman & Woosley (2000)](../references.md#timmes2000b),
with seven nuclei

$$
\mathbf X^T = \left({}^4{\rm He}, {}^{12}{\rm C}, {}^{16}{\rm O}, {}^{20}{\rm Ne}, {}^{24}{\rm Mg}, [{}^{28}{\rm Si}], [{}^{56}{\rm Ni}]\right).
\tag{4.42}
$$

From ⁴He to ²⁴Mg it is the standard α-chain, but there is no flow from ²⁸Si to
³²S: ²⁸Si goes directly to ⁵⁶Ni by capturing seven α-particles, skipping the
intermediate isotopes. $[{}^{28}{\rm Si}]$ represents the silicon group
(intermediate-mass elements, IME) and $[{}^{56}{\rm Ni}]$ the nickel–iron group.
In terms of the molar abundances (written with the isotope symbols), the network
is

$$
\begin{aligned}
\frac{d(^4{\rm He})}{dt} =\;& -3\lambda_{3\alpha}(^4{\rm He})^3 + 3\lambda_{{\rm C}(\gamma,3\alpha)}(^{12}{\rm C}) - \lambda_{{\rm C}(\alpha,\gamma)}(^4{\rm He})(^{12}{\rm C})
+ \lambda_{{\rm C}({\rm C},\gamma)}(^{12}{\rm C})^2 + 0.5\lambda_{{\rm C}({\rm O},\alpha+\gamma)}(^{12}{\rm C})(^{16}{\rm O}) \\
& + \lambda_{{\rm O}(\gamma,\alpha)}(^{16}{\rm O}) - \lambda_{{\rm O}(\alpha,\gamma)}(^4{\rm He})(^{16}{\rm O}) + \lambda_{{\rm O}({\rm O},\alpha)}(^{16}{\rm O})^2
+ \lambda_{{\rm Ne}(\gamma,\alpha)}(^{20}{\rm Ne}) - \lambda_{{\rm Ne}(\alpha,\gamma)}(^4{\rm He})(^{20}{\rm Ne}) \\
& + \lambda_{{\rm Mg}(\gamma,\alpha)}(^{24}{\rm Mg}) - \lambda_{{\rm Mg}(\alpha,\gamma)}(^4{\rm He})(^{24}{\rm Mg}) + \lambda_{{\rm Si}(\gamma,\alpha)}(^{28}{\rm Si})
- 7\lambda_{\rm Si\to Ni}(^4{\rm He}) + 7\lambda_{\rm Ni\to Si}(^{56}{\rm Ni}),
\end{aligned}
\tag{4.43}
$$

$$
\begin{aligned}
\frac{d(^{12}{\rm C})}{dt} =\;& \lambda_{3\alpha}(^4{\rm He})^3 - \lambda_{{\rm C}(\alpha,\gamma)}(^4{\rm He})(^{12}{\rm C}) - \lambda_{{\rm C}(\gamma,3\alpha)}(^{12}{\rm C})\\
&- 2\lambda_{{\rm C}({\rm C},\gamma)}(^{12}{\rm C})^2 - \lambda_{{\rm C}({\rm O},\alpha+\gamma)}(^{12}{\rm C})(^{16}{\rm O}) + \lambda_{{\rm O}(\gamma,\alpha)}(^{16}{\rm O}),
\end{aligned}
\tag{4.44}
$$

$$
\begin{aligned}
\frac{d(^{16}{\rm O})}{dt} =\;& \lambda_{{\rm C}(\alpha,\gamma)}(^4{\rm He})(^{12}{\rm C}) - \lambda_{{\rm C}({\rm O},\alpha+\gamma)}(^{12}{\rm C})(^{16}{\rm O}) - \lambda_{{\rm O}(\gamma,\alpha)}(^{16}{\rm O})\\
&- \lambda_{{\rm O}(\alpha,\gamma)}(^{16}{\rm O})(^4{\rm He}) - 2\lambda_{{\rm O}({\rm O},\alpha)}(^{16}{\rm O})^2 + \lambda_{{\rm Ne}(\gamma,\alpha)}(^{20}{\rm Ne}),
\end{aligned}
\tag{4.45}
$$

$$
\begin{aligned}
\frac{d(^{20}{\rm Ne})}{dt} =\;& \lambda_{{\rm C}({\rm C},\gamma)}(^{12}{\rm C})^2 + \lambda_{{\rm O}(\alpha,\gamma)}(^{16}{\rm O})(^4{\rm He}) - \lambda_{{\rm Ne}(\gamma,\alpha)}(^{20}{\rm Ne})\\
&- \lambda_{{\rm Ne}(\alpha,\gamma)}(^{20}{\rm Ne})(^4{\rm He}) + \lambda_{{\rm Mg}(\gamma,\alpha)}(^{24}{\rm Mg}),
\end{aligned}
\tag{4.46}
$$

$$
\begin{aligned}
\frac{d(^{24}{\rm Mg})}{dt} =\;& 0.5\lambda_{{\rm C}({\rm O},\alpha+\gamma)}(^{12}{\rm C})(^{16}{\rm O}) + \lambda_{{\rm Ne}(\alpha,\gamma)}(^{20}{\rm Ne})(^4{\rm He}) - \lambda_{{\rm Mg}(\gamma,\alpha)}(^{24}{\rm Mg})\\
&- \lambda_{{\rm Mg}(\alpha,\gamma)}(^{24}{\rm Mg})(^4{\rm He}) + \lambda_{{\rm Si}(\gamma,\alpha)}(^{28}{\rm Si}),
\end{aligned}
\tag{4.47}
$$

$$
\begin{aligned}
\frac{d[^{28}{\rm Si}]}{dt} =\;& 0.5\lambda_{{\rm C}({\rm O},\alpha+\gamma)}(^{12}{\rm C})(^{16}{\rm O}) + \lambda_{{\rm O}({\rm O},\alpha)}(^{16}{\rm O})^2 + \lambda_{{\rm Mg}(\alpha,\gamma)}(^{24}{\rm Mg})(^4{\rm He})\\
&- \lambda_{{\rm Si}(\gamma,\alpha)}(^{28}{\rm Si}) - \lambda_{\rm Si\to Ni}(^4{\rm He}) + \lambda_{\rm Ni\to Si}[^{56}{\rm Ni}],
\end{aligned}
\tag{4.48}
$$

$$
\frac{d[^{56}{\rm Ni}]}{dt} = \lambda_{\rm Si\to Ni}(^4{\rm He}) - \lambda_{\rm Ni\to Si}[^{56}{\rm Ni}] .
\tag{4.49}
$$

$\lambda_{{\rm C}({\rm O},\alpha+\gamma)} = \lambda_{{\rm C}({\rm O},\alpha){\rm Mg}} + \lambda_{{\rm C}({\rm O},\gamma){\rm Si}}$
is the total ¹²C + ¹⁶O rate with equal branching to magnesium and silicon, and
$\lambda_{\rm Si\to Ni}$, $\lambda_{\rm Ni\to Si}$ are the effective forward and
reverse rates between the silicon and nickel groups, active for
$T_9 > 2.5$ when $Y_{\rm C} + Y_{\rm O} \le 0.004$ (the reverse rate is capped at
10²⁰). The ¹²C + ¹²C and ¹⁶O + ¹⁶O reactions produce ²⁰Ne + α and
$[{}^{28}{\rm Si}]$ + α, respectively.

!!! info "Rate names in the code"
    `r3a` (3α), `rg3a` (¹²C(γ,3α)), `rcag` (¹²C(α,γ)), `roga` (¹⁶O(γ,α)),
    `r1212`, `r1216`, `r1616`, `roag`, `rnega`, `rneag`, `rmgga`, `rmgag`,
    `rsiga`, `rcaag`, `rtiga`, `rsi2ni`, `rni2si`. `NuclearNetwork.calculate_rates`
    returns them as a dictionary of tensors (one value per shell). The equation
    (4.47) of the thesis prints $\lambda_{{\rm Si}(\gamma,\alpha)}(^{28}{\rm Si})(^4{\rm He})$ and
    Eq. (4.48) a minus sign in front of $\lambda_{{\rm Mg}(\alpha,\gamma)}$; the
    code (and Timmes' iso7) uses $+\lambda_{{\rm Si}(\gamma,\alpha)}(^{28}{\rm Si})$ and
    $+\lambda_{{\rm Mg}(\alpha,\gamma)}(^{24}{\rm Mg})(^4{\rm He})$, as written above, which
    conserves mass.

### Energy generation

The mean energy released per unit mass over a step $\Delta t$ is computed from
the change in binding energy,

$$
\epsilon_{\rm nuc}(\rho, T, \mathbf X) = N_A\sum_k\frac{B_k}{A_k}\frac{\Delta X_k}{\Delta t},
\tag{4.50}
$$

with $B_k$ the binding energy of isotope $k$
(`NuclearNetwork.energy_generated_integrated`). This average is appropriate
when the hydrodynamic evolution is slower than the nuclear one, which is the
case in the operator-split scheme of Elpycode. Although very simple, the iso7
network gives energy generation rates and nucleosynthesis close to those of much
larger networks.

### Stiff integration

The network is stiff. In each hydrodynamic step, Elpycode freezes ρ and T and
integrates all shells at once with a 4th-order Rosenbrock method (Shampine
coefficients, see [Press et al. 2007](../references.md#press2007)), with an
independent adaptive step per shell, an analytic Jacobian (checked against
automatic differentiation) and batched LU factorizations
(`NuclearNetwork.integrate`).

## Nuclear statistical equilibrium

At high temperature and density the reactions proceed so fast that an
equilibrium is established among all species through the strong and
electromagnetic interactions — nuclear statistical equilibrium, NSE
([Truran, Cameron & Gilbert 1966](../references.md#truran1966)). Above
$T \approx 3\times10^9$ K silicon photodisintegrates quickly and its
decomposition produces mainly ⁵⁶Ni, the most tightly bound $N = Z$ nucleus.
Neglecting weak interactions, the NSE plasma of the iso7 network consists of ⁴He,
²⁸Si and ⁵⁶Ni, with the Saha equations

$$
\frac{X_{^4{\rm He}}^7}{X_{^{28}{\rm Si}}} = \left(\frac{\theta}{\rho N_A}\right)^6\left(\frac{4^7}{28}\right)^{5/2}
e^{[7B(^4{\rm He}) - B(^{28}{\rm Si})]/k_BT},
\tag{3.58}
$$

$$
\frac{X_{^4{\rm He}}^{14}}{X_{^{56}{\rm Ni}}} = \left(\frac{\theta}{\rho N_A}\right)^{13}\left(\frac{4^{14}}{56}\right)^{5/2}
e^{[14B(^4{\rm He}) - B(^{56}{\rm Ni})]/k_BT},
\tag{3.59}
$$

the constraint $\sum_a X_a = 1$, and $\theta = (2\pi k_BT/(N_Ah^2))^{3/2}$.
Elpycode solves this system by bisection in $\log X_{\rm He}$ for all shells at
once (`NuclearNetwork.nuclear_statistical_equilibrium`).

![NSE](../figures/thesis/fig3_7.png)

*Thesis Fig. 3.7: NSE mass fractions as a function of temperature
(notebook `examples/ch3_3_nuclear_reactions.ipynb`). With
rising temperature at a given density, or decreasing density at a given
temperature, more of the composition resides in light particles, a
transformation that absorbs a large amount of energy.*

The time needed to reach NSE can be estimated by
([Khokhlov 1991](../references.md#khokhlov1991))

$$
\tau_{\rm NSE} = \rho^{0.2}\,e^{179.7/T_9 - 40.5}\ {\rm s},
\tag{3.60}
$$

about an hour at $T = 4\times10^9$ K but only ≈ 10⁻³ s at $6\times10^9$ K. The
high temperatures and densities of the explosion therefore bring most of the
burning to NSE or quasi-NSE, and the nucleosynthesis depends mainly on the
well-known $Q$-values; rate uncertainties matter mostly during ignition, through
the ¹²C + ¹²C and ¹²C + ¹⁶O rates. $\tau_{\rm NSE}$ also enters the time-step
control (`Star.time_step`), and `Star.use_nse = True` replaces the network by the
NSE composition in shells where $\tau_{\rm NSE} \le \Delta t$.
