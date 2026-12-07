# Examples: thesis figures

The notebooks in `examples/`
recompute the figures of Chapter 3, of the validation tests of Section 4.7
and of the τ = 0 model of Chapter 6 of the thesis
([Soares 2017](references.md#soares2017)) with the PyTorch implementation.
Each notebook saves its figures to `docs/figures/thesis/`, so running them
refreshes the images on this site.

```bash
pip install -e ".[docs]" jupyter
cd examples
jupyter nbconvert --to notebook --execute --inplace ch3_*.ipynb ch4_*.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 ch6_*.ipynb   # ~9 min
```

| Notebook | Thesis section | Figures | Elpycode objects used |
|---|---|---|---|
| `ch3_1_equation_of_state.ipynb` | §3.1 Equation of state | 3.1, 3.2 | `elpycode.eos.fermi.fermi_dirac` |
| `ch3_2_opacities.ipynb` | §3.2 Opacities | 3.3, 3.4 | `ThermalConductivity` |
| `ch3_3_nuclear_reactions.ipynb` | §3.3 Nuclear reactions | 3.5, 3.6, 3.7 | `NuclearNetwork.nuclear_statistical_equilibrium`, `nse_timescale` |
| `ch4_7_1_free_fall.ipynb` | §4.7.1 Free-fall collapse | 4.2 | `Star` (`id_eos=0`, hydrodynamics only) |
| `ch4_7_2_sod_shock.ipynb` | §4.7.2 Sod's shock problem | 4.3 | `Star` (artificial viscosity, no gravity) |
| `ch4_7_3_explosive_burning.ipynb` | §4.7.3 Explosive burning | 4.4, 4.5, 4.6 | `NuclearNetwork.integrate`, `energy_generated` |
| `ch6_2_sub_chandrasekhar.ipynb` | §6.2 Sub-Chandrasekhar double detonation | 6.2, 6.4, 6.7 (τ = 0); Tables 6.1, 6.2 | `Star(initial_condition=..., use_nse=True, composition_energy=True)` |

The three Section 4.7 notebooks run in under a minute in total (the Sod
problem, 1000 shells to 0.3 s, takes about 25 s on a CPU).

The shared plotting style (palette, direct labels, panel letters) lives in
`examples/plotstyle.py`.

## §3.1 Equation of state

![Fig 3.1](figures/thesis/fig3_1.png)

*Fig. 3.1: Fermi–Dirac occupation number and the momentum distribution of a
degenerate electron gas.*

![Fig 3.2](figures/thesis/fig3_2.png)

*Fig. 3.2: degeneracy and relativity regimes of the electron gas in the
density–temperature plane.*

## §3.2 Opacities

![Fig 3.3](figures/thesis/fig3_3.png)

*Fig. 3.3: total, radiative and conductive opacities of pure carbon at
T = 10⁸ K.*

![Fig 3.4](figures/thesis/fig3_4.png)

*Fig. 3.4: electron thermal conductivity of pure carbon for T = 10⁷, 10⁸ and
10⁹ K.*

## §3.3 Nuclear reactions

![Fig 3.5](figures/thesis/fig3_5.png)

*Fig. 3.5: Maxwell–Boltzmann and Planck factors of the fusion and
photodisintegration rates.*

![Fig 3.6](figures/thesis/fig3_6.png)

*Fig. 3.6: Gamow peak of ¹²C(α,γ)¹⁶O at T = 2 × 10⁸ K
(E₀ = 0.32 MeV, Δ = 0.17 MeV).*

![Fig 3.7](figures/thesis/fig3_7.png)

*Fig. 3.7: NSE mass fractions of ⁴He, ²⁸Si and ⁵⁶Ni for log ρ = 6–9. The
notebook also prints the NSE timescale, e.g. τ_NSE = 3.3 × 10³ s at
(ρ, T) = (10⁸ g cm⁻³, 4 × 10⁹ K) and 10⁻³ s at 6 × 10⁹ K.*

## §4.7 Validation tests

The figures are discussed on the [Validation](validation.md) page.

![Fig 4.2](figures/thesis/fig4_2.png)

*Fig. 4.2: free-fall collapse of a homogeneous sphere with 100 shells.*

![Fig 4.3](figures/thesis/fig4_3.png)

*Fig. 4.3: spherical Sod shock problem with 1000 shells.*

![Fig 4.4](figures/thesis/fig4_4.png)

*Fig. 4.4: explosive helium burning.*

![Fig 4.5](figures/thesis/fig4_5.png)

*Fig. 4.5: explosive carbon–oxygen burning.*

![Fig 4.6](figures/thesis/fig4_6.png)

*Fig. 4.6: explosive silicon burning.*

## §6.2 Double detonation, τ = 0

The notebook builds the 116-shell Case A model with keyword arguments (no
configuration file), integrates it to t = 1 s in memory (about 9 minutes on
two CPU threads) and compares the yields and energies with Tables 6.1 and
6.2. `TAU_MS` at the top runs other time delays.

![Fig 6.2](figures/thesis/fig6_2.png)

*Fig. 6.2: radii of the helium shells (blue) and of the CO core (orange),
with the helium and carbon detonation fronts (dashed).*

![Fig 6.4](figures/thesis/fig6_4.png)

*Fig. 6.4: temperature, pressure and velocity profiles at 0, 92, 151, 201
and 280 ms; the carbon detonation is at M_r = 0.92, 0.60, 0.30 and 0.02 M☉.*

![Fig 6.7](figures/thesis/fig6_7_tau0ms.png)

*Fig. 6.7, τ = 0: final mass fractions at t = 1 s.*

| M☉ | ⁴He | ¹²C | ¹⁶O | ²⁰Ne | ²⁴Mg | [²⁸Si] | [⁵⁶Ni] |
|---|---|---|---|---|---|---|---|
| thesis | 0.030 | 0.006 | 0.029 | 5.6(−6) | 0.011 | 0.206 | 0.886 |
| notebook | 0.029 | 0.0065 | 0.025 | 5.2(−6) | 0.0086 | 0.206 | 0.885 |

$E_{\rm nuc} = 1.70\times10^{51}$ erg and $E_{\rm exp} = 1.45\times10^{51}$
erg (thesis: 1.8 and $1.6\times10^{51}$ erg).

## Nomoto (1982): accreting white dwarfs

The notebooks in `examples/Nomoto/` build the helium-ignited models of
[Nomoto (1982a)](references.md#nomoto1982a) from his Table 1 and follow the
explosions described in [Nomoto (1982b)](references.md#nomoto1982b): one
notebook per case (`case_A`, `case_B`, `case_C`, `case_E`; cases D and F
ignite carbon at the centre as a deflagration, which Elpycode does not model).
Each notebook builds the model in hydrostatic equilibrium (Helmholtz
potential), ignites the helium shell by isochoric heating to $10^{9.5}$ K and
runs the explosion to t = 1 s with the Coulomb correction, the screening, the
energy-conserving NSE and the composition term. Their figures are written to
`examples/Nomoto/figures/`.

| Case | C+O + He (M☉) | log ρ_c (Elpycode / Nomoto) | log ρ_He (Elpycode / Nomoto) | Nomoto's outcome |
|---|---|---|---|---|
| A | 1.08 + 0.08 | 8.01 / 8.02 | 6.44 / 6.44 | double detonation, $E_{\rm expl} = 1.5\times10^{51}$ erg |
| B | 1.08 + 0.23 | 8.75 / 8.82 | 7.51 / 7.56 | double detonation, $E_{\rm expl} = 1.9\times10^{51}$ erg |
| C | 1.28 + 0.12 | 10.01 / 10.04 | 8.30 / 8.38 | helium detonation only |
| E | 1.13 + 0.27 | 10.00 / 9.90 | 8.73 / 8.67 | (not described in the sources consulted) |

Case A ignites helium at $M_r = 1.086$ M☉, 0.006 M☉ above the base of the
envelope, which needs shells of 0.001 M☉; the other cases ignite the base of
the envelope with shells of 0.01 M☉. The notebooks are distributed without
outputs: the runs take from minutes (cases B, C, E) to a few hours (case A).

## Differences from the thesis

- Fig. 3.2 is computed directly from the Fermi–Dirac integrals (electrons
  only) instead of being redrawn from Kippenhahn & Weigert, so the
  partial-degeneracy band follows the exact η = −2.6 and η = 4.4 contours.
- Figs. 3.3 and 3.4 show a small kink at log ρ = 9.75, the edge of the
  condall06 table, where the code switches to the analytical degenerate fit. The same switch
  exists in the C++ code.
- Fig. 4.3 shows $t = 0.15$ and 0.30 s instead of the 0.125 and 0.25 s of the
  thesis caption: these are the times at which the C++ testbench saves the
  profiles, and the thesis curves match them.
- Figs. 4.4b–4.6b show the energy rate averaged over each output interval, as
  in the thesis, and add the instantaneous rate as a thin gray line; the two
  coincide.
- The notebooks that reproduce the thesis (Chapters 4.7 and 6) switch off the
  Coulomb correction and the screening (`coulomb=False`, `screening=False`),
  which are on by default in `Star`.
- The Chapter 6 notebook uses the energy-conserving NSE and the composition
  term of the energy equation, which are not in the C++ code (see
  [Implementation notes](implementation-notes.md#optional-schemes-not-in-the-c-code));
  with the C++ scheme the run stops at t ≈ 0.21 s. The yields are at t = 1 s,
  so $v_{56\rm Ni}$ = 1.55 × 10⁴ km s⁻¹ is a lower bound (thesis 1.7 × 10⁴).
- The initial-condition file has 0.07 M☉ of helium in 7 shells; the thesis
  text says 0.08 M☉.
