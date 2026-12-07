# Getting started

## Installation

Elpycode needs Python ≥ 3.9 with PyTorch, NumPy and torchdiffeq:

```bash
git clone https://github.com/elvissoares/Elpycode.git
cd Elpycode
pip install torch numpy torchdiffeq
pip install -e .              # optional: install the package
python -m pytest tests        # ~40 s
```

The tabulated data are read from the `input/` folder of the repository:

| file | content |
|---|---|
| `input/free_energy-pairs.dat` | Helmholtz free energy of the e⁻e⁺ gas and 8 derivatives on a 171 × 71 grid, $\log(\rho/\mu_e) \in [-6, 11]$, $\log T \in [4, 11]$ ([Appendix A](appendix-a-eos.md)) |
| `input/condall06.dat` | electron thermal conductivity of [Cassisi et al. (2007)](references.md#cassisi2007) ([Opacities](physics/opacities.md)) |
| `input/CaseA-N*-onepeak.dat`, `CaseB-N131-onepeak.dat`, `WD-M1.08-N108.dat` | initial models in hydrostatic equilibrium |

All computations use float64. `elpycode.set_device("cuda")` places new tensors on a
GPU; the default is the CPU.

## Building a star

A `Star` is built either from an initial-condition file or as a uniform
sphere; keyword arguments set the physics (they replace the `star.cfg` file
of the C++ code and stay attributes that can be changed later):

```python
from elpycode import Star, constants as cst

# from an initial-condition file
star = Star(initial_condition="input/CaseA-N232-onepeak.dat",
            id_eos=2,              # 0: dust, 1: polytropic, 2: ions + photons + pairs
            gravity=True, luminosity=True, reactions=True, art_viscosity=True,
            tau=0.0,               # delayed thermalization time (s), Chapter 6
            use_nse=False,         # energy-conserving NSE (not in the C++ code)
            composition_energy=False,  # du/dX term of the energy equation (idem)
            coulomb=True,          # ion-ion Coulomb correction of the EoS (idem)
            screening="thermo")    # plasma screening of the reaction rates (idem)

# or a uniform-density model: N shells, total mass, density, temperature, composition
star = Star(131, 1.31 * cst.M_Sun, 3.0e8, 1.0e7, [0, 0.5, 0.5, 0, 0, 0, 0])
star.shell[109].T = 10 ** 9.5          # per-shell access, as in the C++ code
star.shell.T[:109] = 6.0e7             # or vectorized access to all shells
star.hydrostatic_equilibrium(rtol=1e-10)
star.write_initial_condition("input/my-model.dat")
```

The initial-condition files have two header lines and one line per shell:
`M R Rdot T X_He X_C X_O X_Ne X_Mg X_Si X_Ni` (CGS units, mass fractions).
By default all physics is on, `tau = 0`, the Coulomb correction and the
screening are on, and `use_nse` and `composition_energy` are off.
`coulomb=False, screening=False` gives the physics of the C++ code and of the
thesis. All four options are described in
[Implementation notes](implementation-notes.md#optional-schemes-not-in-the-c-code).

`star.shell` holds one tensor per quantity (`M, Rout, Rdot_out, T, X, Rho, P, u,
cs, L, Eps, ...`).

## Time integration

```python
t, dt = 0.0, 1e-4
while t < 2.5:
    t, dt = star.time_integration(t, dt, rtol=1e-4, atol=1e-6, id_dynamics=3)
```

`id_dynamics` selects the system of equations:

| id | evolved variables | use |
|---|---|---|
| 1 | $R_i, \dot R_i$ | pure hydrodynamics (free fall, shock tubes) |
| 2 | $T_i$ | thermal evolution at fixed structure (cooling) |
| 3 | $R_i, \dot R_i, T_i$ (and $[\dot Q]_i$ if τ > 0), with operator-split burning | explosions |

`time_integration` returns the new time and the next time step chosen by the
criteria of [§4.6](numerics/time-integration.md).

## Reproducing Chapter 6

The models of Chapter 6 use the 116-shell Case A model, the default initial
condition of the driver `scripts/delayed.py` (Python version of `delayed.cpp`;
`--ic` selects another file). Run it for each delay time, in ms, with the
energy-conserving NSE and the composition term (`--nse --econs`; without them
the run stops at t ≈ 0.21 s):

```bash
for tau in 0 1 2 3 3.5 4 4.5 5; do
    python scripts/delayed.py $tau --nse --econs --tend 1.2 --output output/CaseA-N116/tau${tau}ms/
done
```

The notebook `examples/ch6_2_sub_chandrasekhar.ipynb` builds the model with
`Star(initial_condition=..., ...)`, runs the τ = 0 case in memory and makes
Figs. 6.2, 6.4 and 6.7 and the τ = 0 rows of Tables 6.1 and 6.2 (see
[Examples](examples.md)).

The driver writes one file per quantity (`radius.dat`, `temperature.dat`,
`nickel.dat`, `energy.dat`, `luminosity.dat`, ...), each line holding the time
followed by the values of all shells, as `OutDynamics` did in the C++ code.

## Regenerating the figures and the pairs table

```bash
python docs/scripts/make_figures.py          # figures of this documentation
python scripts/make_pairs_table.py new.dat   # Helmholtz table with exact derivatives (~10 min)
```

## Building this documentation

```bash
pip install mkdocs-material "mkdocstrings[python]"
mkdocs serve
```
