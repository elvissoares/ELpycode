# Elpycode

**An Effective Lagrangian for Nuclear Stellar Astrophysics in a Python package with GPU acceleration by PyTorch.**

Elpycode is a Lagrangian shell model of white dwarfs and thermonuclear
(Type Ia) supernovae, written with **PyTorch**, **NumPy** and **torchdiffeq**.
All shell operations are tensor operations, so the code runs on the CPU or, with
`elpycode.set_device("cuda")`, on a GPU. The package is imported as `elpycode`.

The code is a rewrite of the C++ code
[ELcode](https://github.com/elvissoares/ELcode), developed for the PhD thesis
of E. A. Soares, *Non-equilibrium Phenomena in Thermonuclear Supernovae*
(UFRJ, 2017). It keeps the classes and the physics of the C++ code (effective
Lagrangian hydrodynamics in spherical shells, Helmholtz equation of state of
ions + photons + electron–positron pairs, electron conduction and radiative
opacities, the iso7 nuclear network, nuclear statistical equilibrium and the
delayed thermalization of Chapter 6) and reproduces its results, with
vectorized algorithms and a few physical and numerical extensions.

## Installation

```bash
pip install -e ".[test]"            # torch, numpy, torchdiffeq, pytest
python -m pytest                    # 62 tests, ~40 s on a CPU
```

`pip install -e ".[docs,examples]"` adds what the documentation and the
notebooks need.

## Quick start

```python
from elpycode import Star, constants as cst

# a model from an initial-condition file (M, R, Rdot, T and 7 mass fractions per shell)
star = Star(initial_condition="input/CaseA-N116-onepeak.dat",
            tau=2e-3,                       # delayed thermalization time (s)
            use_nse=True, composition_energy=True)
t, dt = 0.0, 1e-4
while t < 1.0:
    t, dt = star.time_integration(t, dt, rtol=1e-4, atol=1e-6, id_dynamics=3)

# a uniform sphere relaxed to hydrostatic equilibrium
star = Star(131, 1.31 * cst.M_Sun, 3e8, 1e7, [0, .5, .5, 0, 0, 0, 0])
star.shell.T[109] = 10 ** 9.5
star.hydrostatic_equilibrium(rtol=1e-10, potential="helmholtz")
```

The keyword arguments of `Star` set the physics: `id_eos`, `gravity`,
`luminosity`, `reactions`, `art_viscosity`, `tau`, and the options below.

## Physics and numerics beyond the C++ code

| `Star` keyword | default | C++ / thesis | |
|---|---|---|---|
| `coulomb` | `True` | `False` | ion-ion Coulomb correction of the EoS (Potekhin & Chabrier 2000) |
| `screening` | `"thermo"` | `False` | plasma screening of the reaction rates, H = f(Γ₁) + f(Γ₂) − f(Γ₁₂) |
| `use_nse` | `False` | `False` | energy-conserving NSE in the hot ash (stable coupling of burning and temperature) |
| `composition_energy` | `False` | `False` | change of the internal energy with composition in the energy equation |

`Star(..., coulomb=False, screening=False)` reproduces the C++ code. The
regression tests compare the EoS, the network, the conductivity and the
coupled dynamics with the C++ values (to 1e-9–1e-10).

## Examples

Jupyter notebooks in `examples/` reproduce the figures of the thesis and the
models of Nomoto (1982):

| notebook | content |
|---|---|
| `ch3_1_equation_of_state` | Figs. 3.1–3.2: Fermi–Dirac occupation, degeneracy diagram |
| `ch3_2_opacities` | Figs. 3.3–3.4: opacities and electron conductivity |
| `ch3_3_nuclear_reactions` | Figs. 3.5–3.7: Gamow peak, NSE |
| `ch4_7_1_free_fall`, `ch4_7_2_sod_shock`, `ch4_7_3_explosive_burning` | Figs. 4.2–4.6: validation tests |
| `ch6_2_sub_chandrasekhar` | Figs. 6.2, 6.4, 6.7 and Tables 6.1–6.2 (τ = 0) |
| `Nomoto/case_A`, `case_B`, `case_C`, `case_E` | accreting white dwarf models of Nomoto (1982a,b) |

The driver `scripts/delayed.py` (Python version of `delayed.cpp`) runs the
models of Chapter 6 and writes one file per quantity:

```bash
python scripts/delayed.py 0 --nse --econs --tend 1.0     # tau = 0 ms
```

## Documentation

The documentation in `docs/` (MkDocs Material) follows Chapters 3, 4 and 6 and
Appendix A of the thesis — equation of state, opacities, nuclear network,
effective Lagrangian hydrodynamics, time integration, delayed thermalization —
with the corresponding code, validation figures, implementation notes and the
references (with DOIs):

```bash
mkdocs serve                              # http://127.0.0.1:8000
```

## Package layout

| module | C++ origin | content |
|---|---|---|
| `elpycode/constants.py` | `cpp_constants_CGS.hpp` | CGS constants, iso7 masses, charges and binding energies |
| `elpycode/utils.py` | `util/tridag.hpp` | batched tridiagonal solver (parallel cyclic reduction), composition helpers |
| `elpycode/structure.py` | `stellar_structure_equations.hpp` | geometric functions of the effective Lagrangian |
| `elpycode/eos/fermi.py` | `eos/fermi.cpp` | generalized Fermi–Dirac integrals |
| `elpycode/eos/fermions.py` | `eos/fermions.cpp` | pairs EoS (autograd derivatives) and biquintic Hermite table |
| `elpycode/eos/__init__.py` | `eos.cpp` | `Ions`, `Photons`, `EoS` |
| `elpycode/coulomb.py` | — | Coulomb free energy of the ions, EoS correction and screening |
| `elpycode/thermonuclear.py` | `thermonuclear.cpp` | iso7 rates, Jacobian, NSE, batched Rosenbrock integrator |
| `elpycode/conductivity.py` | `conductivity.cpp` | condall06 table, Iben (1975), Shternin–Yakovlev / Potekhin |
| `elpycode/star.py` | `star.cpp/hpp` | `Shells` (structure of arrays) and `Star` |
| `elpycode/io.py` | `user_IO.hpp` | initial-condition files, `OutDynamics` |
| `scripts/delayed.py` | `delayed.cpp` | driver of the Chapter 6 models |
| `tests/` | `testbench.cpp` | pytest suite |

`input/` holds the data files: the Helmholtz free-energy table of the pairs
(`free_energy-pairs.dat`), the condall06 conductivity table
(`condall06.dat`) and the initial models (`CaseA-N*.dat`, `CaseB-N131-onepeak.dat`,
`WD-M1.08-N108.dat`).

## Citing

The repository has a `CITATION.cff` file (GitHub shows it as "Cite this
repository"). Please cite the thesis in which the method was developed:

E. A. Soares, *Non-equilibrium Phenomena in Thermonuclear Supernovae: from life
to death of white dwarf stars*, PhD thesis, Universidade Federal do Rio de
Janeiro (2017). <https://elvissoares.github.io/files/Soares2017-PhDThesis.pdf>

## License

Elpycode is distributed under the BSD 3-Clause License (see `LICENSE`). The
data files in `input/` include tables from other authors (the condall06
conductivity table of Cassisi et al. 2007 / Potekhin); please cite their
papers when you use them.
