# Elpycode

*An Effective Lagrangian for Nuclear Stellar Astrophysics in a Python package with GPU acceleration by PyTorch.*

**Elpycode** is a one-dimensional, spherically symmetric code for the dynamics of
white dwarf stars and thermonuclear (Type Ia) supernovae. It implements the
*Effective Lagrangian Method* of [Kodama, Donangelo & Guidry](references.md#kodama2009)
coupled to a complete stellar microphysics: an electron–positron–ion–photon
equation of state, radiative and conductive opacities, and the iso7
alpha-chain nuclear network.

The code was developed for the PhD thesis

> E. A. Soares, *Non-equilibrium Phenomena in Thermonuclear Supernovae: from life
> to death of white dwarf stars*, PhD thesis, Instituto de Física, Universidade
> Federal do Rio de Janeiro (2017).
> [PDF](https://elvissoares.github.io/files/Soares2017-PhDThesis.pdf)

and this documentation follows its Chapters 3 (astrophysical ingredients),
4 (numerical details), 6 (delayed thermalization in thermonuclear supernovae)
and Appendix A (semi-degenerate equation of state). Equation numbers such as
(4.19) refer to the thesis.

The original C++ code, [ELcode](https://github.com/elvissoares/ELcode), has been
rewritten as the Python package `elpycode` (repository Elpycode), built on **PyTorch**, **NumPy** and
**torchdiffeq**. Every loop over shells became a vectorized tensor operation,
and several algorithms were replaced by faster or more accurate ones (see
[Implementation notes](implementation-notes.md)).

## Scientific motivation

In the thesis, the hydrodynamic part asks how *retardation effects* change a
thermonuclear explosion. Present-day supernova simulations divide the star into
macroscopic fluid elements (of order 1 km³ in 3D, much larger in 1D) that are
assumed to be in thermodynamic equilibrium. Inside such an element, turbulence,
vortices, convective mixing and other collective motions turn kinetic and
nuclear energy into heat only after a finite time. Elpycode models this delayed
thermalization with a single relaxation time τ (Chapter 6):

$$
\frac{d[\dot Q]}{dt} = \frac{1}{\tau}\left(\dot Q - [\dot Q]\right),
\qquad \dot Q = -q\frac{dV}{dt} + \epsilon M ,
$$

and shows that, for a sub-Chandrasekhar white dwarf (1.08 $M_\odot$ CO core
plus 0.08 $M_\odot$ of accreted helium), the double-detonation explosion
survives for τ ≲ 3 ms but the inward carbon detonation fails for larger τ,
so the ⁵⁶Ni yield drops from ≈ 0.88 to ≲ 0.06 $M_\odot$
([Delayed thermalization](delayed-thermalization.md)).

## What is in the package

| Component | Physics (thesis) | Module |
|---|---|---|
| Equation of state: ions, photons, e⁻e⁺ pairs (Helmholtz table) | §3.1, §4.3, App. A | `elpycode.eos` |
| Radiative and conductive opacities, luminosity | §3.2, §4.4 | `elpycode.conductivity`, `Star.calculate_luminosity` |
| iso7 network, NSE, energy generation | §3.3, §4.5 | `elpycode.thermonuclear` |
| Effective Lagrangian hydrodynamics, gravity, artificial viscosity | §3.4, §4.1, §4.2 | `elpycode.star`, `elpycode.structure` |
| Integration and time-step control | §4.6 | `Star.time_integration`, `Star.time_step` |
| Delayed thermalization | Ch. 6 | `Star.tau`, `Star.dQddt` |
| Input/output in the C++ formats | — | `elpycode.io` |

## Quick example

```python
from elpycode import Star

star = Star(initial_condition="input/CaseA-N116-onepeak.dat",
            tau=2.0e-3,              # delayed thermalization time (s)
            use_nse=True, composition_energy=True)
t, dt = 0.0, 1.0e-4
while t < 0.5:
    t, dt = star.time_integration(t, dt, rtol=1e-4, atol=1e-6, id_dynamics=3)
print(star.shell.X[:, 6].mul(star.shell.M).sum() / 1.98855e33, "Msun of [56Ni]")
```

See [Getting started](getting-started.md) for installation and for running the
models of Chapter 6.

## How to cite

If you use Elpycode, please cite the thesis:

```bibtex
@phdthesis{Soares2017,
  author = {Soares, Elvis do Amaral},
  title  = {Non-equilibrium Phenomena in Thermonuclear Supernovae:
            from life to death of white dwarf stars},
  school = {Universidade Federal do Rio de Janeiro, Instituto de F{\'\i}sica},
  year   = {2017},
  url    = {https://elvissoares.github.io/files/Soares2017-PhDThesis.pdf}
}
```
