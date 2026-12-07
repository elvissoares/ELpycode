# Equation of state

*Thesis §3.1 and §4.3. Code: [`elpycode.eos`](../api.md#equation-of-state).*

The equation of state of white dwarf matter is essentially governed by the
degenerate electron gas. Further contributions come from the photon gas, the
nuclei, and from electron–positron pair creation at high temperatures.
Solidification effects are neglected, so the nuclei are treated as an ideal
gas, and the Coulomb corrections between electrons and baryons, which are only
marginal, are also neglected. The pressure and the specific internal energy are
sums over the four components:

$$
p(\rho, T, \mathbf X) = p_{\rm rad} + p_{\rm ion} + p_{\rm ele} + p_{\rm pos},
\tag{3.1, 4.34}
$$

$$
u(\rho, T, \mathbf X) = u_{\rm rad} + u_{\rm ion} + u_{\rm ele} + u_{\rm pos}.
\tag{4.35}
$$

The routine takes the density $\rho$, the temperature $T$ and the mass
fractions $\mathbf X$ as input and returns $p$, $u$, $s$ and the partial
derivatives

$$
\left(\frac{\partial p}{\partial \rho}\right)_T,\;
\left(\frac{\partial p}{\partial T}\right)_\rho,\;
\left(\frac{\partial u}{\partial \rho}\right)_T,\;
\left(\frac{\partial u}{\partial T}\right)_\rho ,
\tag{4.36}
$$

from which the specific heats $c_v$, $c_p$, the adiabatic index $\gamma$ and
the sound speed $c_s$ follow. Their thermodynamic consistency (Maxwell
relations) is verified as proposed by [Timmes & Arnett (1999)](../references.md#timmes1999a);
see [Appendix A](../appendix-a-eos.md#thermodynamic-consistency).

```python
from elpycode import EoS
import torch

eos = EoS(id_eos=2)                      # 0: dust, 1: polytropic, 2: full EoS
rho = torch.tensor([1e6, 1e9]); T = torch.tensor([1e8, 3e9])
X = torch.tensor([[0, .5, .5, 0, 0, 0, 0]] * 2, dtype=torch.float64)
r = eos.evaluate(rho, T, X)              # r.P, r.u, r.s, r.dPdrho, r.cs, r.cv, ...
```

## Radiation

Thermal radiation in local thermodynamic equilibrium with matter has

$$
p_{\rm rad} = \frac{a T^4}{3}, \qquad u_{\rm rad} = \frac{3 p_{\rm rad}}{\rho},
\tag{3.2–3.3}
$$

with $a$ the radiation density constant (`elpycode.eos.Photons`).

## Ionized ideal gas

For completely ionized material the number density of free ions is

$$
n_{\rm ion} = \rho N_A \sum_k \frac{X_k}{A_k}, \qquad
\frac{1}{\mu} = \sum_k \frac{X_k}{A_k},
\tag{3.4–3.5}
$$

where $X_k$ is the mass fraction of isotope $k$ and $\mu$ the mean molecular
weight per ion. The ions form an ideal gas,

$$
p_{\rm ion} = n_{\rm ion} k T, \qquad u_{\rm ion} = \frac{3}{2}\frac{p_{\rm ion}}{\rho}.
\tag{3.6–3.7}
$$

The entropy is the Sackur–Tetrode expression with the mean ion mass
$m = m_u \mu$ (`elpycode.eos.Ions`).

## Semi-degenerate fermion gas

According to the Pauli principle each quantum level is either occupied by one
electron or vacant, so non-interacting (or weakly interacting) electrons obey
the Fermi–Dirac distribution [Landau & Lifshitz (1980)](../references.md#landau1980).
The number density of electrons with momenta between $p$ and $p+dp$ is

$$
n_{\rm ele}(p)\,dp = \frac{8\pi p^2 dp}{h^3}\,
\frac{1}{e^{-\eta + x} + 1},
\tag{3.8}
$$

where $x = \varepsilon/k_BT$, $\eta = \mu/k_BT$ is the degeneracy parameter,
$\mu$ the chemical potential and $\varepsilon$ the kinetic energy (without the
rest mass). At $T = 0$ (complete degeneracy) $n_{\rm ele}(p) > 0$ for
$p \le p_F$ and vanishes otherwise: unlike an ideal gas, the electron motion does
not cease at zero temperature, and in a white dwarf this motion supplies the
pressure that keeps the star from collapsing under its own gravity.

![Fermi-Dirac occupation](../figures/thesis/fig3_1.png)

*Thesis Fig. 3.1: (a) the occupation number $q(\eta,x) = 1/(e^{x-\eta}+1)$
for η = −1, 0, 4 and 9, with $q = 1/2$ at $x = \eta$; (b) the momentum
distribution of a completely degenerate gas (step at $p_F$) and of a gas with
η = 20 (notebook `examples/ch3_1_equation_of_state.ipynb`).*

Following Cox & Giuli ([Weiss et al. 2004](../references.md#weiss2004)), the
electron density, pressure and specific energy are written in terms of $\eta$
and the relativity parameter $\beta = k_BT/m_ec^2$:

$$
n_{\rm ele} = \frac{8\pi\sqrt2}{h^3} m_e^3c^3 \beta^{3/2}\left[F_{1/2}(\eta,\beta) + \beta F_{3/2}(\eta,\beta)\right],
\tag{3.9}
$$

$$
p_{\rm ele} = \frac{16\pi\sqrt2}{3h^3} m_e^4c^5 \beta^{5/2}\left[F_{3/2}(\eta,\beta) + \tfrac12\beta F_{5/2}(\eta,\beta)\right],
\tag{3.10}
$$

$$
u_{\rm ele} = \frac{8\pi\sqrt2}{h^3}\frac{m_e^4c^5}{\rho} \beta^{5/2}\left[F_{3/2}(\eta,\beta) + \beta F_{5/2}(\eta,\beta)\right],
\tag{3.11}
$$

with the generalized Fermi–Dirac integrals

$$
F_k(\eta,\beta) = \int_0^\infty \frac{x^k\,(1 + \beta x/2)^{1/2}}{\exp(x-\eta) + 1}\,dx ,
\tag{3.12}
$$

evaluated as described in [Appendix A](../appendix-a-eos.md#evaluation-of-the-fermi-dirac-integrals).

### Electron–positron pairs

At temperatures ≳ 10⁹ K an appreciable fraction of the Planck photons has
energies above $2m_ec^2$ and creates $e^\pm$ pairs, $e^- + e^+ \rightleftharpoons \gamma$.
Chemical equilibrium with $\eta_\gamma = 0$ gives

$$
\eta + \eta_+ = 0,
\tag{3.14}
$$

and adding the pair rest-mass energy $2mc^2$ to the positron energy, the
positron number density, pressure and energy are

$$
n_{\rm pos} = \frac{8\pi\sqrt2}{h^3} m_e^3c^3 \beta^{3/2}\left[F_{1/2}(-\eta-2/\beta,\beta) + \beta F_{3/2}(-\eta-2/\beta,\beta)\right],
\tag{3.16}
$$

$$
p_{\rm pos} = \frac{16\pi\sqrt2}{3h^3} m_e^4c^5 \beta^{5/2}\left[F_{3/2}(-\eta-2/\beta,\beta) + \tfrac{\beta}{2} F_{5/2}(-\eta-2/\beta,\beta)\right],
\tag{3.17}
$$

$$
u_{\rm pos} = \frac{8\pi\sqrt2}{h^3}\frac{m_e^4c^5}{\rho} \beta^{5/2}\left[F_{3/2}(-\eta-2/\beta,\beta) + \beta F_{5/2}(-\eta-2/\beta,\beta)\right] + \frac{2mc^2 n_{\rm pos}}{\rho}.
\tag{3.18}
$$

When ions are present, some electrons come from ionization and others from
pairs. Charge neutrality requires

$$
n_{\rm ele}^{(m)} = \frac{N_A\rho}{\mu_e} = n_{\rm ele} - n_{\rm pos},
\qquad \frac{1}{\mu_e} = \sum_k \frac{Z_k X_k}{A_k},
\tag{3.19–3.20}
$$

which determines $\eta(n^{(m)}_{\rm ele}, T)$. In Elpycode this root is found by
a vectorized safeguarded Newton iteration (`Fermions.eta_search`).

![Degeneracy regimes](../figures/eos_pressure.png)

*Pressure of a pure ¹²C plasma (ions + photons + pairs) computed with
`EoS(2)`; compare with thesis Fig. A.1. At low density the curves are
radiation- or ion-dominated; at high density they merge into the
temperature-independent degenerate-electron pressure.*

The lines of constant η separate the non-degenerate and degenerate phases; the
band $-2.6 \le \eta \le 4.4$ marks partial degeneracy. In the non-degenerate
phase the line $\beta = 1$ divides the non-relativistic ($\beta \ll 1$) from the
extremely relativistic ($\beta \gg 1$) regime; in the degenerate phase the line
$y = p_F/m_ec = 1$ plays that role. White dwarf cores sit in the degenerate,
mildly relativistic region (thesis Fig. 3.2).

![Degeneracy diagram](../figures/thesis/fig3_2.png)

*Thesis Fig. 3.2: the $(\log\rho/\mu_e, \log T)$ plane for the electron gas.
The η = −2.6 and η = 4.4 lines are computed from $n_e(\eta,\beta)$ with the
Fermi–Dirac integrals of `elpycode.eos.fermi`; β = 1 falls at log T = 9.77 and
y = 1 at log(ρ/μₑ) = 5.99 (notebook `examples/ch3_1_equation_of_state.ipynb`).*

## Ion-ion Coulomb interactions

*Not in the thesis nor in the C++ code; on by default in the Python version
(`EoS(2, coulomb=True)`, `Star(coulomb=True)`).*

The ideal-gas treatment of the ions neglects their Coulomb repulsion. Its
strength is measured by the coupling parameter of each species,

$$
\Gamma_j = \frac{(Z_je)^2}{a_j k_BT} = Z_j^{5/3}\,\Gamma_e, \qquad
\Gamma_e = \frac{e^2}{a_e k_BT}, \quad a_e = \left(\frac{3}{4\pi n_e}\right)^{1/3},
$$

which reaches $\Gamma_{\rm C} \sim 0.3$ in carbon at $\rho \sim 10^7$
g cm⁻³ and $T \sim 3\times10^9$ K, and $\Gamma_{\rm C} > 100$ in the cold
cores of massive white dwarfs. The excess free energy per ion of the
one-component plasma (OCP) is the fit of
[Potekhin & Chabrier (2000)](../references.md#potekhin2000) for the Coulomb
liquid,

$$
\begin{aligned}
f(\Gamma) = \frac{F_{\rm ii}}{N k_BT} =\;& A_1\left[\sqrt{\Gamma(A_2+\Gamma)}
 - A_2\ln\left(\sqrt{\Gamma/A_2} + \sqrt{1+\Gamma/A_2}\right)\right]
 + 2A_3\left[\sqrt\Gamma - \arctan\sqrt\Gamma\right]\\
 &+ B_1\left[\Gamma - B_2\ln\left(1+\frac{\Gamma}{B_2}\right)\right]
 + \frac{B_3}{2}\ln\left(1+\frac{\Gamma^2}{B_4}\right),
\end{aligned}
$$

with $A_1 = -0.9070$, $A_2 = 0.62954$, $A_3 = -\sqrt3/2 - A_1/\sqrt{A_2}$,
$B_1 = 0.00456$, $B_2 = 211.6$, $B_3 = -10^{-4}$, $B_4 = 0.00462$. It has the
Debye–Hückel limit $f \to -\Gamma^{3/2}/\sqrt3$ for $\Gamma \ll 1$ and
$u = \Gamma f' \approx -0.9\,\Gamma$ for $\Gamma \gg 1$. For a mixture the
linear mixing rule gives, per unit mass,

$$
F_{\rm C} = N_Ak_BT\sum_j Y_j f(\Gamma_j), \qquad
u_{\rm C} = N_Ak_BT\sum_j Y_j\,\Gamma_jf'(\Gamma_j), \qquad
p_{\rm C} = \frac{\rho\,u_{\rm C}}{3},
$$

and the entropy and all first derivatives follow analytically from $f$, so
the EoS stays thermodynamically consistent (`elpycode.coulomb.CoulombIons`).
The correction lowers the pressure by about 1.6% in degenerate white dwarf
matter, which is enough to change the structure of massive white dwarfs: for
the accreting models of Nomoto (1982a) the central density of the
1.40 M☉ models rises from $10^{9.3}$ to $10^{10.0}$ g cm⁻³, in agreement with
Nomoto's values (see [Examples](../examples.md#nomoto-1982-accreting-white-dwarfs)).
The solid phase ($\Gamma > 175$) is described by the liquid fit, and the
quantum corrections of the ion motion are neglected.

## Implementation: the Helmholtz table

Computing the Fermi integrals during a simulation is too expensive, so the
electron–positron contribution is read from a table of the Helmholtz free
energy on a regular grid in $(\log T, \log(\rho/\mu_e))$, spanning
$\log T \in [4, 11]$ and $\log(\rho/\mu_e) \in [-6, 11]$. The procedure is the
Helmholtz equation of state of [Timmes & Swesty (2000)](../references.md#timmes2000a):
a biquintic Hermite interpolation of $f$ that reproduces the free energy and its
first and second derivatives exactly at the grid points. The algorithm is
detailed in [Appendix A](../appendix-a-eos.md#helmholtz-equation-of-state).

Points outside the table fall back to the direct evaluation of the Fermi
integrals, only for the affected shells (`InterpolatedFermions.evaluate`).

!!! note "Polytropic and dust options"
    `id_eos = 1` is a polytropic gas with $\gamma = 7/5$ and `id_eos = 0` a
    pressureless dust, used in the free-fall test.
