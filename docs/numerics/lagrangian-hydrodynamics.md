# Effective Lagrangian hydrodynamics

*Thesis §4.1, §4.2 and §3.4. Code: [`elpycode.star`](../api.md#star-and-shells),
[`elpycode.structure`](../api.md#shell-geometry).*

A full simulation of explosive nucleosynthesis and shock propagation in white
dwarf matter must solve the hydrodynamic equations together with the nuclear
reactions, the transport properties and the equation of state. Elpycode does this
in one dimension: rather than the best possible multidimensional resolution, the
aim is the best one-dimensional calculation with the best physical and
astrophysical ingredients.

The one-dimensional hydrodynamics uses the **Effective Lagrangian Method** of
[Kodama, Donangelo & Guidry](../references.md#kodama2009) instead of finite
elements or other standard schemes. The formulation follows the formation and
propagation of shock waves accurately and keeps complete control of the physical
quantities, in particular of the energy balance during the explosion.

## Shells

The stellar interior is made of $N$ homogeneous spherical shells. The dynamical
coordinates are the radii of the shell surfaces,
$\{R_i\} = \{R_0, R_1, \dots, R_N\}$ with $R_0 = 0$. Quantities of the shell
between $R_{i-1}$ and $R_i$ carry the index $i$ (density $\rho_i$, temperature
$T_i$, abundances $\mathbf X_i$, ...). The mass of each shell is constant,

$$
m_i = \frac{4\pi}{3}\rho_i\left(R_i^3 - R_{i-1}^3\right),
\tag{4.1}
$$

and the density is uniform within it. The Lagrangian of the system is

$$
\mathcal L(\{R_i\},\{T_i\},\{\mathbf X_i\}) = K - \Omega - U ,
\tag{4.2}
$$

with $K$ the kinetic energy, $\Omega$ the gravitational energy and $U$ the
internal energy of the fluid.

In Elpycode the shells are stored as a *structure of arrays*: `star.shell.Rout`
is the tensor of the $R_i$, `star.shell.Rin` the $R_{i-1}$, `star.shell.M` the
$m_i$, and so on, so that every expression below is evaluated for all shells
at once.

### Kinetic energy

The continuity equation $r^{-2}\,d(r^2v)/dr = -\dot\rho/\rho$ with a uniform
$\dot\rho$ inside the shell gives the velocity field

$$
v_i(r) = A r + \frac{B}{r^2}, \qquad v_i(R_i) = \dot R_i,\quad v_i(R_{i-1}) = \dot R_{i-1},
\tag{4.4–4.5}
$$

$$
A = \frac{R_i^2\dot R_i - R_{i-1}^2\dot R_{i-1}}{R_i^3 - R_{i-1}^3},
\tag{4.6}
$$

$$
B = -\frac{R_i^2R_{i-1}^2\left(\dot R_iR_{i-1} - \dot R_{i-1}R_i\right)}{R_i^3 - R_{i-1}^3}.
\tag{4.7}
$$

The kinetic energy of shell $i$ is then a quadratic form in the velocities of
its two surfaces,

$$
K_i = \frac12\rho_i\int_{R_{i-1}}^{R_i} v_i^2(r)\,4\pi r^2dr
= \frac12\begin{pmatrix}\dot R_{i-1} & \dot R_i\end{pmatrix}
\begin{pmatrix}\Pi^{(i)}_{11} & \Pi^{(i)}_{12}\\ \Pi^{(i)}_{21} & \Pi^{(i)}_{22}\end{pmatrix}
\begin{pmatrix}\dot R_{i-1}\\ \dot R_i\end{pmatrix},
\tag{4.8}
$$

$$
\begin{aligned}
\Pi^{(i)}_{11} &= \frac35\frac{\xi^3(\xi^3 + 3\xi^2 + 6\xi + 5)}{(\xi^2 + \xi + 1)^3}m_i,\\
\Pi^{(i)}_{12} = \Pi^{(i)}_{21} &= \frac{9}{10}\frac{\xi^2(\xi^2 + 3\xi + 1)}{(\xi^2 + \xi + 1)^3}m_i,\\
\Pi^{(i)}_{22} &= \frac35\frac{5\xi^3 + 6\xi^2 + 3\xi + 1}{(\xi^2 + \xi + 1)^3}m_i,
\end{aligned}
\tag{4.9–4.11}
$$

where $\xi \equiv R_{i-1}/R_i$ (4.12) (`shell.ksi`; functions `structure.T_11`,
`T_12`, `T_22`). The total kinetic energy

$$
K = \frac12\sum_{i,j}\Pi_{ij}v_iv_j, \qquad v_i = \dot R_i,
\tag{4.13}
$$

involves the symmetric tridiagonal matrix

$$
\mathbf\Pi = \begin{pmatrix}
\Pi^{(1)}_{22} + \Pi^{(2)}_{11} & \Pi^{(2)}_{12} & 0 & \cdots & 0\\
\Pi^{(2)}_{21} & \Pi^{(2)}_{22} + \Pi^{(3)}_{11} & \Pi^{(3)}_{12} & \cdots & 0\\
\vdots & & \ddots & & \vdots\\
0 & \cdots & \Pi^{(n-1)}_{21} & \Pi^{(n-1)}_{22} + \Pi^{(n)}_{11} & \Pi^{(n)}_{12}\\
0 & \cdots & 0 & \Pi^{(n)}_{21} & \Pi^{(n)}_{22}
\end{pmatrix}
\tag{4.14}
$$

(`Star.t_matrix`, assembled by `structure.assemble_tridiagonal`).

### Gravitational energy

Since $GM_\odot/R_\oplus c^2 \sim 10^{-4}$, general relativity is not needed
and the self-gravity enters through $\mathbf f = -\nabla\Phi$ with
$\nabla^2\Phi = 4\pi G\rho$ (3.61). In the shell model, Poisson's equation is
solved together with the hydrodynamics through the variational principle: the
gravitational energy

$$
\Omega = -\frac{G}{2}\iint d^3r_1d^3r_2\frac{\rho(\mathbf r_1)\rho(\mathbf r_2)}{|\mathbf r_1 - \mathbf r_2|}
\tag{4.15}
$$

splits into a contribution of each shell, from its interaction with the inner
shells (Gauss' law) and its self-interaction,

$$
\Omega = -G\sum_{i=1}^N\frac{3}{10}\frac{m_i}{R_i}\left[f(\xi)m_i + g(\xi)M_{i-1}\right],
\tag{4.16}
$$

$$
f(\xi) = \frac{3\xi^3 + 6\xi^2 + 4\xi + 2}{(\xi^2 + \xi + 1)^2},\qquad
g(\xi) = 5\frac{\xi + 1}{\xi^2 + \xi + 1},
$$

with $M_{i-1} = \sum_{j<i}m_j$ (`Star.gravitational_energy`).

### Internal energy

$$
U = \sum_{i=1}^N u(\rho_i, T_i, \mathbf X_i)\,m_i ,
\tag{4.17}
$$

with $u$ the specific internal energy of the [equation of state](../physics/equation-of-state.md).

## Equations of motion

The Euler–Lagrange equations

$$
\frac{d}{dt}\left(\frac{\partial\mathcal L}{\partial\dot R_i}\right) = \frac{\partial\mathcal L}{\partial R_i}
\tag{4.18}
$$

give

$$
\mathbf\Pi\frac{d^2\mathbf R}{dt^2} = \mathbf\Theta\frac{d\mathbf R}{dt} + \mathbf F,
\qquad \mathbf\Theta = -\frac12\frac{d\mathbf\Pi}{dt},
\tag{4.19}
$$

where $\mathbf\Theta$ (`Star.q_matrix`, functions `structure.Q_11`, `Q_12`,
`Q_22`) has the same tridiagonal structure as $\mathbf\Pi$, and the
generalized force on surface $i$ is

$$
\begin{aligned}
F_i = 4\pi R_i^2\left(\Delta p_{(i)} + \Delta q_{(i)}\right)
- \frac{G}{R_i^2}\Big[&f_1^{(i)}m_i^2 + f_2^{(i+1)}m_{i+1}^2\\
&+ g_1^{(i)}m_iM_{i-1} + g_2^{(i+1)}m_{i+1}M_i\Big],
\end{aligned}
\tag{4.20}
$$

with $\Delta p_{(i)} = p_i - p_{i+1}$, $\Delta q_{(i)} = q_i - q_{i+1}$, the
boundary condition $p_{n+1} = q_{n+1} = 0$, and

$$
\begin{aligned}
f_1 &= \frac35\frac{5\xi^3 + 6\xi^2 + 3\xi + 1}{(\xi^2 + \xi + 1)^3}, &
f_2 &= \frac{9}{10}\frac{\xi^4(\xi^2 + 3\xi + 1)}{(\xi^2 + \xi + 1)^3},\\
g_1 &= \frac32\frac{2\xi + 1}{(\xi^2 + \xi + 1)^2}, &
g_2 &= \frac32\frac{\xi^3(\xi + 2)}{(\xi^2 + \xi + 1)^2}
\end{aligned}
\tag{4.21–4.24}
$$

(`Star.f_vector`). Each time derivative requires the solution of the
tridiagonal system (4.19); Elpycode uses a batched parallel cyclic reduction
(`elpycode.utils.tridiagonal_solve`), which needs $\lceil\log_2N\rceil$
vectorized sweeps instead of the $N$ sequential steps of the Thomas algorithm.

### Energy and abundance equations

The equations of motion are coupled to the energy balance, the first law of
thermodynamics

$$
\frac{dU}{dt} = -p\frac{dV}{dt} + \dot Q .
\tag{4.25}
$$

With $U = u(\rho, T, \mathbf X)m$ it becomes an equation for the
temperature,

$$
C_v\frac{dT}{dt} = -\left(\frac{\partial U}{\partial\rho}\right)_T\frac{d\rho}{dt} - p\frac{dV}{dt} + \dot Q,
\tag{4.27}
$$

$$
\dot Q = -q\frac{dV}{dt} + m\epsilon - L ,
\tag{4.28}
$$

where $C_v = c_vm$, $q$ is the artificial viscosity, $\epsilon$ the nuclear
energy generation rate per gram and $L$ the radiative plus conductive
luminosity (`Star.thermal_conduction_equation`; in the code `shell.L` is the net
heat *gained*, see [Opacities](../physics/opacities.md#luminosity-of-a-shell)).
Without diffusion of the elements, the abundances evolve as

$$
\frac{dX_a}{dt} = \sum_b\Lambda_{ab}(\rho, T, \mathbf X),
\tag{4.29}
$$

given by the [nuclear network](../physics/nuclear-reactions.md). Once the
equation of state, the nuclear energy generation, the artificial viscosity and
the luminosity are specified, Eqs. (4.19), (4.27) and (4.29) are solved for
$\{R_i, T_i, \mathbf X_i\}$.

### Energy conservation

The total energy

$$
E = K + \Omega + U
\tag{4.30}
$$

is strictly conserved without nuclear reactions and luminosity, independently of
the number of shells:

$$
\frac{dE}{dt} = \sum_{i=1}^N\left(m_i\epsilon_i - L_i\right).
\tag{4.31}
$$

This is the basic advantage of the Effective Lagrangian Method: it keeps
absolute control of the energy content even for small $N$. In addition, in the
large-$N$ limit for spherically symmetric systems the method is equivalent to
the reactive Euler equations with an artificial viscosity term. In the tests,
adiabatic evolution of the 232-shell Case A model conserves $K + \Omega + U$ to
better than $10^{-7}|\Omega|$ over 10 ms ([Validation](../validation.md)).

## Artificial viscosity

To prevent non-physical high-frequency oscillations in shocks,
[von Neumann & Richtmyer (1950)](../references.md#vonneumann1950) introduced the
artificial viscosity

$$
q = \begin{cases}(q_0\Delta R)^2\rho\,(\dot\rho/\rho)^2, & \dot\rho > 0,\\ 0, & \dot\rho < 0,\end{cases}
\tag{4.32}
$$

where $\Delta R$ is the shell thickness and $q_0$ a dimensionless parameter.
Elpycode uses this form with $q_0^2 = 1.2$ (the bulk-viscosity form of Monaghan
1983 with $\alpha = 0$, $\beta = 1.2$), applied to compressing shells except the
central one (`Star.calculate_artificial_viscosity`). The original prescription
works in Cartesian coordinates but produces viscosity in a spherical
homologous collapse ($v_r \propto r$) where there is no shock; the cure
([Bodenheimer et al. 2006](../references.md#bodenheimer2006)) is

$$
q = -q_0^2\rho(\Delta r)^2|\nabla\cdot\mathbf v|\left(\frac{\partial v_r}{\partial r} - \frac13\nabla\cdot\mathbf v\right),
\tag{4.33}
$$

which vanishes in free fall. The free-fall test is therefore run without
artificial viscosity ([Validation](../validation.md#free-fall-collapse)).

## Hydrostatic equilibrium

Initial models are built in hydrostatic equilibrium by minimizing the total
energy over the radii at fixed temperatures and composition
(`Star.hydrostatic_equilibrium`). The C++ code minimized $\Omega + U$ with
Powell's method; Elpycode uses Newton iterations with the exact tridiagonal
Hessian (three Hessian-vector products by automatic differentiation) and a
Levenberg damping, converging in 10–15 iterations.

```python
star.hydrostatic_equilibrium(rtol=1e-10)                         # minimizes Omega + U
star.hydrostatic_equilibrium(rtol=1e-10, potential="helmholtz")  # minimizes Omega + F
```

At fixed temperature the equilibrium of the equations of motion,
$\mathbf F = 0$ in (4.20), is the minimum of $\Omega + \sum_i m_if_i$ with
$f = u - Ts$ the Helmholtz free energy, because $(\partial f/\partial\rho)_T = p/\rho^2$.
`potential="internal"` (the default) reproduces the C++ construction of the
initial models; `potential="helmholtz"` gives a model with zero net force to
machine precision.
