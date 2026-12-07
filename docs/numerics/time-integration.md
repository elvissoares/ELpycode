# Integration and time-stepping

*Thesis §4.6. Code: `Star.time_integration`, `Star.time_step`,
`NuclearNetwork.integrate`.*

## Operator splitting

A call `star.time_integration(t, dt, rtol, atol, id_dynamics=3)` advances the
star from $t$ to $t + \Delta t$ in two stages:

1. **Burning.** With ρ and T of every shell frozen, the iso7 network is
   integrated over $\Delta t$ (stiff Rosenbrock solver, one adaptive step per
   shell). The mean energy generation rate $\epsilon_i$ of each shell follows
   from Eq. (4.50).
2. **Hydrodynamics and heat.** The ODE system for $\{R_i, \dot R_i, T_i\}$
   (plus the delayed heat $[\dot Q]_i$ when τ > 0, see
   [Delayed thermalization](../delayed-thermalization.md)) is integrated over the
   same interval with the $\epsilon_i$ held constant.

`id_dynamics = 1` integrates only $\{R_i, \dot R_i\}$ (temperatures fixed) and
`id_dynamics = 2` only $\{T_i\}$ (structure fixed), as in the C++ code.

## The Runge–Kutta integrator

Runge–Kutta methods use several estimates of the derivative across a step to
build high-order approximations; the classical fourth-order method goes back to
[Kutta (1901)](../references.md#kutta1901). Embedded methods also estimate the
local truncation error and so allow an adaptive step size. The thesis used the
Fehlberg method RKF1(2) ([Fehlberg 1969](../references.md#fehlberg1969)): for
$dy/dt = f(t, y)$,

$$
k_1 = f(t_n, y_n),\quad
k_2 = f\!\left(t_n + \tfrac{\Delta t}{2}, y_n + \tfrac{\Delta t}{2}k_1\right),\quad
k_3 = f\!\left(t_n + \Delta t, y_n + \tfrac{\Delta t}{256}(k_1 + 255k_2)\right),
\tag{4.54–4.56}
$$

$$
y_{n+1} = y_n + \frac{\Delta t}{256}(k_1 + 255k_2),\qquad
y^*_{n+1} = y_n + \frac{\Delta t}{512}(k_1 + 510k_2 + k_3),
\tag{4.52–4.53}
$$

with the error estimate

$$
\varepsilon_{n+1} = |y_{n+1} - y^*_{n+1}| = \frac{\Delta t}{512}|k_1 - k_3| .
\tag{4.57}
$$

Elpycode integrates the hydrodynamic system with
[torchdiffeq](https://github.com/rtqichen/torchdiffeq). The default method is
the 5th-order Dormand–Prince scheme (`dopri5`); the RKF1(2) scheme of the thesis
is available as `Star(method="fehlberg2")`, and `"dopri8"`, `"bosh3"` or
`"adaptive_heun"` can also be selected. The step accepted at the end of a call
is kept in `star.dt_integrator` and used as the first step of the next call.
The absolute tolerance is scaled by the size of each kind of variable (surface
radius for $R_i$, the largest sound speed for $\dot R_i$, the largest
temperature for $T_i$), so that `atol` has the same meaning for all of them.

## Time-step criteria

For any integrator the time step must ensure both accuracy and stability.
`Star.time_step` returns the minimum of the following limits over all shells.

**Integrator criterion.** The step is accepted ($\varepsilon < {\rm tol}$) or
rejected and recomputed, and the error estimate gives the next step,

$$
\Delta t_{\rm new} = s\,\frac{\rm tol}{\varepsilon}\,\Delta t ,
\tag{4.58}
$$

with a safety factor $s < 1$ (inside torchdiffeq; Elpycode bounds the next
macro step by $10\,\Delta t_{\rm integrator}$).

**Courant–Friedrichs–Lewy criterion.** Information cannot cross a fluid element
faster than sound ([Courant, Friedrichs & Lewy 1928](../references.md#courant1928)):

$$
\Delta t_{\rm CFL} = \frac{\Delta R}{c_s}.
\tag{4.59–4.60}
$$

**Force criterion.** Based on the acceleration $a$ of the fluid element,

$$
\Delta t_F = \sqrt{\frac{\Delta R}{|a|}} .
\tag{4.61}
$$

**Conservative criteria.** For any quantity $y$ varying in time,

$$
\Delta t_y = \frac{y}{\dot y},
\tag{4.62}
$$

used for the radius ($R/\dot R$), the temperature ($T/\dot T$) and the nuclear
heating ($c_pT/\epsilon$). Elpycode also limits the step by the dynamical time
$(24\pi G\rho)^{-1/2} = 446\,\rho^{-1/2}$ s and by $\tau_{\rm NSE}$ (3.60).

**Global time step.** All shells advance in lockstep with

$$
\Delta t_i = \min(\Delta t_{\rm new}, \Delta t_{\rm CFL}, \Delta t_F, \Delta t_y),
\qquad
\Delta t_{\rm glob} = \beta\min_i\Delta t_i ,
\tag{4.63–4.64}
$$

with the tuning factor $\beta = 0.3$ for the full system (`id_dynamics = 3`)
and $0.25$ for the reduced systems.

| limit | code name | `id_dynamics` |
|---|---|---|
| $R/\lvert\dot R\rvert$ | `dtR` | 1, 3 |
| $\sqrt{\Delta R/\lvert a\rvert}$ | `dtacc` | 1, 3 |
| $446\rho^{-1/2}$ | `dtdyn` | 1, 3 |
| $\Delta R/c_s$ | `dtcv` | 1, 3 |
| $T/\lvert\dot T\rvert$ | `dtT` | 2, 3 |
| $c_pT/\lvert\epsilon\rvert$ | `dtexpl` | 2, 3 |
| $\tau_{\rm NSE}$ | `dtNSE` | 3 |

`Star(verbose=True)` prints these limits at every step.
