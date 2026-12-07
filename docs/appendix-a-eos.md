# Appendix A — Semi-degenerate equation of state

*Thesis Appendix A. Code: `elpycode.eos.fermi`, `elpycode.eos.fermions`.*

Following Cox & Giuli ([Weiss et al. 2004](references.md#weiss2004)), the
electron number density, pressure and specific energy are written in terms of
$\eta = \mu/k_BT$ and $\beta = k_BT/m_ec^2$:

$$
n_{\rm ele} = \frac{8\pi\sqrt2}{h^3}m_e^3c^3\beta^{3/2}\left[F_{1/2}(\eta,\beta) + \beta F_{3/2}(\eta,\beta)\right],
\tag{A.1}
$$

$$
p_{\rm ele} = \frac{16\pi\sqrt2}{3h^3}m_e^4c^5\beta^{5/2}\left[F_{3/2}(\eta,\beta) + \tfrac12\beta F_{5/2}(\eta,\beta)\right],
\tag{A.2}
$$

$$
u_{\rm ele} = \frac{8\pi\sqrt2}{h^3}\frac{m_e^4c^5}{\rho}\beta^{5/2}\left[F_{3/2}(\eta,\beta) + \beta F_{5/2}(\eta,\beta)\right],
\tag{A.3}
$$

$$
F_k(\eta,\beta) = \int_0^\infty\frac{x^k(1 + 0.5\beta x)^{1/2}}{\exp(-\eta + x) + 1}\,dx .
\tag{A.4}
$$

## Evaluation of the Fermi-Dirac integrals

Expansions exist for large degeneracy ($\eta \gg 1$) and small degeneracy
($\eta \le 0$), both for arbitrary β; partial degeneracy requires numerical
integration.

### Large degeneracy, arbitrary β

For $\eta \gg 1$ the integrals have asymptotic expansions given by Sommerfeld's
lemma ([Chandrasekhar 1957](references.md#chandrasekhar1957)): if $\varphi(u)$ is
sufficiently regular and vanishes at $u = 0$, then, to terms of order
$e^{-u_0} = \Lambda^{-1}$,

$$
\int_0^\infty\frac{du}{(1/\Lambda)e^u + 1}\frac{d\varphi(u)}{du}
= \varphi(u_0) + 2\left[c_2\varphi''(u_0) + c_4\varphi^{(4)}(u_0) + \dots\right],
\qquad u_0 = \log\Lambda,
\tag{A.5}
$$

$$
c_\nu = 1 - \frac{1}{2^\nu} + \frac{1}{3^\nu} - \frac{1}{4^\nu} + \dots = (1 - 2^{1-\nu})\zeta(\nu),
\qquad c_2 = \frac{\pi^2}{12},\; c_4 = \frac{7\pi^4}{720},\; c_6 = \frac{31\pi^6}{30240}.
\tag{A.6}
$$

The proof splits the integral at $u_0$, extends the inner part to infinity
(an error of order $e^{-u_0}$), expands $\varphi'$ around $u_0$ — the odd terms
cancel — and integrates term by term with
$\int_0^\infty t^{\nu-1}(1 + e^{u_0t})^{-1}dt = (\nu - 1)!\,c_\nu/u_0^\nu$.

The expansions are expressed with $x = p_0/m_ec$, $p_0$ being the momentum where
the occupation number is 1/2, so that $1 + x^2 = (1 + \eta\beta)^2$ (A.17);
$x \ll 1$ is the non-relativistic and $x \gg 1$ the extremely relativistic
regime. Neglecting pairs,

$$
\begin{aligned}
n_{\rm ele} = \frac{8\pi m_e^3c^3}{3h^3}x^3\Bigg\{1 + 2\Bigg[&c_2\frac{1}{\eta^2}\frac{3(1 + 2x^2)(\sqrt{1 + x^2} - 1)^2}{x^4}
+ c_4\frac{1}{\eta^4}\frac{9(\sqrt{1 + x^2} - 1)^4}{x^8}\\
&+ c_6\frac{1}{\eta^6}\frac{45(7 + 6x^2)(\sqrt{1 + x^2} - 1)^6}{x^{12}} + \dots\Bigg]\Bigg\},
\end{aligned}
\tag{A.18}
$$

$$
\begin{aligned}
p_{\rm ele} = \frac{\pi m_e^4c^5}{3h^3}f(x)\Bigg\{1 + 2\Bigg[&c_2\frac{1}{\eta^2}\frac{24x\sqrt{1 + x^2}(\sqrt{1 + x^2} - 1)^2}{f(x)}\\
&+ c_4\frac{1}{\eta^4}\frac{24(2x^2 - 1)\sqrt{1 + x^2}(\sqrt{1 + x^2} - 1)^4}{x^3f(x)}\\
&- c_6\frac{1}{\eta^6}\frac{360\sqrt{1 + x^2}(\sqrt{1 + x^2} - 1)^6}{x^7f(x)} + \dots\Bigg]\Bigg\},
\end{aligned}
\tag{A.19}
$$

with Chandrasekhar's functions ([Chandrasekhar 1957](references.md#chandrasekhar1957), Ch. X)

$$
f(x) = x(2x^2 - 3)\sqrt{1 + x^2} + 3\sinh^{-1}x,
\qquad
g(x) = 8x^3(\sqrt{1 + x^2} - 1) - f(x)
\tag{A.21–A.22}
$$

(the expansion of $u_{\rm ele}$, Eq. A.20, has the same structure with $g(x)$).
For complete degeneracy ($\eta \to \infty$)

$$
n_{\rm ele} = \frac{8\pi m_e^3c^3}{3h^3}x^3,\qquad
p_{\rm ele} = \frac{\pi m_e^4c^5}{3h^3}f(x),\qquad
u_{\rm ele} = \frac{\pi m_e^4c^5}{3h^3}g(x),
\tag{A.23–A.25}
$$

$$
\frac{p_{\rm ele}}{n_{\rm ele}k_BT} = \frac{\eta}{8}\frac{f(x)}{x^3(\sqrt{1 + x^2} - 1)} =
\begin{cases}(2/5)\eta & x \to 0\ \text{(N.R.)}\\ (1/4)\eta & x \to \infty\ \text{(E.R.)}\end{cases},
\qquad
\frac{p_{\rm ele}}{u_{\rm ele}} = \frac{f(x)}{g(x)} =
\begin{cases}2/3 & \text{N.R.}\\ 1/3 & \text{E.R.}\end{cases}.
\tag{A.26}
$$

### Small degeneracy, arbitrary β

For $\eta \le 0$ the factor $(1 + e^{\eta - x})^{-1}$ in

$$
F_k(\eta,\beta) = e^\eta\int_0^\infty\frac{x^ke^{-x}(1 + 0.5\beta x)^{1/2}}{1 + e^{\eta - x}}\,dx
\tag{A.27}
$$

can be expanded in powers of $e^{\eta - x}$. With $\cosh\theta = 1 + \beta x$
(A.29) the terms become modified Bessel functions
$K_\nu(z) = \int_0^\infty e^{-z\cosh t}\cosh\nu t\,dt$ (A.31), and, neglecting pairs,

$$
n_{\rm ele} = \frac{8\pi m_e^3c^3}{h^3}\beta e^{\eta + 1/\beta}\sum_{r=0}^\infty(-1)^re^{r(\eta + 1/\beta)}\frac{1}{r + 1}K_2\!\left(\frac{r + 1}{\beta}\right),
\tag{A.33}
$$

$$
p_{\rm ele} = \frac{8\pi m_e^4c^5}{h^3}\beta^2e^{\eta + 1/\beta}\sum_{r=0}^\infty(-1)^re^{r(\eta + 1/\beta)}\frac{1}{(r + 1)^2}K_2\!\left(\frac{r + 1}{\beta}\right),
\tag{A.34}
$$

$$
u_{\rm ele} = \frac{8\pi m_e^4c^5}{h^3}\beta e^{\eta + 1/\beta}\sum_{r=0}^\infty(-1)^re^{r(\eta + 1/\beta)}
\left\{\frac{1}{r + 1}K_1\!\left(\frac{r + 1}{\beta}\right) + \left[\frac{3\beta}{(r + 1)^2} - \frac{1}{r + 1}\right]K_2\!\left(\frac{r + 1}{\beta}\right)\right\}.
\tag{A.35}
$$

Keeping only $r = 0$ gives the completely non-degenerate gas, for which
$p_{\rm ele} = n_ek_BT$ in any relativistic regime and

$$
u_{\rm ele} = p_e\left[\frac{K_1(1/\beta)}{\beta K_2(1/\beta)} + 3 - \frac1\beta\right].
\tag{A.38}
$$

### Arbitrary degeneracy: numerical quadrature

For arbitrary η the integrals are computed directly, with variable changes that
make the quadrature converge rapidly ([Press et al. 2007](references.md#press2007)):

* for $\eta \lesssim 15$, $x = \exp(t - e^{-t})$, which removes the singularity
  at $x = 0$ and the exponential decay at large $x$, followed by the trapezoidal
  rule;
* for $\eta > 15$ the integral is split into $[0, \eta]$ and $[\eta, \eta + 60]$
  (the contribution beyond $\eta + 60$ is negligible), each integrated with a
  double-exponential (tanh–sinh) rule whose nodes cluster at the Fermi edge.

The C++ code refined these rules adaptively for one point at a time. Elpycode uses
the same variable changes with fixed node sets (241 trapezoid nodes, 113
tanh–sinh nodes per interval), so a whole batch of $(\eta, \beta)$ is integrated
in one tensor operation with a relative accuracy of about $10^{-9}$
(`elpycode.eos.fermi.fermi_dirac`). The Fermi weight is evaluated as
$\sigma(\eta - x)$, the logistic function, which never overflows. $\eta$ follows
from charge neutrality (3.19) by a vectorized safeguarded Newton iteration, and
the derivatives of $p$, $u$ and $s$ with respect to ρ and T are obtained by
automatic differentiation (`Fermions.evaluate`).

## Helmholtz equation of state

Direct evaluation of the electron–positron gas is accurate and thermodynamically
consistent but too slow for hydrodynamics. Tables are fast but bring their own
difficulties: accurate interpolation, a grid dense enough to resolve the
thermodynamic variables, and interpolated values that satisfy the Maxwell
relations. Elpycode follows [Timmes & Swesty (2000)](references.md#timmes2000a) and
interpolates the Helmholtz free energy.

### Quintic Hermite interpolation

A quintic Hermite interpolant is piecewise defined by quintic polynomials fixed
by the values and the first and second derivatives at the ends of each interval.
On $[x_i, x_{i+1}]$, with $\tilde x = (x - x_i)/(x_{i+1} - x_i)$ (A.45) and the
basis functions

$$
\begin{aligned}
h_0(z) &= 1 - 10z^3 + 15z^4 - 6z^5,\\
h_1(z) &= z - 6z^3 + 8z^4 - 3z^5,\\
h_2(z) &= \tfrac12(z^2 - 3z^3 + 3z^4 - z^5),
\end{aligned}
\tag{A.41–A.43}
$$

the interpolant is

$$
\begin{aligned}
H_5(x) =\;& f_ih_0(\tilde x) + f_{i+1}h_0(1 - \tilde x)
+ f'_i\,\Delta x\,h_1(\tilde x) - f'_{i+1}\,\Delta x\,h_1(1 - \tilde x)\\
& + f''_i\,\Delta x^2\,h_2(\tilde x) + f''_{i+1}\,\Delta x^2\,h_2(1 - \tilde x),
\qquad \Delta x = x_{i+1} - x_i .
\end{aligned}
\tag{A.44}
$$

It reproduces the function and its first two derivatives exactly at the grid
points, and all of them vary continuously from one cell to the next. Its
derivatives follow from the derivatives of the basis functions.

### Biquintic interpolation

In two dimensions each term of (A.44) is interpolated again in the second
variable. With $\tilde x$, $\tilde y$ the cell coordinates (A.47), the biquintic
interpolant (A.46) is the sum over the four cell corners and over the nine
derivatives $\partial^{a+b}f/\partial x^a\partial y^b$ ($a, b = 0, 1, 2$),

$$
H_5(x, y) = \sum_{\rm corners}\;\sum_{a,b=0}^{2}
\frac{\partial^{a+b}f}{\partial x^a\partial y^b}\Big|_{\rm corner}\;
w^{(x)}_a(\tilde x)\,w^{(y)}_b(\tilde y),
$$

where $w_a$ is $\pm\Delta^a h_a(\tilde x)$ for the lower corner and
$\pm\Delta^a h_a(1 - \tilde x)$ for the upper one, with the signs of (A.44). In
Elpycode the 4 × 9 corner values of every point are gathered at once from a
`[3, 3, N_ρ, N_T]` tensor and contracted with the weights by a single `einsum`
(`InterpolatedFermions._interpolate`).

### Free-energy table

The table stores the free energy per unit mass $f(\rho Y_e, T)$ of the
electron–positron gas (computed for $Y_e = 1$) and its eight derivatives
$\partial_T f$, $\partial_\rho f$, $\partial^2_{\rho T}f$, $\partial^2_\rho f$,
$\partial^2_T f$, $\partial^3_{\rho\rho T}f$, $\partial^3_{\rho TT}f$,
$\partial^4_{\rho\rho TT}f$. The free energy is then biquintic, $p$, $s$ and
$u$ are biquartic, and their derivatives bicubic polynomials. Five of the
derivatives follow from $f = u - Ts$ (A.48) and

$$
df = -s\,dT + \frac{p}{\rho^2}d\rho ,
\tag{A.49}
$$

$$
\begin{aligned}
\frac{\partial f}{\partial T} &= -s, &
\frac{\partial f}{\partial\rho} &= \frac{p}{\rho^2}, &
\frac{\partial^2f}{\partial T^2} &= -\frac{\partial s}{\partial T},\\
\frac{\partial^2f}{\partial\rho^2} &= \frac{1}{\rho^2}\frac{\partial p}{\partial\rho} - \frac{2p}{\rho^3}, &
\frac{\partial^2f}{\partial T\partial\rho} &= \frac{1}{\rho^2}\frac{\partial p}{\partial T}. & &
\end{aligned}
\tag{A.50}
$$

The third and fourth derivatives are not given by thermodynamic identities. The
thesis computed them by centred finite differences with Richardson
extrapolation (A.51–A.53); in regions dominated by pair production their errors
let the second derivatives of the interpolant oscillate inside a cell.
**Elpycode now computes all nine derivatives exactly by automatic
differentiation**: η(ρ, T) is made differentiable by unrolling three Newton
steps from the converged root, which makes its derivatives exact up to seventh
order (`Fermions.free_energy_derivatives`, `scripts/make_pairs_table.py`). The
table distributed in `input/` is the original one; its limits are
$\log(\rho/\mu_e) \in [-6, 11]$ and $\log T \in [4, 11]$, 17 orders of magnitude
in density and 7 in temperature. Photons and ions are simple enough to be
computed analytically and are not tabulated.

## Thermodynamic quantities

From the interpolated free energy,

$$
\begin{aligned}
p &= \rho^2\frac{\partial f}{\partial\rho}, &
\frac{\partial p}{\partial T} &= \rho^2\frac{\partial^2f}{\partial\rho\partial T}, &
\frac{\partial p}{\partial\rho} &= \rho^2\frac{\partial^2f}{\partial\rho^2} + 2\rho\frac{\partial f}{\partial\rho},\\
s &= -\frac{\partial f}{\partial T}, &
\frac{\partial s}{\partial T} &= -\frac{\partial^2f}{\partial T^2}, &
\frac{\partial s}{\partial\rho} &= -\frac{\partial^2f}{\partial\rho\partial T},\\
u &= f + Ts, &
\frac{\partial u}{\partial T} &= T\frac{\partial s}{\partial T}, &
\frac{\partial u}{\partial\rho} &= \frac{\partial f}{\partial\rho} + T\frac{\partial s}{\partial\rho}.
\end{aligned}
\tag{A.54}
$$

With $Y_e$: $p = (\rho Y_e)^2 f_\rho$, $s = -Y_ef_T$, $u = Y_ef + Ts$, where the
derivatives are taken with respect to $\rho Y_e$.

### Thermodynamic consistency

As suggested by [Timmes & Arnett (1999)](references.md#timmes1999a), an equation
of state is thermodynamically consistent if

$$
p = \rho^2\frac{\partial u}{\partial\rho} + T\frac{\partial p}{\partial T},
\tag{A.55}
$$

$$
\frac{\partial u}{\partial T} = T\frac{\partial s}{\partial T},
\tag{A.56}
$$

$$
\frac{\partial s}{\partial\rho} = -\frac{1}{\rho^2}\frac{\partial p}{\partial T}
\tag{A.57}
$$

hold. Because every quantity derives from the same interpolated $f$, the
complete EoS of Elpycode (ions + photons + pairs, pure ¹²C) satisfies them to
machine precision. Maximum relative deviation for $10^{-4} \le \rho \le 10^{10}$
g cm⁻³ (computed by `docs/scripts/make_figures.py`):

--8<-- "figures/eos_consistency.md"

The direct (non-tabulated) pairs EoS satisfies the same relations to
$\lesssim 10^{-8}$, limited by the convergence of η (`tests/test_eos.py`).
