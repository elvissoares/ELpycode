"""Shell-geometry functions of the Lagrangian shell model (vectorized).

ksi = R_in / R_out of each shell.  Kinetic-energy matrix T, its time
derivative Q = -(1/2) dT/dt and the gravitational force terms f, g, as in
``stellar_structure_equations.hpp``.
"""
import torch


def ksi(Rout, Rin):
    return Rin / Rout


def ksidot(Rout, Rin, Rdot_out, Rdot_in):
    return (Rout * Rdot_in - Rin * Rdot_out) / Rout ** 2


def _den(k):
    return 1.0 + k + k * k


# gravitational energy
def f(k):
    return (2.0 + 4.0 * k + 6.0 * k ** 2 + 3.0 * k ** 3) / _den(k) ** 2


def g(k):
    return 5.0 * (1.0 + k) / _den(k)


# kinetic-energy matrix
def T_11(k, m):
    return 0.6 * k ** 3 * (5.0 + 6.0 * k + 3.0 * k ** 2 + k ** 3) * m / _den(k) ** 3


def T_12(k, m):
    return 0.9 * k ** 2 * (1.0 + 3.0 * k + k ** 2) * m / _den(k) ** 3


def T_22(k, m):
    return 0.6 * (1.0 + 3.0 * k + 6.0 * k ** 2 + 5.0 * k ** 3) * m / _den(k) ** 3


# Q = -(1/2) dT/dt
def Q_11(k, kdot, m):
    return -0.9 * k ** 2 * (5.0 + 8.0 * k + 2.0 * k ** 2) * kdot * m / _den(k) ** 4


def Q_12(k, kdot, m):
    return 0.9 * k * (-1.0 - 4.0 * k + 4.0 * k ** 3 + k ** 4) * kdot * m / _den(k) ** 4


def Q_22(k, kdot, m):
    return 0.9 * k ** 2 * (2.0 + 8.0 * k + 5.0 * k ** 2) * kdot * m / _den(k) ** 4


# force terms
def f_1(k):
    return 0.6 * (1.0 + 3.0 * k + 6.0 * k ** 2 + 5.0 * k ** 3) / _den(k) ** 3


def f_2(k):
    return 0.9 * k ** 4 * (1.0 + 3.0 * k + k ** 2) / _den(k) ** 3


def g_1(k):
    return 1.5 * (1.0 + 2.0 * k) / _den(k) ** 2


def g_2(k):
    return 1.5 * k ** 3 * (2.0 + k) / _den(k) ** 2


def assemble_tridiagonal(inner, outer, coupling):
    """Diagonal and off-diagonal of the N x N symmetric tridiagonal matrix
    built from per-shell 2x2 blocks (inner radius, outer radius) of every
    shell: d_j = outer_j + inner_{j+1}, s_j = coupling_{j+1} (s_{N-1} = 0)."""
    d = outer.clone()
    d[:-1] = d[:-1] + inner[1:]
    s = torch.zeros_like(outer)
    s[:-1] = coupling[1:]
    return d, s
