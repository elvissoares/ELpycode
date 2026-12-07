"""Lagrangian shell model of a white dwarf / SN Ia progenitor.

The ideas of the C++ classes are kept:

* :class:`Shells` holds the state of all shells.  It is a *structure of
  arrays* (one tensor per quantity) instead of the C++ array of ``Shells``
  structs, so that every operation over shells is a single vectorized torch
  call.  ``star.shell[j].T`` still works through :class:`ShellView`.
* :class:`Star` owns the EoS, the nuclear network and the conductivity, and
  provides the same methods (``update_interior``, energies, ``f_vector``,
  ``dRdotdt``, ``thermal_conduction_equation``, ``nuclear_reactions``,
  ``time_integration``, ``hydrostatic_equilibrium``, ``time_step``...).

Main algorithmic changes:

* tridiagonal solve of T a = Q v + F by parallel cyclic reduction;
* time integration with torchdiffeq (``dopri5`` by default), restarting from
  the last accepted step size as the C++ code did with ``hnext``;
* operator-split burning with the batched Rosenbrock integrator of
  :mod:`elpycode.thermonuclear`, which also remembers the step of every shell;
* hydrostatic equilibrium by a Newton method on the total energy with the
  exact tridiagonal Hessian obtained by autograd (3 Hessian-vector products
  with a 3-colouring), instead of Powell's derivative-free minimization.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import torch
import torchdiffeq

from . import constants as cst
from . import structure as st
from .conductivity import ThermalConductivity
from .eos import EoS
from .thermonuclear import NuclearNetwork
from .utils import DTYPE, symmetric_tridiagonal_matvec, tridiagonal_solve

try:  # torchdiffeq internals, used to recover the last step size
    from torchdiffeq._impl.odeint import SOLVERS as _SOLVERS, _check_inputs
except Exception:  # pragma: no cover
    _SOLVERS = None


# ---------------------------------------------------------------------------
# Shells
# ---------------------------------------------------------------------------
class Shells:
    """State of all shells (one tensor entry per shell).

    Primary variables: M, Rout, Rdot_out, T, X [N, 7], Xi [N, 7], Qd (delayed
    heat), Eps (nuclear energy rate), dUdt, dUXdt (composition term of the
    energy balance, used with ``Star.composition_energy``), Mdot.  The remaining attributes
    are recomputed by :meth:`Star.update_interior`."""

    PRIMARY = ("M", "Rout", "Rdot_out", "T", "Qd", "Eps", "dUdt", "dUXdt", "Mdot")
    DERIVED = ("Rin", "Rdot_in", "ksi", "ksidot", "Vol", "Voldot", "Rho", "Rhodot",
               "P", "u", "s", "cs", "Cv", "Cp", "dUdrho", "Q", "kappa", "L", "Vg", "U",
               "dRdt", "dRdotdt", "dTdt", "dQddt")

    def __init__(self, n: int):
        z = lambda: torch.zeros(n, dtype=DTYPE)
        for name in self.PRIMARY + self.DERIVED:
            setattr(self, name, z())
        self.X = torch.zeros(n, 7, dtype=DTYPE)
        self.Xi = torch.zeros(n, 7, dtype=DTYPE)

    def __len__(self):
        return self.M.numel()

    def __getitem__(self, j: int) -> "ShellView":
        return ShellView(self, j)


class ShellView:
    """Access to one shell, ``star.shell[j].T = 1e9`` as in the C++ code."""

    def __init__(self, shells: Shells, j: int):
        object.__setattr__(self, "_s", shells)
        object.__setattr__(self, "_j", j)

    def __getattr__(self, name):
        return getattr(self._s, name)[self._j]

    def __setattr__(self, name, value):
        getattr(self._s, name)[self._j] = torch.as_tensor(value, dtype=DTYPE)


def _log(verbose, *args):
    if verbose:
        print(*args, file=sys.stderr)


# ---------------------------------------------------------------------------
# Star
# ---------------------------------------------------------------------------
class Star:
    """White dwarf / supernova model made of N Lagrangian shells (thesis §4.1).

    Two ways to build a model:

    * ``Star(nshells, mass, density, temp, X)``: a sphere of uniform density
      and temperature with ``nshells`` shells of equal mass;
    * ``Star(initial_condition="input/CaseA-N116-onepeak.dat")``: the model
      of an initial-condition file (columns M, R, Rdot, T and the seven mass
      fractions per shell).

    The keyword arguments set the physics: ``id_eos`` (0 dust, 1 polytrope,
    2 ions + photons + pairs), ``gravity``, ``luminosity``, ``reactions``,
    ``art_viscosity``, ``tau`` (delayed thermalization time in seconds,
    Chapter 6), ``use_nse`` and ``composition_energy`` (see
    :meth:`nuclear_reactions`), ``coulomb`` (ion-ion Coulomb correction of the
    EoS, default on) and ``screening`` (``"thermo"`` by default, False as in
    the C++ code, see :class:`~elpycode.NuclearNetwork`), and ``method``, the torchdiffeq integrator
    (``"dopri5"``, ``"fehlberg2"`` = RKF1(2), ...).  They remain attributes
    that can be changed later.
    """

    OutputFilePath = "output/"

    def __init__(self, nshells: int | None = None, mass: float | None = None,
                 density: float | None = None, temp: float | None = None, X=None, *,
                 initial_condition: str | None = None,
                 id_eos: int = 2, gravity: bool = True, luminosity: bool = True,
                 reactions: bool = True, art_viscosity: bool = True, tau: float = 0.0,
                 use_nse: bool = False, composition_energy: bool = False,
                 coulomb: bool = True, screening: bool | str = "thermo",
                 method: str = "dopri5", verbose: bool = False):
        if (nshells is None) == (initial_condition is None):
            raise ValueError("Star: give either nshells, mass, density, temp (uniform model) "
                             "or initial_condition (file), not both")
        self.verbose = verbose
        self.method = method
        self.eos = EoS(id_eos, coulomb=coulomb)
        self.network = NuclearNetwork(screening=screening)
        self._cond = None
        self.reactions = reactions
        self.luminosity = luminosity
        self.art_viscosity = art_viscosity
        self.gravity = gravity
        self.use_nse = use_nse
        self.composition_energy = composition_energy
        self._in_nse = None
        self._dt_nonse = 0.0
        self.tau = float(tau)
        self.dt_integrator = 1.0e-3
        self.Luminosity = torch.zeros((), dtype=DTYPE)
        self._h_net = None

        if nshells is not None:
            self.Nshells = int(nshells)
            self.Mass = float(mass)
            self.Density = float(density)
            self.Temperature = float(temp)
            self.X = torch.as_tensor(X if X is not None else [0, .5, .5, 0, 0, 0, 0], dtype=DTYPE)
            self.shell = Shells(self.Nshells)
            self.distribute_mass()
            self.distribute_radius()
            self.distribute_temperature()
            self.distribute_abundance()
            self.initial_radial_velocity()
            self.copy_initial_abundance()
            self.update_interior()
            _log(verbose, "====== White Dwarf Star =======")
            _log(verbose, f"Star mass: {self.Mass / cst.M_Sun} M_Sun")
            _log(verbose, f"Number of shells: {self.Nshells}")
        else:
            self.read_initial_condition(initial_condition)
            self.copy_initial_abundance()
            self.update_interior()

    @property
    def cond(self) -> ThermalConductivity:
        if self._cond is None:
            self._cond = ThermalConductivity()
        return self._cond

    # ------------------------------------------------------------------
    # initial distributions
    # ------------------------------------------------------------------
    def set_mass(self, m):
        self.Mass = float(m)
        self.distribute_mass()

    def set_temperature(self, T):
        self.Temperature = float(T)
        self.distribute_temperature()

    def distribute_mass(self):
        self.shell.M[:] = self.Mass / self.Nshells

    def distribute_radius(self):
        """Shells of uniform density ``Density``."""
        self.shell.Rout = (self.shell.M.cumsum(0) / (cst.four_pi_o3 * self.Density)).pow(1.0 / 3.0)

    def distribute_temperature(self):
        self.shell.T[:] = self.Temperature

    def distribute_abundance(self):
        self.shell.X[:] = self.X

    def initial_radial_velocity(self):
        self.shell.Rdot_out[:] = 0.0

    def copy_initial_abundance(self):
        self.shell.Xi = self.shell.X.clone()

    # ------------------------------------------------------------------
    # interior structure
    # ------------------------------------------------------------------
    @staticmethod
    def _inner(v):
        return torch.cat([torch.zeros_like(v[:1]), v[:-1]])

    def update_interior(self):
        """Recompute every derived quantity of the shells from (R, Rdot, T, X):
        geometry, density (4.1), EoS, artificial viscosity (4.32), opacity
        (4.39) and luminosity (4.37)."""
        s = self.shell
        s.Rin = self._inner(s.Rout)
        s.Rdot_in = self._inner(s.Rdot_out)
        s.ksi = st.ksi(s.Rout, s.Rin)
        s.ksidot = st.ksidot(s.Rout, s.Rin, s.Rdot_out, s.Rdot_in)
        dR = s.Rout - s.Rin
        s.Vol = cst.four_pi_o3 * dR * (s.Rout ** 2 + s.Rout * s.Rin + s.Rin ** 2)
        if bool((s.Vol <= 0).any()):
            raise FloatingPointError("Star.update_interior: negative shell volume (shell crossing)")
        s.Voldot = cst.four_pi * (s.Rout ** 2 * s.Rdot_out - s.Rin ** 2 * s.Rdot_in)
        s.Rho = s.M / s.Vol
        s.Rhodot = -s.Rho * s.Voldot / s.Vol

        e = self.eos.evaluate(s.Rho, s.T, s.X)
        s.P, s.u, s.s, s.cs = e.P, e.u, e.s, e.cs
        s.Cv = s.M * e.cv.abs()
        s.Cp = s.M * e.cp.abs()
        s.dUdrho = s.M * e.dudrho

        if self.art_viscosity:
            self.calculate_artificial_viscosity()
        else:
            s.Q = torch.zeros_like(s.Rho)
        if self.luminosity:
            s.kappa = self.cond.opacity(s.Rho, s.T, s.X)
            self.calculate_luminosity()
        else:
            s.L = torch.zeros_like(s.Rho)

    def calculate_artificial_viscosity(self, alpha: float = 0.0, beta: float = 1.2):
        """Bulk viscosity of Monaghan (1983), only in compressing shells."""
        s = self.shell
        mu = (s.Rout - s.Rin) * s.Rhodot / s.Rho
        q = s.Rho * (alpha * s.cs * mu + beta * mu ** 2)
        s.Q = torch.where((s.Rhodot > 0) & (s.Rin > 0), q, torch.zeros_like(q))

    def calculate_luminosity(self):
        """Net conductive/radiative heat flow into every shell (L) and the
        surface luminosity (T = 0 outside the star)."""
        s = self.shell
        Tnext = torch.cat([s.T[1:], torch.zeros_like(s.T[:1])])
        flux = cst.four_pi * s.Rout ** 2 * (4 * cst.a * cst.c / 3.0) / (s.kappa * s.Rho) * s.T ** 3 \
            * (Tnext - s.T) / (s.Rout - s.Rin)
        s.L = flux - self._inner(flux)
        self.Luminosity = -flux[-1]

    # ------------------------------------------------------------------
    # energies
    # ------------------------------------------------------------------
    def _gravitational(self, M, Rout, ksi):
        Minner = self._inner(M.cumsum(0))
        return -cst.G * 0.3 * (M / Rout) * (st.f(ksi) * M + st.g(ksi) * Minner)

    def gravitational_energy(self):
        """Gravitational energy Omega, Eq. (4.16); fills ``shell.Vg``."""
        s = self.shell
        s.Vg = self._gravitational(s.M, s.Rout, s.ksi)
        return s.Vg.sum()

    def internal_energy(self):
        """Internal energy U = sum u_i m_i, Eq. (4.17); fills ``shell.U``."""
        s = self.shell
        s.U = s.u * s.M
        return s.U.sum()

    def nuclear_energy(self):
        """Nuclear energy released since the initial composition ``shell.Xi``."""
        s = self.shell
        return (s.M * self.network.energy_generated_integrated(s.X, s.Xi, 1.0)).sum()

    def kinetic_energy(self):
        """Kinetic energy K = (1/2) v^T Pi v, Eq. (4.13)."""
        Td, Ts = self.t_matrix()
        v = self.shell.Rdot_out
        return 0.5 * (v * symmetric_tridiagonal_matvec(Td, Ts, v)).sum()

    # C++ names
    Gravitational_Energy = gravitational_energy
    Internal_Energy = internal_energy
    Kinetic_Energy = kinetic_energy
    Nuclear_Energy = nuclear_energy
    Update_Interior = update_interior

    # ------------------------------------------------------------------
    # equations of motion
    # ------------------------------------------------------------------
    def t_matrix(self):
        """Diagonal and off-diagonal of the kinetic matrix Pi, Eq. (4.14)."""
        s = self.shell
        return st.assemble_tridiagonal(st.T_11(s.ksi, s.M), st.T_22(s.ksi, s.M), st.T_12(s.ksi, s.M))

    def q_matrix(self):
        """Diagonal and off-diagonal of Theta = -(1/2) dPi/dt, Eq. (4.19)."""
        s = self.shell
        return st.assemble_tridiagonal(st.Q_11(s.ksi, s.ksidot, s.M), st.Q_22(s.ksi, s.ksidot, s.M),
                                       st.Q_12(s.ksi, s.ksidot, s.M))

    def f_vector(self):
        """Generalized forces (pressure + viscosity + gravity) on every R_i,
        Eq. (4.20)."""
        s = self.shell
        nxt = lambda v: torch.cat([v[1:], torch.zeros_like(v[:1])])
        f = cst.four_pi * s.Rout ** 2 * ((s.P - nxt(s.P)) + (s.Q - nxt(s.Q)))
        if self.gravity:
            Minner = self._inner(s.M.cumsum(0))
            k, M = s.ksi, s.M
            own = st.f_1(k) * M ** 2 + st.g_1(k) * M * Minner
            out = nxt(st.f_2(k) * M ** 2 + st.g_2(k) * M * Minner)
            f = f - (cst.G / s.Rout ** 2) * (own + out)
        return f

    def dRdt(self):
        """dR_i/dt = Rdot_i."""
        self.shell.dRdt = self.shell.Rdot_out.clone()

    def dRdotdt(self):
        """Accelerations from Pi a = Theta v + F, Eq. (4.19) (tridiagonal solve)."""
        s = self.shell
        Td, Ts = self.t_matrix()
        Qd, Qs = self.q_matrix()
        aux = symmetric_tridiagonal_matvec(Qd, Qs, s.Rdot_out) + self.f_vector()
        lower = self._inner(Ts)
        s.dRdotdt = tridiagonal_solve(lower, Td, Ts, aux)

    def thermal_conduction_equation(self):
        """dT/dt from the energy balance, Eqs. (4.27)-(4.28); with tau > 0 the
        delayed heat [Qdot] replaces -q dV/dt + eps M (Chapter 6).

        ``dUXdt`` is zero unless ``composition_energy`` is on; then it is
        -M [u(rho, T, X_new) - u(rho, T, X_old)] / dt from the last burning
        step (see :meth:`nuclear_reactions`)."""
        s = self.shell
        if self.tau > 0.0:
            s.dTdt = (-s.dUdrho * s.Rhodot - s.P * s.Voldot + s.Qd + s.L + s.dUXdt) / s.Cv
        else:
            s.dTdt = (-s.dUdrho * s.Rhodot - s.P * s.Voldot - s.Q * s.Voldot + s.L
                      + s.Eps * s.M + s.dUdt + s.dUXdt) / s.Cv

    def dQddt(self):
        """Delayed heat d[Qdot]/dt = (Qdot - [Qdot]) / tau, Eq. (6.6)."""
        s = self.shell
        s.dQddt = (-s.Q * s.Voldot + s.Eps * s.M - s.Qd) / self.tau

    def single_step(self):
        """Update the interior and all time derivatives."""
        self.update_interior()
        self.dRdt()
        self.dRdotdt()
        self.thermal_conduction_equation()
        if self.tau > 0.0:
            self.dQddt()

    # ------------------------------------------------------------------
    # nuclear reactions (operator split)
    # ------------------------------------------------------------------
    def nuclear_reactions(self, dtnet: float, rtol: float = 1.0e-6, atol: float = 1.0e-8):
        """Burn every shell for dtnet at frozen (rho, T) and set ``shell.Eps``
        to the mean energy generation rate, Eq. (4.50).

        With ``use_nse = True`` the shells that reach NSE within a hydrodynamic
        step (tau_NSE <= max(dtnet, dt_hyd), dt_hyd being the step allowed by
        the hydrodynamic limits dtR, dtacc, dtdyn and dtcv of :meth:`time_step`)
        skip the network: their composition is the NSE
        composition at the temperature T* that conserves the specific
        thermal + nuclear energy at fixed density (see :meth:`nse_energy_conserving`).
        Their temperature is set to T* and their Eps to zero for the hydro
        step, since the released energy is already in u(rho, T*, X*).  This
        implicit coupling removes the operator-splitting oscillation of the
        explicit network-temperature coupling in hot NSE ash, and these shells
        no longer limit the time step through tau_NSE.  The C++ code
        (``use_nse = False``, the default) always integrates the network.

        With ``composition_energy = True`` the temperature equation also gets
        ``dUXdt = -M [u(rho, T, X_new) - u(rho, T, X_old)] / dtnet`` for the
        network shells, the change of the internal energy at fixed T caused
        by the change of composition (mostly of the number of ions).  Without
        it (the C++ scheme) burning C/O to Ni loses ~4% of the nuclear energy
        in the double-detonation model of Chapter 6.  NSE shells need no such
        term: T* already conserves u - b."""
        s = self.shell
        n = len(s)
        X_old = s.X.clone()
        h0 = self._h_net if self._h_net is not None and self._h_net.numel() == n else torch.full((n,), 1.0e-9, dtype=DTYPE)
        nse = torch.zeros(n, dtype=torch.bool)
        if self.use_nse:
            nse = self.network.nse_timescale(s.Rho, s.T) <= max(dtnet, self._dt_nonse)
        X_new, h = X_old.clone(), h0.clone()
        net = ~nse
        if bool(net.any()):
            X_new[net], h[net] = self.network.integrate(X_old[net], s.Rho[net], s.T[net], dtnet,
                                                        atol=atol, rtol=rtol, h0=h0[net])
        Tstar = None
        if bool(nse.any()):
            X_new[nse], Tstar = self.nse_energy_conserving(s.Rho[nse], s.T[nse], X_old[nse])
        self._h_net = h.clamp(max=dtnet)
        self._in_nse = nse
        s.X = X_new
        s.Eps = self.network.energy_generated_integrated(X_new, X_old, dtnet)
        if self.composition_energy:
            # u depends on X through the ion number (and Ye): at fixed T the burn
            # changes u by u(X_new) - u(X_old), which Eps M alone does not supply
            du = self.eos.evaluate(s.Rho, s.T, X_new).u - self.eos.evaluate(s.Rho, s.T, X_old).u
            s.dUXdt = torch.where(nse, torch.zeros_like(du), -s.M * du / dtnet)
        else:
            s.dUXdt = torch.zeros_like(s.Eps)
        if Tstar is not None:
            # the released energy is already in u(rho, T*, X*): set T = T* and do
            # not heat these shells again in the hydro step (the temperature
            # equation has no du/dX term, so heating with Eps at fixed X would
            # overshoot when the number of ions changes)
            s.T = torch.where(nse, torch.zeros_like(s.T).index_put((nse.nonzero(as_tuple=True)[0],), Tstar), s.T)
            s.Eps = torch.where(nse, torch.zeros_like(s.Eps), s.Eps)

    def nse_energy_conserving(self, rho: torch.Tensor, T: torch.Tensor, X: torch.Tensor,
                              n_iter: int = 50):
        """NSE composition X* = X_NSE(rho, T*) and temperature T* with
        u(rho, T*, X*) - b(X*) = u(rho, T, X) - b(X), b = N_A sum B_i X_i / A_i
        the specific nuclear binding energy.  Solved by bisection in T*, the
        left side increasing with T* (u grows and b(X_NSE) falls)."""
        A = torch.as_tensor(cst.A_ISO, dtype=DTYPE)
        B = torch.as_tensor(cst.B_ISO, dtype=DTYPE)
        b = lambda Y: cst.N_A * cst.keV2erg * (Y * B / A).sum(-1)
        target = self.eos.evaluate(rho, T, X).u - b(X)

        def g(Tt):
            Xs = self.network.nuclear_statistical_equilibrium(rho, Tt)
            return self.eos.evaluate(rho, Tt, Xs).u - b(Xs) - target, Xs

        lo, hi = 0.5 * T, 2.0 * T
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            pos = g(mid)[0] > 0
            hi = torch.where(pos, mid, hi)
            lo = torch.where(pos, lo, mid)
        Tstar = 0.5 * (lo + hi)
        return g(Tstar)[1], Tstar

    # ------------------------------------------------------------------
    # time integration
    # ------------------------------------------------------------------
    def _pack(self, id_dynamics):
        s = self.shell
        if id_dynamics == 1:
            return torch.cat([s.Rout, s.Rdot_out])
        if id_dynamics == 2:
            return s.T.clone()
        parts = [s.Rout, s.Rdot_out, s.T] + ([s.Qd] if self.tau > 0.0 else [])
        return torch.cat(parts)

    def _unpack(self, y, id_dynamics):
        s, n = self.shell, len(self.shell)
        if id_dynamics == 1:
            s.Rout, s.Rdot_out = y[:n].clone(), y[n:2 * n].clone()
        elif id_dynamics == 2:
            s.T = y.clone()
        else:
            s.Rout, s.Rdot_out, s.T = y[:n].clone(), y[n:2 * n].clone(), y[2 * n:3 * n].clone()
            if self.tau > 0.0:
                s.Qd = y[3 * n:4 * n].clone()

    def _derivatives(self, id_dynamics):
        s = self.shell
        self.update_interior()
        if id_dynamics == 1:
            self.dRdt()
            self.dRdotdt()
            return torch.cat([s.dRdt, s.dRdotdt])
        if id_dynamics == 2:
            self.thermal_conduction_equation()
            return s.dTdt
        self.dRdt()
        self.dRdotdt()
        self.thermal_conduction_equation()
        out = [s.dRdt, s.dRdotdt, s.dTdt]
        if self.tau > 0.0:
            self.dQddt()
            out.append(s.dQddt)
        return torch.cat(out)

    def _atol_vector(self, atol, id_dynamics):
        """Absolute tolerance scaled by the characteristic size of every
        variable (surface radius, maximum sound speed, maximum temperature,
        delayed heat), so that atol has the same meaning for R, Rdot, T and
        Qd.  With a plain scalar atol the velocities, which start at zero,
        would have to be resolved to atol cm/s."""
        s = self.shell
        n = len(s)
        one = torch.ones(n, dtype=DTYPE)
        sR = float(s.Rout.max()) * one
        sV = max(float(s.cs.max()), float(s.Rdot_out.abs().max()), 1.0) * one
        sT = float(s.T.max()) * one
        if id_dynamics == 1:
            scale = torch.cat([sR, sV])
        elif id_dynamics == 2:
            scale = sT
        else:
            scale = torch.cat([sR, sV, sT])
            if self.tau > 0.0:
                sQ = max(float(s.Qd.abs().max()), float((s.Eps * s.M).abs().max()) * self.tau, 1.0) * one
                scale = torch.cat([scale, sQ])
        return atol * scale

    def _odeint(self, func, y0, ti, tf, rtol, atol):
        t = torch.tensor([ti, tf], dtype=DTYPE)
        options = {"first_step": min(self.dt_integrator, tf - ti)} if self.method in ("dopri5", "dopri8", "bosh3",
                                                                        "fehlberg2", "adaptive_heun") else {}
        if _SOLVERS is not None:
            shapes, f, y, tt, rt, at, method, opts, _, _ = _check_inputs(func, y0, t, rtol, atol,
                                                                         self.method, options, None, _SOLVERS)
            solver = _SOLVERS[method](func=f, y0=y, rtol=rt, atol=at, **opts)
            sol = solver.integrate(tt)
            if hasattr(solver, "rk_state"):
                self.dt_integrator = float(solver.rk_state.dt)
            return sol[-1]
        return torchdiffeq.odeint(func, y0, t, rtol=rtol, atol=atol, method=self.method, options=options)[-1]

    def time_integration(self, ti: float, dt: float, rtol: float = 1.0e-4, atol: float = 1.0e-6,
                         id_dynamics: int = 3):
        """Advance the star from ti to ti + dt.

        id_dynamics = 1: hydrodynamics (R, Rdot); 2: thermal evolution (T);
        3: hydrodynamics + heat (+ delayed heat Qd if tau > 0) with
        operator-split nuclear burning.  Returns (t_new, dt_next)."""
        tf = ti + dt
        if id_dynamics == 3:
            self.update_interior()
            if self.reactions:
                self.nuclear_reactions(dt)

        def func(t, y):
            # an unphysical trial state (shell crossing, NaN) returns a huge
            # but finite derivative, so the adaptive step is rejected and shrunk
            self._unpack(y, id_dynamics)
            try:
                dy = self._derivatives(id_dynamics)
            except FloatingPointError:
                return torch.full_like(y, 1.0e200)
            return torch.where(torch.isfinite(dy), dy, torch.full_like(dy, 1.0e200))

        y0 = self._pack(id_dynamics)
        y1 = self._odeint(func, y0, ti, tf, rtol, self._atol_vector(atol, id_dynamics))
        self._unpack(y1, id_dynamics)
        self._derivatives(id_dynamics)     # state and derivatives at tf

        dt_new = min(10.0 * self.dt_integrator, self.time_step(id_dynamics))
        self.dt_integrator = min(self.dt_integrator, dt_new)
        _log(self.verbose, f"dt = {dt_new}  dt_integrator = {self.dt_integrator}")
        return tf, dt_new

    Time_Integration = time_integration

    def time_step(self, id_dynamics: int = 3) -> float:
        """Physical time-step limits of §4.6.2 (minimum over all shells):
        Eqs. (4.59)-(4.64)."""
        s = self.shell
        inf = torch.tensor(float("inf"), dtype=DTYPE)
        safe_div = lambda a, b: torch.where(b != 0, a / b.abs(), inf)
        dR = s.Rout - s.Rin
        dtdyn = (446.0 / torch.sqrt(s.Rho)).min()
        dtR = safe_div(s.Rout, s.Rdot_out).min()
        dtacc = torch.sqrt(safe_div(dR, s.dRdotdt)).min()
        if id_dynamics == 1:
            dtcv = (dR / (s.cs + dR * (s.Rhodot / s.Rho).abs())).min()
            lims = {"dtR": dtR, "dtacc": dtacc, "dtdyn": dtdyn, "dtcv": dtcv}
            fac = 0.25
        else:
            dtT = safe_div(s.T, s.dTdt).min()
            dtexpl = safe_div(s.Cp * s.T, s.Eps * s.M).min()
            if id_dynamics == 2:
                lims = {"dtT": dtT, "dtexpl": dtexpl}
                fac = 0.25
            else:
                dtcv = (dR / s.cs).min()
                fac = 0.3
                lims = {"dtR": dtR, "dtT": dtT, "dtacc": dtacc, "dtdyn": dtdyn,
                        "dtcv": dtcv, "dtexpl": dtexpl}
                tnse = self.network.nse_timescale(s.Rho, s.T)
                if self.use_nse:
                    # shells that equilibrate within a hydrodynamic step (sound
                    # crossing, acceleration, free fall) are treated in NSE by
                    # nuclear_reactions and do not limit dt; dtT and dtexpl are
                    # left out because the burning itself drives them
                    self._dt_nonse = fac * float(min(float(lims[k]) for k in ("dtR", "dtacc", "dtdyn", "dtcv")))
                    tnse = torch.where(tnse <= self._dt_nonse, inf, tnse)
                lims["dtNSE"] = tnse.min()
        _log(self.verbose, "  ".join(f"{k} = {float(v):.4g}" for k, v in lims.items()))
        return fac * float(min(float(v) for v in lims.values()))

    TimeStep = time_step

    # ------------------------------------------------------------------
    # hydrostatic equilibrium
    # ------------------------------------------------------------------
    def equilibrium_energy(self, R: torch.Tensor, potential: str = "internal") -> torch.Tensor:
        """Vg + sum M phi for outer radii R at fixed T and X (differentiable).

        potential='internal' (phi = u, as in the C++ code) or 'helmholtz'
        (phi = u - T s).  At fixed T only the Helmholtz choice makes the
        minimum satisfy the force balance F = 0 used by the dynamics."""
        s = self.shell
        Rin = self._inner(R)
        vol = cst.four_pi_o3 * (R - Rin) * (R ** 2 + R * Rin + Rin ** 2)
        rho = s.M / vol
        e = self.eos.evaluate(rho, s.T, s.X)
        phi = e.u if potential == "internal" else e.u - s.T * e.s
        return self._gravitational(s.M, R, Rin / R).sum() + (s.M * phi).sum()

    def _energy_hessian(self, R, potential):
        Rg = R.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            E = self.equilibrium_energy(Rg, potential)
            g, = torch.autograd.grad(E, Rg, create_graph=True)
            n = R.numel()
            idx = torch.arange(n)
            H3 = torch.stack([torch.autograd.grad(g, Rg, (idx % 3 == c).to(DTYPE), retain_graph=True)[0]
                              for c in range(3)])
        diag = H3[idx % 3, idx]
        sup = torch.zeros(n, dtype=DTYPE)
        sub = torch.zeros(n, dtype=DTYPE)
        if n > 1:
            sup[:-1] = H3[(idx[:-1] + 1) % 3, idx[:-1]]
            sub[1:] = H3[(idx[1:] - 1) % 3, idx[1:]]
        off = torch.zeros(n, dtype=DTYPE)
        off[:-1] = 0.5 * (sup[:-1] + sub[1:])
        return E.detach(), g.detach(), diag.detach(), off

    def hydrostatic_equilibrium(self, rtol: float = 1.0e-8, potential: str = "internal",
                                max_iter: int = 200):
        """Minimize the total energy over the shell radii at fixed T and X.

        Newton-Levenberg iterations with the exact tridiagonal Hessian.
        Returns the number of iterations."""
        R = self.shell.Rout.clone()
        lam = 0.0
        it = 0
        for it in range(1, max_iter + 1):
            E, g, d, off = self._energy_hessian(R, potential)
            dR = R - self._inner(R)
            while True:
                dd = d + lam * d.abs()
                step = tridiagonal_solve(self._inner(off), dd, off, -g)
                if bool(torch.isfinite(step).all()) and float((step * g).sum()) < 0:
                    break
                lam = max(1e-8, 10.0 * lam)
            # keep shells ordered: dR_new >= 0.2 dR
            ddR = step - self._inner(step)
            neg = ddR < 0
            amax = float((0.8 * dR[neg] / (-ddR[neg])).min()) if bool(neg.any()) else 1.0
            a = min(1.0, amax)
            gd = float((step * g).sum())
            accepted = False
            for _ in range(30):
                Rn = R + a * step
                En = self.equilibrium_energy(Rn, potential).detach()
                if float(En) <= float(E) + 1e-4 * a * gd + 1e-13 * abs(float(E)):
                    accepted = True
                    break
                a *= 0.5
            if not accepted:
                lam = max(1e-6, 10.0 * lam)
                continue
            R = Rn
            lam = lam / 3.0 if a == 1.0 else lam
            rel = float((a * step).abs().div(dR).max())
            _log(self.verbose, f"equilibrium it {it}: E = {float(En):.10e}  max|dR|/dR = {rel:.3e}")
            if rel < rtol:
                break
        self.shell.Rout = R
        self.update_interior()
        return it

    HydrostaticEquilibrium = hydrostatic_equilibrium

    # ------------------------------------------------------------------
    # input files
    # ------------------------------------------------------------------
    def read_initial_condition(self, filename: str):
        """Read an initial-condition file (M R Rdot T X_1..X_7 per shell)."""
        from .io import read_initial_condition
        M, R, V, T, X = read_initial_condition(filename)
        self.Nshells = M.numel()
        self.shell = Shells(self.Nshells)
        self.shell.M, self.shell.Rout, self.shell.Rdot_out, self.shell.T, self.shell.X = M, R, V, T, X
        self.Mass = float(M.sum())
        _log(self.verbose, f"Reading the initial condition file: {filename} ...done.")

    def write_initial_condition(self, filename: str):
        """Write the current model in the initial-condition format."""
        from .io import write_initial_condition
        write_initial_condition(self, filename)
