"""Input/output in the formats of the C++ code (initial condition files and
the time-series files written by ``OutDynamics``)."""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from .utils import DTYPE


def read_initial_condition(filename: str):
    """Columns: M R Rdot T X_He X_C X_O X_Ne X_Mg X_Si X_Ni (two header lines)."""
    data = np.atleast_2d(np.loadtxt(filename, comments="#"))
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=DTYPE)
    return t(data[:, 0]), t(data[:, 1]), t(data[:, 2]), t(data[:, 3]), t(data[:, 4:11])


def write_initial_condition(star, filename: str) -> None:
    s = star.shell
    energy = float(star.gravitational_energy() + star.internal_energy())
    with open(filename, "w") as fh:
        fh.write("# M    R    Rdot     T      X_He     X_C    X_O    X_Ne    X_Mg    X_Si    X_Ni\n")
        fh.write(f"# Energy = {energy:.6g} ergs\n")
        cols = torch.cat([torch.stack([s.M, s.Rout, s.Rdot_out, s.T], -1), s.X], -1).numpy()
        for row in cols:
            fh.write(" ".join(f"{v:.6g}" for v in row) + "\n")


class OutDynamics:
    """Append one line per output time to the per-quantity files."""

    FILES = {
        "radius": ("radii of system", "Radius[i](cm)", lambda s: s.Rout),
        "velocity": ("radial velocity of each shell", "Velocity[i](cm/s)", lambda s: s.Rdot_out),
        "mass": ("mass of each shell", "Mass[i](g)", lambda s: s.M),
        "density": ("density of each shell", "Density[i](g/cm3)", lambda s: s.Rho),
        "temperature": ("temperature of each shell", "Temperature[i](K)", lambda s: s.T),
        "pressure": ("pressure of each shell", "Pressure [i](erg/cm3)", lambda s: s.P),
        "internalenergy": ("internal energy of each shell", "u [i](erg/g)", lambda s: s.u),
        "soundspeed": ("sound speed of each shell", "Sound Speed [i](cm/s)", lambda s: s.cs),
        "helium": ("helium abundance of each shell", "Abundance[i]( )", lambda s: s.X[:, 0]),
        "carbon": ("carbon abundance of each shell", "Abundance[i]( )", lambda s: s.X[:, 1]),
        "oxygen": ("oxygen abundance of each shell", "Abundance[i]( )", lambda s: s.X[:, 2]),
        "neon": ("neon abundance of each shell", "Abundance[i]( )", lambda s: s.X[:, 3]),
        "magnesium": ("magnesium abundance of each shell", "Abundance[i]( )", lambda s: s.X[:, 4]),
        "silicon": ("silicon abundance of each shell", "Abundance[i]( )", lambda s: s.X[:, 5]),
        "nickel": ("nickel abundance of each shell", "Abundance[i]( )", lambda s: s.X[:, 6]),
        "nuclearenergy": ("nuclear energy rate of each shell", "Eps[i](erg/g/s)", lambda s: s.Eps),
    }

    def __init__(self, star, path: str | None = None):
        self.star = star
        self.path = path or star.OutputFilePath
        os.makedirs(self.path, exist_ok=True)
        self.fh = {}
        for name, (what, col, _) in self.FILES.items():
            f = open(os.path.join(self.path, name + ".dat"), "w")
            f.write(f"# This file contains the {what} as a function of time\n# time(s)   {col}\n")
            self.fh[name] = f
        self.fh["energy"] = open(os.path.join(self.path, "energy.dat"), "w")
        self.fh["energy"].write("# time(s)  K  Vg  U  E_nuc  K+Vg+U (erg)\n")
        self.fh["luminosity"] = open(os.path.join(self.path, "luminosity.dat"), "w")
        self.fh["luminosity"].write("# time(s)  L(erg/s)\n")
        self.fh["centralinfo"] = open(os.path.join(self.path, "centralinfo.dat"), "w")
        self.fh["centralinfo"].write("# time(s)  log10(rho_c)  log10(T_c)\n")

    def all_variables(self, t: float) -> None:
        st = self.star
        s = st.shell
        for name, (_, _, get) in self.FILES.items():
            vals = get(s).detach().numpy()
            self.fh[name].write(f"{t}  " + "  ".join(f"{v:.8g}" for v in vals) + "\n")
        K = float(st.kinetic_energy())
        Vg = float(st.gravitational_energy())
        U = float(st.internal_energy())
        En = float(st.nuclear_energy())
        self.fh["energy"].write(f"{t}\t{K:.10e}\t{Vg:.10e}\t{U:.10e}\t{En:.10e}\t{K + Vg + U:.10e}\n")
        self.fh["centralinfo"].write(f"{t}\t{math.log10(float(s.Rho[0]))}\t{math.log10(float(s.T[0]))}\n")
        self.fh["luminosity"].write(f"{t}\t{float(st.Luminosity):.10e}\n")
        for f in self.fh.values():
            f.flush()

    AllVariables = all_variables

    def close(self):
        for f in self.fh.values():
            f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
