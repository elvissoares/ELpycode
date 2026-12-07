"""Elpycode: Lagrangian shell model of white dwarfs and Type Ia supernovae,
rewritten with PyTorch, NumPy and torchdiffeq.

Main classes::

    from elpycode import Star, EoS, NuclearNetwork, ThermalConductivity
"""
from . import constants
from .conductivity import ThermalConductivity
from .eos import EoS, Fermions, InterpolatedFermions
from .io import OutDynamics, read_initial_condition, write_initial_condition
from .star import Shells, Star
from .thermonuclear import NuclearNetwork
from .utils import DTYPE, set_device, tridiagonal_solve

__version__ = "2.0.0"

__all__ = ["Star", "Shells", "EoS", "Fermions", "InterpolatedFermions", "NuclearNetwork",
           "ThermalConductivity", "OutDynamics", "read_initial_condition",
           "write_initial_condition", "constants", "tridiagonal_solve", "set_device", "DTYPE"]
