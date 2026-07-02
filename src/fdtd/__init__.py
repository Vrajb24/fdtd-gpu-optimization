"""
fdtd — modular GPU-first FDTD electromagnetic simulator.

Quick start:

    from fdtd import Simulation, SimConfig

    sim = Simulation(SimConfig(nx=400, ny=400, boundary="cpml"))
    sim.run()
    steps, energy = sim.energy.values()
"""

from .backend import HAVE_GPU, device_info
from .boundaries import CPML, PEC
from .compat import IncompatibleConfigError, check_compatibility
from .grid import Grid
from .materials import LorentzMedium, LorentzPole, MaterialGrid
from .scenes import SCENES, build_scene
from .simulation import SimConfig, Simulation
from .solvers import available_solvers, create_solver, register_solver
from .sources import (
    ContinuousWave,
    DifferentiatedGaussian,
    GaussianPulse,
    ModulatedGaussian,
    Source,
    TFSFPlaneWave,
)

__version__ = "0.2.0"

__all__ = [
    "Simulation", "SimConfig", "Grid", "MaterialGrid",
    "LorentzMedium", "LorentzPole",
    "PEC", "CPML",
    "Source", "GaussianPulse", "DifferentiatedGaussian",
    "ModulatedGaussian", "ContinuousWave", "TFSFPlaneWave",
    "register_solver", "create_solver", "available_solvers",
    "check_compatibility", "IncompatibleConfigError",
    "SCENES", "build_scene",
    "HAVE_GPU", "device_info",
]
