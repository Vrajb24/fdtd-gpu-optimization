"""
Preset material scenes, keyed by name. Used by the server/UI dropdown
and handy in scripts/tests. Every scene function takes the Grid and
returns a MaterialGrid; geometry scales with the grid size.
"""

import numpy as np

from .materials import LorentzMedium, LorentzPole, MaterialGrid


def empty(grid):
    """Vacuum everywhere."""
    return MaterialGrid(grid)


def dielectric_slab(grid):
    """eps_r = 4 slab across the right third of the domain."""
    nx, ny = grid.shape
    return MaterialGrid(grid).add_rect(
        int(nx * 0.60), int(ny * 0.08), int(nx * 0.75), int(ny * 0.92),
        eps_r=4.0,
    )


def pec_cylinder(grid):
    """Metal cylinder right of center."""
    nx, ny = grid.shape
    return MaterialGrid(grid).add_circle(
        int(nx * 0.62), int(ny * 0.50), max(6, nx // 12), pec=True
    )


def lossy_block(grid):
    """Conductive dielectric block (eps_r = 2.5, sigma = 1 S/m)."""
    nx, ny = grid.shape
    return MaterialGrid(grid).add_rect(
        int(nx * 0.55), int(ny * 0.30), int(nx * 0.80), int(ny * 0.70),
        eps_r=2.5, sigma_e=1.0,
    )


def lorentz_slab(grid):
    """
    Single-pole Lorentz slab (Siddharth's parameters: eps_inf = 1.5,
    delta_eps = 1.5, f0 = 20 GHz, delta = 0.1*omega0). Resonance is
    resolved on the default 1 mm grid: omega0*dt ≈ 0.29.
    """
    nx, ny = grid.shape
    omega0 = 2.0 * np.pi * 20.0e9
    medium = LorentzMedium(
        eps_inf=1.5,
        poles=(LorentzPole(omega0=omega0, delta=0.1 * omega0, delta_eps=1.5),),
    )
    return MaterialGrid(grid).add_rect(
        int(nx * 0.60), int(ny * 0.08), int(nx * 0.80), int(ny * 0.92),
        lorentz=medium,
    )


SCENES = {
    "empty": empty,
    "dielectric_slab": dielectric_slab,
    "pec_cylinder": pec_cylinder,
    "lossy_block": lossy_block,
    "lorentz_slab": lorentz_slab,
}


def build_scene(name, grid):
    try:
        return SCENES[name](grid)
    except KeyError:
        raise ValueError(
            f"Unknown scene {name!r}; available: {sorted(SCENES)}"
        ) from None
