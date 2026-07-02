"""Yee grid geometry and CFL-limited time step."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    """2D uniform Yee grid. Arrays are indexed [i, j] = [x, y], C-order."""

    nx: int = 240
    ny: int = 240
    dx: float = 1.0e-3   # m
    dy: float = 1.0e-3   # m
    courant: float = 0.99

    C0 = 2.99792458e8

    @property
    def dt(self) -> float:
        """CFL-limited time step for the 2D FDTD scheme."""
        return self.courant / (
            self.C0 * np.sqrt(1.0 / self.dx**2 + 1.0 / self.dy**2)
        )

    @property
    def shape(self):
        return (self.nx, self.ny)

    def validate(self):
        if self.nx < 16 or self.ny < 16:
            raise ValueError("Grid must be at least 16x16 cells.")
        if not (0 < self.courant < 1):
            raise ValueError("Courant number must be in (0, 1).")
        return self
