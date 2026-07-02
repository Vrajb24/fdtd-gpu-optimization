"""
Diagnostics that respect the no-sync rule.

The course project's profiling showed the naive energy computation
(atomicAdd reduction + a device sync every step) cost more than the
physics itself. Lessons applied here:
  - sample every `interval` steps, not every step;
  - reductions stay on the device (0-d arrays), collected in a list;
  - a single device->host transfer happens only when values() is read.
"""

import numpy as np

from .backend import to_host, xp
from .materials import EPS0, MU0


class EnergyMonitor:
    """Total EM energy in the physical (non-PML) region."""

    def __init__(self, grid, materials, npml=0, interval=20):
        self.grid = grid
        self.interval = max(1, int(interval))
        p = max(npml, 1)
        self._region = (slice(p, grid.nx - p), slice(p, grid.ny - p))
        # eps/mu per cell for correct energy inside materials.
        from .backend import asarray

        self._eps = asarray(materials.eps_r[self._region] * EPS0)
        self._mu = asarray(materials.mu_r[self._region] * MU0)
        self._cell_area = grid.dx * grid.dy
        self._steps: list[int] = []
        self._values: list = []          # 0-d device arrays

    def maybe_sample(self, solver):
        if solver.step_index % self.interval != 0:
            return
        r = self._region
        e = xp.sum(
            0.5 * self._eps * solver.Ez[r] ** 2
            + 0.5 * self._mu * (solver.Hx[r] ** 2 + solver.Hy[r] ** 2)
        )
        self._steps.append(solver.step_index)
        self._values.append(e)

    def values(self):
        """(steps, energies[J]) as host arrays — syncs once, here."""
        if not self._values:
            return np.array([], dtype=int), np.array([], dtype=np.float64)
        stacked = xp.stack(self._values)
        return (
            np.asarray(self._steps),
            to_host(stacked).astype(np.float64) * self._cell_area,
        )


class FieldProbe:
    """Record one field component at a point every `interval` steps."""

    def __init__(self, ix, iy, field="Ez", interval=1):
        self.ix, self.iy = ix, iy
        self.field = field
        self.interval = max(1, int(interval))
        self._steps: list[int] = []
        self._values: list = []

    def maybe_sample(self, solver):
        if solver.step_index % self.interval != 0:
            return
        self._steps.append(solver.step_index)
        self._values.append(solver.fields[self.field][self.ix, self.iy])

    def values(self):
        if not self._values:
            return np.array([], dtype=int), np.array([], dtype=np.float64)
        stacked = xp.stack(self._values)
        return np.asarray(self._steps), to_host(stacked).astype(np.float64)
