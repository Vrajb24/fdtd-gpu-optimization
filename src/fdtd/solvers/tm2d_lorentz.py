"""
2D TM-mode FDTD with ADE Lorentz dispersive media (Taflove 2e §9.5.2).

Subclasses TM2DSolver: the H update, CPML machinery, and hooks are
inherited; only the E update changes (three time levels + polarization
currents) and a J recurrence is added per step.

State beyond the base solver (P = max pole count over media):
  Ez buffers x3 (rotated), J and J_prev (P planes each).
Non-dispersive cells have gamma = 0, so J stays 0 there and the update
reduces exactly to the standard lossy-dielectric form — this solver is
a strict superset of tm2d (at ~2.5x the memory traffic).
"""

import numpy as np

from ..backend import DTYPE, HAVE_GPU, asarray, xp
from . import register_solver
from .tm2d import BLOCK, TM2DSolver


@register_solver("tm2d_lorentz")
class TM2DLorentzSolver(TM2DSolver):
    def _build_material_coefficients(self):
        c1, c2, c3, alpha, xi, gamma, db = \
            self.materials.build_lorentz_coefficients(self.dt)
        self.C1, self.C2, self.C3 = asarray(c1), asarray(c2), asarray(c3)
        self.alpha, self.xi, self.gamma = \
            asarray(alpha), asarray(xi), asarray(gamma)
        self.Db = asarray(db)
        self.P = alpha.shape[0]

        nx, ny = self.grid.shape
        # Three-level Ez: self.Ez (current) is allocated by the base
        # __init__ before this hook runs; add the two extra levels.
        self.Ez_prev = xp.zeros((nx, ny), dtype=DTYPE)
        self._Ez_new = xp.zeros((nx, ny), dtype=DTYPE)
        self._Ez_nm1 = self.Ez_prev  # alias, rebound during rotation
        self.J = xp.zeros((self.P, nx, ny), dtype=DTYPE)
        self.J_prev = xp.zeros((self.P, nx, ny), dtype=DTYPE)
        self._inv_2dt = np.float32(1.0 / (2.0 * self.dt))

    def _load_kernels(self):
        from ..kernels import get_kernel

        self._kH = get_kernel("tm2d", "update_H")
        self._kE = get_kernel("tm2d_lorentz", "update_E_lorentz")
        self._kJ = get_kernel("tm2d_lorentz", "update_J")

    # ---- E update: three-level, buffer rotation ------------------------

    def _rotate(self):
        """After computing E^{n+1} into _Ez_new:
        Ez_prev <- E^n, Ez <- E^{n+1}; the old E^{n-1} buffer is kept
        readable as _Ez_nm1 for the J update, then becomes next step's
        scratch."""
        old_nm1 = self.Ez_prev
        self.Ez_prev = self.Ez
        self.Ez = self._Ez_new
        self._Ez_new = old_nm1
        self._Ez_nm1 = old_nm1

    def _update_E_gpu(self, n):
        c = self._c
        self._kE(
            self._grid_launch, BLOCK,
            (self.Ez, self.Ez_prev, self._Ez_new, self.Hx, self.Hy,
             self.C1, self.C2, self.C3,
             self.J, self.J_prev, self.alpha, self.xi,
             self.psi_Ezx, self.psi_Ezy,
             self.be_x, self.ce_x, self.be_y, self.ce_y,
             self.kappa_ex, self.kappa_ey,
             c["inv_dx"], c["inv_dy"], c["nx"], c["ny"], c["npml"],
             np.int32(self.P),
             c["src_i"], c["src_j"],
             self.pulse, np.int32(n), np.int32(self.pulse_len)),
        )
        self._rotate()

    def _update_E_cpu(self, n):
        nx, ny = self.grid.shape
        I, J = slice(1, nx - 1), slice(1, ny - 1)
        curl = self._curl_H_cpu()

        jsum = np.zeros_like(curl)
        for p in range(self.P):
            jsum += ((1.0 + self.alpha[p][I, J]) * self.J[p][I, J]
                     + self.xi[p][I, J] * self.J_prev[p][I, J])

        self._Ez_new[I, J] = (
            self.C1[I, J] * self.Ez_prev[I, J]
            + self.C2[I, J] * self.Ez[I, J]
            + self.C3[I, J] * (curl - 0.5 * jsum)
        )
        if 0 < self.src_i < nx - 1 and 0 < self.src_j < ny - 1:
            if n < self.pulse_len:
                self._Ez_new[self.src_i, self.src_j] += self.pulse[n]
        self._rotate()

    # ---- J recurrence (after any TF/SF correction of the new Ez) -------

    def _post_E(self, n):
        if HAVE_GPU:
            self._kJ(
                self._grid_launch, BLOCK,
                (self.Ez, self._Ez_nm1, self.J, self.J_prev,
                 self.alpha, self.xi, self.gamma,
                 self._inv_2dt,
                 self._c["nx"], self._c["ny"], np.int32(self.P)),
            )
        else:
            dE = (self.Ez - self._Ez_nm1) * float(self._inv_2dt)
            for p in range(self.P):
                self.J_prev[p] = (self.alpha[p] * self.J[p]
                                  + self.xi[p] * self.J_prev[p]
                                  + self.gamma[p] * dE)
        self.J, self.J_prev = self.J_prev, self.J
