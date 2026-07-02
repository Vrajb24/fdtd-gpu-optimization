"""
2D TM-mode FDTD solver (Ez, Hx, Hy on a Yee grid).

Two execution paths sharing identical physics:
  - GPU: raw CUDA kernels per step (kernels/tm2d.cu), launched with
    pre-cast arguments; nothing touches the host inside the step loop.
  - CPU: vectorized NumPy equivalent, kept index-for-index in sync with
    the kernels (it doubles as the reference implementation in tests).

The step is decomposed into overridable phases so algorithm variants
(tm2d_lorentz, tm2d_o4) subclass this and replace only what changes:

    advance(): [source.step_incident] -> _update_H -> [source.correct_H]
               -> _update_E -> [source.correct_E] -> _post_E

Hooked sources (TF/SF) plug into the bracketed callbacks; point sources
are injected inside the E-update itself.

Materials are per-cell Ca/Cb/Db coefficient arrays (materials.py); CPML
enters via 1D profile arrays and psi state (boundaries.py). npml == 0
degrades to a plain PEC cavity.
"""

import numpy as np

from ..backend import DTYPE, HAVE_GPU, asarray, xp
from ..boundaries import CPML, PEC
from . import register_solver
from .base import Solver

BLOCK = (16, 16)


@register_solver("tm2d")
class TM2DSolver(Solver):
    #: multiply the grid's CFL dt by this (subclasses may lower it)
    dt_factor = 1.0

    def __init__(self, grid, materials, source, boundary):
        super().__init__(grid, materials, source, boundary)
        grid.validate()
        nx, ny = grid.shape
        self.dt = grid.dt * self.dt_factor

        # ---- field + CPML state (device) --------------------------------
        self.Ez = xp.zeros((nx, ny), dtype=DTYPE)
        self.Hx = xp.zeros((nx, ny), dtype=DTYPE)
        self.Hy = xp.zeros((nx, ny), dtype=DTYPE)
        self.psi_Ezx = xp.zeros((nx, ny), dtype=DTYPE)
        self.psi_Ezy = xp.zeros((nx, ny), dtype=DTYPE)
        self.psi_Hxy = xp.zeros((nx, ny), dtype=DTYPE)
        self.psi_Hyx = xp.zeros((nx, ny), dtype=DTYPE)

        # ---- boundary profiles (device) ----------------------------------
        bnd = boundary if boundary is not None else PEC()
        self.npml = bnd.thickness if isinstance(bnd, CPML) else 0
        if self.npml > 0:
            ke_x, be_x, ce_x = bnd.build_profiles(nx, grid.dx, self.dt, half_shift=False)
            ke_y, be_y, ce_y = bnd.build_profiles(ny, grid.dy, self.dt, half_shift=False)
            kh_x, bh_x, ch_x = bnd.build_profiles(nx, grid.dx, self.dt, half_shift=True)
            kh_y, bh_y, ch_y = bnd.build_profiles(ny, grid.dy, self.dt, half_shift=True)
        else:
            ones_x, ones_y = np.ones(nx, DTYPE), np.ones(ny, DTYPE)
            zeros_x, zeros_y = np.zeros(nx, DTYPE), np.zeros(ny, DTYPE)
            ke_x = kh_x = ones_x
            ke_y = kh_y = ones_y
            be_x = ce_x = bh_x = ch_x = zeros_x
            be_y = ce_y = bh_y = ch_y = zeros_y
        self.kappa_ex, self.be_x, self.ce_x = map(asarray, (ke_x, be_x, ce_x))
        self.kappa_ey, self.be_y, self.ce_y = map(asarray, (ke_y, be_y, ce_y))
        self.kappa_hx, self.bh_x, self.ch_x = map(asarray, (kh_x, bh_x, ch_x))
        self.kappa_hy, self.bh_y, self.ch_y = map(asarray, (kh_y, bh_y, ch_y))

        # ---- material coefficients (device) ------------------------------
        self._build_material_coefficients()

        # ---- source -------------------------------------------------------
        self._hooked = source is not None and getattr(source, "is_hooked", False)
        if self._hooked:
            self.src_i, self.src_j = -1, -1
        else:
            self.src_i, self.src_j = (
                source.position(grid) if source else (-1, -1)
            )
        self.pulse = xp.zeros(1, dtype=DTYPE)
        self.pulse_len = 0

        # ---- GPU launch config / pre-cast args ----------------------------
        if HAVE_GPU:
            self._grid_launch = (
                (nx + BLOCK[0] - 1) // BLOCK[0],
                (ny + BLOCK[1] - 1) // BLOCK[1],
            )
            self._c = {
                "inv_dx": np.float32(1.0 / grid.dx),
                "inv_dy": np.float32(1.0 / grid.dy),
                "nx": np.int32(nx),
                "ny": np.int32(ny),
                "npml": np.int32(self.npml),
                "src_i": np.int32(self.src_i),
                "src_j": np.int32(self.src_j),
            }
            self._load_kernels()

        if self._hooked:
            self.source.bind(self)

    # ---- overridable pieces ---------------------------------------------

    def _build_material_coefficients(self):
        ca, cb, db = self.materials.build_coefficients(self.dt)
        self.Ca, self.Cb, self.Db = asarray(ca), asarray(cb), asarray(db)

    def _load_kernels(self):
        from ..kernels import get_kernel

        self._kH = get_kernel("tm2d", "update_H")
        self._kE = get_kernel("tm2d", "update_E")

    # ------------------------------------------------------------------ API

    @property
    def fields(self):
        return {"Ez": self.Ez, "Hx": self.Hx, "Hy": self.Hy}

    def set_duration(self, n_steps):
        """Precompute the source waveform for a run of n_steps."""
        if self.source is None:
            return
        if self._hooked:
            self.source.set_duration(self.dt, n_steps)
        else:
            wf = self.source.waveform(self.dt, n_steps)
            self.pulse = asarray(wf)
            self.pulse_len = len(wf)

    def advance(self, n_steps=1):
        hooked = self.source if self._hooked else None
        gpu = HAVE_GPU
        for _ in range(n_steps):
            n = self.step_index
            if hooked:
                hooked.step_incident(n)
            self._update_H_gpu() if gpu else self._update_H_cpu()
            if hooked:
                hooked.correct_H(self)
            self._update_E_gpu(n) if gpu else self._update_E_cpu(n)
            if hooked:
                hooked.correct_E(self)
            self._post_E(n)
            self.step_index += 1

    def _post_E(self, n):
        """Extra per-step work for subclasses (e.g. ADE J update)."""

    # ------------------------------------------------------------ GPU path

    def _update_H_gpu(self):
        c = self._c
        self._kH(
            self._grid_launch, BLOCK,
            (self.Ez, self.Hx, self.Hy, self.Db,
             self.psi_Hxy, self.psi_Hyx,
             self.bh_x, self.ch_x, self.bh_y, self.ch_y,
             self.kappa_hx, self.kappa_hy,
             c["inv_dx"], c["inv_dy"], c["nx"], c["ny"], c["npml"]),
        )

    def _update_E_gpu(self, n):
        c = self._c
        self._kE(
            self._grid_launch, BLOCK,
            (self.Ez, self.Hx, self.Hy, self.Ca, self.Cb,
             self.psi_Ezx, self.psi_Ezy,
             self.be_x, self.ce_x, self.be_y, self.ce_y,
             self.kappa_ex, self.kappa_ey,
             c["inv_dx"], c["inv_dy"], c["nx"], c["ny"], c["npml"],
             c["src_i"], c["src_j"],
             self.pulse, np.int32(n), np.int32(self.pulse_len)),
        )

    # ------------------------------------------------------------ CPU path

    def _update_H_cpu(self):
        nx, ny = self.grid.shape
        npml = self.npml
        inv_dx = 1.0 / self.grid.dx
        inv_dy = 1.0 / self.grid.dy
        Ez, Hx, Hy = self.Ez, self.Hx, self.Hy

        dEzy = Ez[:, 1:] - Ez[:, :-1]                       # (nx, ny-1)
        accx = dEzy / self.kappa_hy[np.newaxis, : ny - 1]
        if npml > 0:
            for sl in (slice(0, npml), slice(ny - 1 - npml, ny - 1)):
                self.psi_Hxy[:, sl] = (
                    self.bh_y[np.newaxis, sl] * self.psi_Hxy[:, sl]
                    + self.ch_y[np.newaxis, sl] * dEzy[:, sl]
                )
                accx[:, sl] += self.psi_Hxy[:, sl]
        Hx[:, : ny - 1] -= self.Db[:, : ny - 1] * inv_dy * accx

        dEzx = Ez[1:, :] - Ez[:-1, :]                       # (nx-1, ny)
        accy = dEzx / self.kappa_hx[: nx - 1, np.newaxis]
        if npml > 0:
            for sl in (slice(0, npml), slice(nx - 1 - npml, nx - 1)):
                self.psi_Hyx[sl, :] = (
                    self.bh_x[sl, np.newaxis] * self.psi_Hyx[sl, :]
                    + self.ch_x[sl, np.newaxis] * dEzx[sl, :]
                )
                accy[sl, :] += self.psi_Hyx[sl, :]
        Hy[: nx - 1, :] += self.Db[: nx - 1, :] * inv_dx * accy

    def _curl_H_cpu(self):
        """(curl H) on the interior incl. kappa stretching and psi terms.

        Shared by this solver and the ADE subclass. Returns the interior
        (nx-2, ny-2) array: (dHy/kx)/dx − (dHx/ky)/dy + psi_x/dx − psi_y/dy.
        """
        nx, ny = self.grid.shape
        npml = self.npml
        inv_dx = 1.0 / self.grid.dx
        inv_dy = 1.0 / self.grid.dy
        Hx, Hy = self.Hx, self.Hy
        I, J = slice(1, nx - 1), slice(1, ny - 1)

        dHy = Hy[1 : nx - 1, 1 : ny - 1] - Hy[0 : nx - 2, 1 : ny - 1]
        dHx = Hx[1 : nx - 1, 1 : ny - 1] - Hx[1 : nx - 1, 0 : ny - 2]
        curl = (
            dHy * inv_dx / self.kappa_ex[1 : nx - 1, np.newaxis]
            - dHx * inv_dy / self.kappa_ey[np.newaxis, 1 : ny - 1]
        )
        if npml > 0:
            for sl in (slice(1, npml), slice(nx - npml, nx - 1)):
                rows = slice(sl.start - 1, sl.stop - 1)     # dHy row offset
                self.psi_Ezx[sl, J] = (
                    self.be_x[sl, np.newaxis] * self.psi_Ezx[sl, J]
                    + self.ce_x[sl, np.newaxis] * dHy[rows, :]
                )
                curl[rows, :] += self.psi_Ezx[sl, J] * inv_dx
            for sl in (slice(1, npml), slice(ny - npml, ny - 1)):
                cols = slice(sl.start - 1, sl.stop - 1)     # dHx col offset
                self.psi_Ezy[I, sl] = (
                    self.be_y[np.newaxis, sl] * self.psi_Ezy[I, sl]
                    + self.ce_y[np.newaxis, sl] * dHx[:, cols]
                )
                curl[:, cols] -= self.psi_Ezy[I, sl] * inv_dy
        return curl

    def _update_E_cpu(self, n):
        nx, ny = self.grid.shape
        I, J = slice(1, nx - 1), slice(1, ny - 1)
        curl = self._curl_H_cpu()
        Ez = self.Ez
        Ez[I, J] = self.Ca[I, J] * Ez[I, J] + self.Cb[I, J] * curl

        if 0 < self.src_i < nx - 1 and 0 < self.src_j < ny - 1:
            if n < self.pulse_len:
                Ez[self.src_i, self.src_j] += self.pulse[n]
