"""
Fourth-order-in-space TM-mode solver (Taflove 2e §4.9.2).

Interior cells use the (9/8, -1/24) staggered stencil — anisotropy drops
from pi^2/(12*Nlam^2) to pi^4/(18*Nlam^4) (~34x at 20 cells/lambda). A
ring near the domain edge and the CPML strips falls back to the 2nd-order
stencil (the psi recursion is defined for 2nd-order differences).

Stability: dt limited to 6/7 of the Yee CFL bound (2e eq 4.77) — applied
via dt_factor.

Intended for homogeneous or smoothly-varying media. The compat layer
rejects PEC obstacles and dispersive media (the wide stencil reaches
across thin PEC sheets) and warns on heterogeneous dielectrics
(interfaces degrade accuracy to ~2nd order).
"""

import numpy as np

from ..backend import HAVE_GPU
from . import register_solver
from .tm2d import BLOCK, TM2DSolver

C4A, C4B = 9.0 / 8.0, 1.0 / 24.0


@register_solver("tm2d_o4")
class TM2DO4Solver(TM2DSolver):
    dt_factor = 6.0 / 7.0

    def __init__(self, grid, materials, source, boundary):
        super().__init__(grid, materials, source, boundary)
        self.margin = max(2, self.npml + 2)
        if HAVE_GPU:
            self._c["margin"] = np.int32(self.margin)

    def _load_kernels(self):
        from ..kernels import get_kernel

        self._kH = get_kernel("tm2d_o4", "update_H4")
        self._kE = get_kernel("tm2d_o4", "update_E4")

    # ------------------------------------------------------------ GPU path

    def _update_H_gpu(self):
        c = self._c
        self._kH(
            self._grid_launch, BLOCK,
            (self.Ez, self.Hx, self.Hy, self.Db,
             self.psi_Hxy, self.psi_Hyx,
             self.bh_x, self.ch_x, self.bh_y, self.ch_y,
             self.kappa_hx, self.kappa_hy,
             c["inv_dx"], c["inv_dy"], c["nx"], c["ny"], c["npml"],
             c["margin"]),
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
             c["margin"],
             c["src_i"], c["src_j"],
             self.pulse, np.int32(n), np.int32(self.pulse_len)),
        )

    # ------------------------------------------------------------ CPU path
    # Mirrors the kernel conditions exactly: 2nd-order everywhere first
    # (incl. kappa/psi), then the o4 window is overwritten with the
    # wide-stencil derivative.

    def _update_H_cpu(self):
        nx, ny = self.grid.shape
        m = self.margin
        npml = self.npml
        inv_dx = 1.0 / self.grid.dx
        inv_dy = 1.0 / self.grid.dy
        Ez, Hx, Hy = self.Ez, self.Hx, self.Hy

        dEzy = Ez[:, 1:] - Ez[:, :-1]
        accx = dEzy / self.kappa_hy[np.newaxis, : ny - 1]
        if npml > 0:
            for sl in (slice(0, npml), slice(ny - 1 - npml, ny - 1)):
                self.psi_Hxy[:, sl] = (
                    self.bh_y[np.newaxis, sl] * self.psi_Hxy[:, sl]
                    + self.ch_y[np.newaxis, sl] * dEzy[:, sl]
                )
                accx[:, sl] += self.psi_Hxy[:, sl]
        # o4 window: j in [m, ny-1-m)
        jw = slice(m, ny - 1 - m)
        accx[:, jw] = (
            C4A * (Ez[:, m + 1 : ny - m] - Ez[:, m : ny - 1 - m])
            - C4B * (Ez[:, m + 2 : ny - m + 1] - Ez[:, m - 1 : ny - 2 - m])
        )
        Hx[:, : ny - 1] -= self.Db[:, : ny - 1] * inv_dy * accx

        dEzx = Ez[1:, :] - Ez[:-1, :]
        accy = dEzx / self.kappa_hx[: nx - 1, np.newaxis]
        if npml > 0:
            for sl in (slice(0, npml), slice(nx - 1 - npml, nx - 1)):
                self.psi_Hyx[sl, :] = (
                    self.bh_x[sl, np.newaxis] * self.psi_Hyx[sl, :]
                    + self.ch_x[sl, np.newaxis] * dEzx[sl, :]
                )
                accy[sl, :] += self.psi_Hyx[sl, :]
        iw = slice(m, nx - 1 - m)
        accy[iw, :] = (
            C4A * (Ez[m + 1 : nx - m, :] - Ez[m : nx - 1 - m, :])
            - C4B * (Ez[m + 2 : nx - m + 1, :] - Ez[m - 1 : nx - 2 - m, :])
        )
        Hy[: nx - 1, :] += self.Db[: nx - 1, :] * inv_dx * accy

    def _update_E_cpu(self, n):
        nx, ny = self.grid.shape
        m = self.margin
        inv_dx = 1.0 / self.grid.dx
        inv_dy = 1.0 / self.grid.dy
        Hx, Hy, Ez = self.Hx, self.Hy, self.Ez
        I, J = slice(1, nx - 1), slice(1, ny - 1)

        # 2nd-order + kappa/psi everywhere (interior coords: row r = i-1).
        curl = self._curl_H_cpu()

        # o4 window for the d/dx(Hy) term: grid i in [m+1, nx-1-m).
        gi = slice(m + 1, nx - 1 - m)          # grid rows
        ri = slice(m, nx - 2 - m)              # same rows in curl coords
        d4x = (
            C4A * (Hy[gi, J] - Hy[m : nx - 2 - m, J])
            - C4B * (Hy[m + 2 : nx - m, J] - Hy[m - 1 : nx - 3 - m, J])
        ) * inv_dx
        # replace the 2nd-order x-term in the window: recompute it there
        d2x = (Hy[gi, J] - Hy[m : nx - 2 - m, J]) * inv_dx
        curl[ri, :] += d4x - d2x

        gj = slice(m + 1, ny - 1 - m)
        rj = slice(m, ny - 2 - m)
        d4y = (
            C4A * (Hx[I, gj] - Hx[I, m : ny - 2 - m])
            - C4B * (Hx[I, m + 2 : ny - m] - Hx[I, m - 1 : ny - 3 - m])
        ) * inv_dy
        d2y = (Hx[I, gj] - Hx[I, m : ny - 2 - m]) * inv_dy
        curl[:, rj] -= d4y - d2y

        Ez[I, J] = self.Ca[I, J] * Ez[I, J] + self.Cb[I, J] * curl
        if 0 < self.src_i < nx - 1 and 0 < self.src_j < ny - 1:
            if n < self.pulse_len:
                Ez[self.src_i, self.src_j] += self.pulse[n]
