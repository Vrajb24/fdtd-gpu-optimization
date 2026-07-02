"""
Boundary conditions.

PEC: the outer wall reflects everything (closed cavity). This is the
zero-cost default — the solvers simply never update edge cells.

CPML: convolutional perfectly-matched layer per Roden & Gedney 2000
(equivalently Taflove/Hagness 3rd ed. §7.9-7.11; the 2nd ed. covers the
common parts as eq 7.55 grading, eq 7.61 sigma_opt, §7.7.2 profile
placement — verified against it in docs/verification-taflove-2e.md).
Polynomial sigma/kappa grading, CFS alpha, recursive-convolution
coefficients b, c. The solver applies the psi updates only inside the
`thickness`-cell strips; interior cells pay only a kappa=1 division.

Keep non-dispersive dielectrics out of the PML strips (sigma_opt would
need a 1/sqrt(eps_eff) factor, 2e eq 7.78, not implemented). Lorentz
media MAY extend through the strips when the ADE solver is used — the
profiles here are eps0-normalized exactly as 2e §7.11 requires.
"""

from dataclasses import dataclass

import numpy as np

from .materials import EPS0, MU0

ETA0 = float(np.sqrt(MU0 / EPS0))


@dataclass(frozen=True)
class PEC:
    """Closed cavity — no absorbing layer."""

    thickness: int = 0


@dataclass(frozen=True)
class CPML:
    """CPML on all four walls. Defaults tuned per Taflove §7.11.1."""

    thickness: int = 10          # cells per side
    m: int = 3                   # polynomial order for sigma, kappa
    m_alpha: int = 1             # polynomial order for alpha
    kappa_max: float = 15.0
    alpha_max: float = 0.24
    sigma_scale: float = 0.75    # multiple of sigma_opt; 0.75 is the
                                 # measured optimum (2e Fig 7.10, p.324)

    def build_profiles(self, n, d, dt, *, half_shift):
        """
        1D profile arrays (kappa, b, c) of length `n` for one axis.

        half_shift=False -> integer locations (E components)
        half_shift=True  -> half-integer locations (H components)
        """
        npml = self.thickness
        # sigma_opt = 0.8(m+1)/(eta0*d), 2e eq 7.61
        sigma_max = self.sigma_scale * 0.8 * (self.m + 1) / (ETA0 * d)

        sigma = np.zeros(n, dtype=np.float64)
        kappa = np.ones(n, dtype=np.float64)
        alpha = np.zeros(n, dtype=np.float64)

        x = np.arange(n, dtype=np.float64) + (0.5 if half_shift else 0.0)

        # Normalized depth into the PML: 0 at the interface, 1 at the wall.
        depth_lo = np.clip((npml - x) / npml, 0.0, 1.0)
        depth_hi = np.clip((x - (n - 1 - npml)) / npml, 0.0, 1.0)
        depth = np.maximum(depth_lo, depth_hi)
        in_pml = depth > 0.0

        sigma[in_pml] = sigma_max * depth[in_pml] ** self.m
        kappa[in_pml] = 1.0 + (self.kappa_max - 1.0) * depth[in_pml] ** self.m
        # CFS alpha grades the opposite way: max at the interface.
        alpha[in_pml] = self.alpha_max * (1.0 - depth[in_pml]) ** self.m_alpha

        b = np.exp(-(sigma / kappa + alpha) * dt / EPS0)
        denom = sigma * kappa + kappa**2 * alpha
        c = np.zeros(n, dtype=np.float64)
        mask = denom > 0
        c[mask] = sigma[mask] * (b[mask] - 1.0) / denom[mask]

        return (
            kappa.astype(np.float32),
            b.astype(np.float32),
            c.astype(np.float32),
        )


def make_boundary(kind: str, **kwargs):
    kind = kind.lower()
    if kind == "pec":
        return PEC()
    if kind == "cpml":
        return CPML(**kwargs)
    raise ValueError(f"Unknown boundary kind: {kind!r}")
