"""
Material model: per-cell update coefficients.

This is the extension point for non-vacuum physics. Instead of baking
`dt/eps0` scalars into the kernels (as the course-project code did), the
solver reads per-cell coefficient arrays:

    Ez[c] = Ca[c]*Ez[c] + Cb[c]*(curl H)      E update
    H[c] -= Db[c]*(curl E)                    H updates

with the standard lossy-dielectric coefficients

    Ca = (1 - sigma_e*dt/(2*eps)) / (1 + sigma_e*dt/(2*eps))
    Cb = (dt/eps)                 / (1 + sigma_e*dt/(2*eps))
    Db = dt/mu

Vacuum is the special case Ca=1, Cb=dt/eps0, Db=dt/mu0. A PEC cell is
Ca=Cb=0 (Ez pinned to zero). Adding a new material therefore means
filling arrays here — the kernels do not change. Dispersive media
(Drude/Lorentz via ADE) will need extra state arrays and a new solver
subclass, which is why solvers are registry-pluggable.
"""

from dataclasses import dataclass, field

import numpy as np

EPS0 = 8.8541878128e-12
MU0 = 4.0e-7 * np.pi


@dataclass(frozen=True)
class LorentzPole:
    """One resonance: omega0 [rad/s], delta (half-linewidth damping,
    2jωδ convention) [rad/s], delta_eps (contribution to static eps)."""

    omega0: float
    delta: float
    delta_eps: float


@dataclass(frozen=True)
class LorentzMedium:
    """Dispersive medium eps(w) = eps_inf + sum_p deps_p*w_p^2 /
    (w_p^2 + 2jw*delta_p - w^2)  (Taflove 2e eq 9.4/9.71)."""

    eps_inf: float = 1.0
    poles: tuple = field(default_factory=tuple)   # tuple[LorentzPole]
    sigma_e: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "poles", tuple(self.poles))


class MaterialGrid:
    """Per-cell material properties on host; compiled to device coefficients."""

    def __init__(self, grid):
        self.grid = grid
        shape = grid.shape
        self.eps_r = np.ones(shape, dtype=np.float64)
        self.mu_r = np.ones(shape, dtype=np.float64)
        self.sigma_e = np.zeros(shape, dtype=np.float64)  # S/m
        self.pec = np.zeros(shape, dtype=bool)
        # Dispersive media: list of (mask, LorentzMedium). Cells covered
        # by a mask use the ADE update (tm2d_lorentz solver required).
        self.lorentz: list = []

    # ---- geometry helpers -------------------------------------------------

    def add_rect(self, i0, j0, i1, j1, *, eps_r=1.0, mu_r=1.0,
                 sigma_e=0.0, pec=False, lorentz: "LorentzMedium|None" = None):
        """Fill cells [i0:i1, j0:j1] with a material, PEC, or Lorentz medium."""
        sl = (slice(i0, i1), slice(j0, j1))
        if pec:
            self.pec[sl] = True
        elif lorentz is not None:
            mask = np.zeros(self.grid.shape, dtype=bool)
            mask[sl] = True
            self._add_lorentz(mask, lorentz)
        else:
            self.eps_r[sl] = eps_r
            self.mu_r[sl] = mu_r
            self.sigma_e[sl] = sigma_e
        return self

    def add_circle(self, ci, cj, radius, *, eps_r=1.0, mu_r=1.0,
                   sigma_e=0.0, pec=False, lorentz: "LorentzMedium|None" = None):
        ii, jj = np.ogrid[: self.grid.nx, : self.grid.ny]
        mask = (ii - ci) ** 2 + (jj - cj) ** 2 <= radius**2
        if pec:
            self.pec |= mask
        elif lorentz is not None:
            self._add_lorentz(mask, lorentz)
        else:
            self.eps_r[mask] = eps_r
            self.mu_r[mask] = mu_r
            self.sigma_e[mask] = sigma_e
        return self

    def _add_lorentz(self, mask, medium):
        self.lorentz.append((mask, medium))
        # eps_inf/sigma also recorded in the static arrays so that
        # diagnostics and the C2/C3 compilation see them.
        self.eps_r[mask] = medium.eps_inf
        self.sigma_e[mask] = medium.sigma_e

    @property
    def has_lorentz(self) -> bool:
        return len(self.lorentz) > 0

    @property
    def n_poles(self) -> int:
        return max((len(m.poles) for _, m in self.lorentz), default=0)

    def set_pec_mask(self, mask):
        """Overlay an arbitrary boolean PEC mask (e.g. painted in the UI)."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != self.grid.shape:
            raise ValueError(
                f"PEC mask shape {mask.shape} != grid {self.grid.shape}"
            )
        self.pec |= mask
        return self

    # ---- compilation ------------------------------------------------------

    def build_coefficients(self, dt):
        """Return (Ca, Cb, Db) as float32 host arrays for the given dt."""
        eps = self.eps_r * EPS0
        sig = self.sigma_e
        loss = sig * dt / (2.0 * eps)

        ca = (1.0 - loss) / (1.0 + loss)
        cb = (dt / eps) / (1.0 + loss)
        db = dt / (self.mu_r * MU0)

        # PEC: E-field pinned to zero forever.
        ca[self.pec] = 0.0
        cb[self.pec] = 0.0

        return (
            ca.astype(np.float32),
            cb.astype(np.float32),
            db.astype(np.float32),
        )

    def build_lorentz_coefficients(self, dt):
        """
        Per-cell ADE-Lorentz update coefficients (Taflove 2e §9.5.2,
        eqs 9.75-9.80). Returns (C1, C2, C3, alpha, xi, gamma, Db):

          Ez_new = C1*Ez_prev + C2*Ez + C3*(curl H − ½Σp[(1+αp)Jp + ξp·Jp_prev])
          Jp_new = αp*Jp + ξp*Jp_prev + γp*(Ez_new − Ez_prev)/(2dt)

        alpha/xi/gamma are (P, nx, ny); zero-filled outside Lorentz
        regions so J stays identically 0 there and the E-update reduces
        exactly to the standard lossy-dielectric form (C1=0, C2=Ca,
        C3=Cb with eps = eps_r*eps0).
        """
        shape = self.grid.shape
        P = max(self.n_poles, 1)
        alpha = np.zeros((P, *shape), dtype=np.float64)
        xi = np.zeros((P, *shape), dtype=np.float64)
        gamma = np.zeros((P, *shape), dtype=np.float64)

        for mask, med in self.lorentz:
            for p, pole in enumerate(med.poles):
                wdt = pole.omega0 * dt
                # Stability of the J recurrence (2e §9.5 examples run
                # ~60 steps/period; roots leave the unit circle as
                # omega0*dt -> 2).
                if wdt > 0.5:
                    raise ValueError(
                        f"Lorentz pole under-resolved: omega0*dt = {wdt:.3f} "
                        "> 0.5 — refine dx (which shrinks dt) or lower the "
                        "resonance frequency."
                    )
                den = 1.0 + pole.delta * dt
                alpha[p][mask] = (2.0 - wdt**2) / den
                xi[p][mask] = (pole.delta * dt - 1.0) / den
                gamma[p][mask] = EPS0 * pole.delta_eps * wdt**2 / den

        gamma_sum = gamma.sum(axis=0)
        eps_inf = self.eps_r * EPS0     # eps_r holds eps_inf in Lorentz cells
        sig = self.sigma_e
        D = 2.0 * eps_inf + gamma_sum / 2.0 + sig * dt
        c1 = (gamma_sum / 2.0) / D
        c2 = (2.0 * eps_inf - sig * dt) / D
        c3 = (2.0 * dt) / D

        c1[self.pec] = 0.0
        c2[self.pec] = 0.0
        c3[self.pec] = 0.0

        db = dt / (self.mu_r * MU0)
        f32 = lambda a: a.astype(np.float32)  # noqa: E731
        return f32(c1), f32(c2), f32(c3), f32(alpha), f32(xi), f32(gamma), f32(db)
