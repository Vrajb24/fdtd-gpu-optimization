"""
Excitation sources.

Point sources are *soft* (additive: Ez += s[n]) so they stay transparent
to waves passing through — required next to absorbing boundaries and
endorsed by Taflove 2e §5.2/§5.4 (hard sources retro-reflect).

TFSFPlaneWave is a hooked source: instead of a point injection it applies
the total-field/scattered-field consistency corrections (Taflove 2e
§5.6-5.7, eqs 5.37/5.39) around a rectangle, fed by a numerical-
dispersion-matched 1D incident grid (eq 5.45) with a Mur-terminated far
end. All its per-step work is backend-agnostic xp array ops (device-side
under CuPy).

Defaults follow the Ch.4/Ch.5 verification (docs/verification-taflove-2e.md):
pulse widths keep spectral content above ~20 cells/wavelength.
"""

from dataclasses import dataclass, field

import numpy as np

from .backend import DTYPE, asarray, xp
from .materials import EPS0, MU0


@dataclass
class Source:
    """Base class. Position in cell indices; None centers on the grid."""

    ix: int | None = None
    iy: int | None = None
    amplitude: float = 1.0

    #: hooked sources inject via solver callbacks instead of a point add
    is_hooked = False

    def position(self, grid):
        return (
            self.ix if self.ix is not None else grid.nx // 2,
            self.iy if self.iy is not None else grid.ny // 2,
        )

    def waveform(self, dt, n_steps) -> np.ndarray:
        raise NotImplementedError


@dataclass
class GaussianPulse(Source):
    """exp(-((t-t0)/tw)^2). Nonzero DC: deposits a static residue at the
    injection point (Taflove 2e Fig 5.5) — prefer DifferentiatedGaussian
    or ModulatedGaussian with CPML."""

    t0_steps: float = 56.0     # 4·width (clean turn-on, §5.2)
    width_steps: float = 14.0  # e^-1 spectral point at ~26 cells/lambda

    def waveform(self, dt, n_steps):
        t = np.arange(n_steps) * dt
        t0, tw = self.t0_steps * dt, self.width_steps * dt
        return (self.amplitude * np.exp(-(((t - t0) / tw) ** 2))).astype(
            np.float32
        )


@dataclass
class DifferentiatedGaussian(Source):
    """Zero-DC pulse; center frequency tied to 1/width."""

    t0_steps: float = 56.0
    width_steps: float = 14.0

    def waveform(self, dt, n_steps):
        t = np.arange(n_steps) * dt
        t0, tw = self.t0_steps * dt, self.width_steps * dt
        arg = (t - t0) / tw
        return (self.amplitude * -2.0 * arg * np.exp(-(arg**2))).astype(
            np.float32
        )


@dataclass
class ModulatedGaussian(Source):
    """Sine-modulated Gaussian (Taflove 2e eq 5.3): zero-DC bandpass pulse
    with independent center frequency and bandwidth control."""

    frequency: float = 15.0e9   # Hz (20 cells/lambda on the 1 mm grid)
    width_steps: float = 40.0
    t0_steps: float | None = None  # default 4·width

    def waveform(self, dt, n_steps):
        t = np.arange(n_steps) * dt
        tw = self.width_steps * dt
        t0 = (self.t0_steps if self.t0_steps is not None
              else 4.0 * self.width_steps) * dt
        env = np.exp(-(((t - t0) / tw) ** 2))
        return (self.amplitude * env
                * np.sin(2.0 * np.pi * self.frequency * (t - t0))
                ).astype(np.float32)


@dataclass
class ContinuousWave(Source):
    """Sinusoid with a smooth ramp-on (abrupt turn-on injects poorly
    resolved high frequencies, §5.4.2)."""

    frequency: float = 15.0e9  # Hz — 20 cells/lambda on the default grid
    ramp_steps: float = 60.0

    def waveform(self, dt, n_steps):
        t = np.arange(n_steps) * dt
        ramp = 1.0 - np.exp(-((np.arange(n_steps) / self.ramp_steps) ** 2))
        return (
            self.amplitude * ramp * np.sin(2.0 * np.pi * self.frequency * t)
        ).astype(np.float32)


# ======================================================================
#                 TF/SF plane-wave source (hooked)
# ======================================================================

def numerical_phase_velocity(courant, n_lambda, phi, c0):
    """
    Numerical phase velocity of the 2D Yee grid at angle phi (rad),
    from the discrete dispersion relation (Taflove 2e eq 4.14b) solved
    by Newton iteration. Returns v_p in m/s (units of c0).
    """
    S = courant / np.sqrt(2.0)          # cΔt/Δ on a square grid
    A = np.cos(phi) / 2.0
    B = np.sin(phi) / 2.0
    C = (np.sin(np.pi * S / n_lambda) / S) ** 2
    k = 2.0 * np.pi / n_lambda          # initial guess: ideal k·Δ
    for _ in range(12):
        f = np.sin(A * k) ** 2 + np.sin(B * k) ** 2 - C
        df = A * np.sin(2 * A * k) + B * np.sin(2 * B * k)
        if abs(df) < 1e-14:
            break
        k -= f / df
    # v_p = ω/k with ω = 2πc0/(Nλ·Δ) and k in 1/Δ units
    return (2.0 * np.pi / n_lambda) / k * c0


@dataclass
class TFSFPlaneWave(Source):
    """
    Plane wave injected through a TF/SF rectangle (Taflove 2e §5.7).

    angle_deg: propagation direction from +x toward +y.
    inset: rectangle inset from the domain edge in cells (must clear the
           PML strips); None -> npml + 8.
    waveform_type/waveform_params: any point-source class above supplies
           the incident time function g(t).
    n_lambda: cells per wavelength at the design frequency used for the
           dispersion matching (defaults from the waveform's frequency
           if it has one, else 20).
    """

    angle_deg: float = 0.0
    inset: int | None = None
    waveform_type: str = "modulated"
    waveform_params: dict = field(default_factory=dict)
    n_lambda: float | None = None

    is_hooked = True

    # ---- setup --------------------------------------------------------

    def bind(self, solver):
        """Allocate the 1D incident grid and precompute face lookups."""
        grid, dt = solver.grid, solver.dt
        if abs(grid.dx - grid.dy) > 1e-15:
            raise ValueError("TFSFPlaneWave requires dx == dy.")
        delta = grid.dx
        npml = solver.npml
        inset = self.inset if self.inset is not None else npml + 8
        i0, i1 = inset, grid.nx - 1 - inset
        j0, j1 = inset, grid.ny - 1 - inset
        if i1 - i0 < 8 or j1 - j0 < 8:
            raise ValueError("TFSF rectangle too small — reduce inset.")
        self.rect = (i0, i1, j0, j1)

        phi = np.deg2rad(self.angle_deg)
        kx, ky = np.cos(phi), np.sin(phi)

        # Origin corner: first touched by the wavefront (eq 5.43).
        iO = i0 if kx >= 0 else i1
        jO = j0 if ky >= 0 else j1

        # Inner waveform generator.
        src_cls = SOURCE_TYPES[self.waveform_type]
        self._inner = src_cls(amplitude=self.amplitude,
                              **self.waveform_params)

        # Design frequency for dispersion matching.
        n_lam = self.n_lambda
        if n_lam is None:
            f0 = getattr(self._inner, "frequency", None)
            c0 = grid.C0
            n_lam = (c0 / f0) / delta if f0 else 20.0
        vp0 = numerical_phase_velocity(grid.courant, n_lam, 0.0, grid.C0)
        vpp = numerical_phase_velocity(grid.courant, n_lam, phi, grid.C0)
        match = vp0 / vpp  # ≤ 1: speeds the 1D grid up to the oblique v_p

        # 1D incident grid (Einc at m, H_line at m+1/2; +m-travelling
        # wave has H_line = +Einc/η with these signs).
        self.m0 = 2
        diag = int(np.ceil(abs(kx) * (i1 - i0) + abs(ky) * (j1 - j0)))
        L = self.m0 + diag + 24
        self.Einc = xp.zeros(L, dtype=DTYPE)
        self.Hlin = xp.zeros(L, dtype=DTYPE)
        self._ce = DTYPE(dt / (EPS0 * match * delta))
        self._ch = DTYPE(dt / (MU0 * match * delta))
        self._mur = DTYPE((vpp * dt - delta) / (vpp * dt + delta))

        # Correction coefficients (contour sits in vacuum by contract —
        # enforced by the compatibility checker).
        self._cE = DTYPE(dt / (EPS0 * delta))
        self._cH = DTYPE(dt / (MU0 * delta))
        self._sin, self._cos = DTYPE(np.sin(phi)), DTYPE(np.cos(phi))

        # Precompute interpolation lookups for each face (eq 5.41/5.46).
        ii = np.arange(i0, i1 + 1, dtype=np.float64)
        jj = np.arange(j0, j1 + 1, dtype=np.float64)

        def e_lookup(d):
            m = np.floor(d).astype(np.int64)
            w = (d - m).astype(np.float32)
            return asarray(self.m0 + m, dtype=xp.int64), asarray(w)

        def h_lookup(d):
            m = np.floor(d - 0.5).astype(np.int64)
            w = (d - 0.5 - m).astype(np.float32)
            return asarray(self.m0 + m, dtype=xp.int64), asarray(w)

        dE = lambda x, y: kx * (x - iO) + ky * (y - jO)  # noqa: E731
        self._lk = {
            # Ez corrections on the four TF faces (eq 5.37): need H_inc.
            "bot_Hx": h_lookup(dE(ii, j0 - 0.5)),
            "top_Hx": h_lookup(dE(ii, j1 + 0.5)),
            "lft_Hy": h_lookup(dE(i0 - 0.5, jj)),
            "rgt_Hy": h_lookup(dE(i1 + 0.5, jj)),
            # H corrections just outside (eq 5.39): need Ez_inc.
            "bot_Ez": e_lookup(dE(ii, j0)),
            "top_Ez": e_lookup(dE(ii, j1)),
            "lft_Ez": e_lookup(dE(i0, jj)),
            "rgt_Ez": e_lookup(dE(i1, jj)),
        }
        self._pulse = None
        self._pulse_len = 0

    def set_duration(self, dt, n_steps):
        wf = self._inner.waveform(dt, n_steps)
        self._pulse = wf
        self._pulse_len = len(wf)

    # ---- per-step hooks (called by the solver) -------------------------

    def _interp(self, arr, key):
        idx, w = self._lk[key]
        return arr[idx] * (1.0 - w) + arr[idx + 1] * w

    def step_incident(self, n):
        """Advance the 1D helper grid by one leap-frog step."""
        # Signs chosen so a +m-travelling wave carries H_line = +Einc/η,
        # matching the eq (5.47) projections used in correct_E.
        E, H = self.Einc, self.Hlin
        # E update, then Mur ABC at the far end, then hard feed, then H.
        e_last, e_last2 = E[-1].copy(), E[-2].copy()
        E[1:] = E[1:] - self._ce * (H[1:] - H[:-1])
        E[-1] = e_last2 + self._mur * (E[-2] - e_last)
        if n < self._pulse_len:
            E[self.m0 - 2] = DTYPE(self._pulse[n])
        H[:-1] = H[:-1] - self._ch * (E[1:] - E[:-1])

    def correct_H(self, solver):
        """SF-side H corrections (eq 5.39) after the H update."""
        i0, i1, j0, j1 = self.rect
        Ez = self.Einc
        cH = self._cH
        solver.Hx[i0:i1 + 1, j0 - 1] += cH * self._interp(Ez, "bot_Ez")
        solver.Hx[i0:i1 + 1, j1] -= cH * self._interp(Ez, "top_Ez")
        solver.Hy[i0 - 1, j0:j1 + 1] -= cH * self._interp(Ez, "lft_Ez")
        solver.Hy[i1, j0:j1 + 1] += cH * self._interp(Ez, "rgt_Ez")

    def correct_E(self, solver):
        """TF-side Ez corrections (eq 5.37) after the E update."""
        i0, i1, j0, j1 = self.rect
        H = self.Hlin
        cE = self._cE
        # H_inc projections (eq 5.47): Hx = H·sinφ, Hy = −H·cosφ.
        solver.Ez[i0:i1 + 1, j0] += cE * self._sin * self._interp(H, "bot_Hx")
        solver.Ez[i0:i1 + 1, j1] -= cE * self._sin * self._interp(H, "top_Hx")
        solver.Ez[i0, j0:j1 + 1] -= cE * (-self._cos) * self._interp(H, "lft_Hy")
        solver.Ez[i1, j0:j1 + 1] += cE * (-self._cos) * self._interp(H, "rgt_Hy")

    def waveform(self, dt, n_steps):
        # Point-injection path unused; kept for interface compatibility.
        return np.zeros(1, dtype=np.float32)


SOURCE_TYPES = {
    "gaussian": GaussianPulse,
    "diff_gaussian": DifferentiatedGaussian,
    "modulated": ModulatedGaussian,
    "cw": ContinuousWave,
    "tfsf": TFSFPlaneWave,
}
