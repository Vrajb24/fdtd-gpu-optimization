"""
Simulation facade: wires grid + materials + source + boundary + solver
and drives the run loop. This is the single entry point used by the
CLI examples, the tests, and the web server.

Compatibility between the selected components is validated up front
(compat.py); errors raise IncompatibleConfigError, warnings are kept on
`sim.issues` for the caller/UI to display.
"""

from dataclasses import dataclass, field

import numpy as np

from .backend import device_info, synchronize, to_host, xp
from .boundaries import make_boundary
from .compat import IncompatibleConfigError, check_compatibility
from .diagnostics import EnergyMonitor
from .grid import Grid
from .materials import MaterialGrid
from .scenes import build_scene
from .solvers import create_solver
from .sources import SOURCE_TYPES, DifferentiatedGaussian


@dataclass
class SimConfig:
    """Plain-data run description (JSON-friendly — the wire format)."""

    nx: int = 240
    ny: int = 240
    dx: float = 1.0e-3
    dy: float = 1.0e-3
    courant: float = 0.99
    n_steps: int = 2000
    solver: str = "tm2d"              # tm2d | tm2d_lorentz | tm2d_o4
    boundary: str = "cpml"            # "pec" | "cpml"
    npml: int = 10
    source_type: str = "diff_gaussian"
    source_params: dict = field(default_factory=dict)
    scene: str = "empty"              # used when no MaterialGrid is passed
    energy_interval: int = 20

    @classmethod
    def from_dict(cls, d: dict) -> "SimConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


class Simulation:
    def __init__(self, config: SimConfig, materials: MaterialGrid | None = None,
                 strict: bool = True):
        self.config = config
        self.grid = Grid(
            nx=config.nx, ny=config.ny, dx=config.dx, dy=config.dy,
            courant=config.courant,
        ).validate()

        self.materials = materials or build_scene(config.scene, self.grid)

        # ---- compatibility gate -----------------------------------------
        self.issues = check_compatibility(config, self.materials)
        errors = [i for i in self.issues if i.severity == "error"]
        if errors and strict:
            raise IncompatibleConfigError(errors)

        src_cls = SOURCE_TYPES.get(config.source_type, DifferentiatedGaussian)
        self.source = src_cls(**config.source_params)

        kwargs = {"thickness": config.npml} if config.boundary == "cpml" else {}
        self.boundary = make_boundary(config.boundary, **kwargs)

        self.solver = create_solver(
            config.solver, self.grid, self.materials, self.source, self.boundary
        )
        self.solver.set_duration(config.n_steps)

        self.energy = EnergyMonitor(
            self.grid, self.materials,
            npml=self.boundary.thickness,
            interval=config.energy_interval,
        )

    # ------------------------------------------------------------------

    @property
    def step_index(self) -> int:
        return self.solver.step_index

    @property
    def dt(self) -> float:
        """Actual time step (solver may lower the grid's CFL dt)."""
        return self.solver.dt

    def advance(self, n_steps: int):
        """Advance in diagnostic-interval chunks; no host syncs inside."""
        remaining = n_steps
        k = self.energy.interval
        while remaining > 0:
            chunk = min(remaining, k - (self.solver.step_index % k) or k)
            self.solver.advance(chunk)
            self.energy.maybe_sample(self.solver)
            remaining -= chunk

    def run(self, on_frame=None, frame_every=0):
        """
        Run the configured number of steps. If on_frame is given, it is
        called as on_frame(sim) every `frame_every` steps (host code —
        this is where streaming/rendering hooks in).
        """
        total = self.config.n_steps
        if not on_frame or frame_every <= 0:
            self.advance(total)
        else:
            done = 0
            while done < total:
                chunk = min(frame_every, total - done)
                self.advance(chunk)
                done += chunk
                on_frame(self)
        synchronize()
        return self

    # ---------------------------------------------------------- outputs

    def field_host(self, name="Ez") -> np.ndarray:
        return to_host(self.solver.fields[name])

    def frame_u8(self, name="Ez", max_size=512):
        """
        Quantized snapshot for streaming: normalize and convert to uint8
        ON THE DEVICE, downsample if needed, then do a single small
        device->host copy. Returns (bytes, (nx, ny), scale).
        """
        f = self.solver.fields[name]
        ds = max(1, (max(f.shape) + max_size - 1) // max_size)
        f = f[::ds, ::ds]
        scale = xp.max(xp.abs(f)) + xp.float32(1e-30)
        q = ((f / scale) * 127.0 + 128.0).astype(xp.uint8)
        return to_host(q).tobytes(), q.shape, float(scale)

    def info(self) -> dict:
        return {
            **device_info(),
            "grid": [self.grid.nx, self.grid.ny],
            "dt": self.solver.dt,
            "step": self.step_index,
            "solver": self.config.solver,
            "boundary": self.config.boundary,
            "scene": self.config.scene,
            "source": self.config.source_type,
            "issues": [i.to_dict() for i in self.issues],
        }
