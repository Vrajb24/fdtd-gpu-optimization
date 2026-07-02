# fdtd-sim — GPU-first FDTD Electromagnetic Simulator

A modular 2D FDTD (TM-mode) electromagnetic solver built on **CuPy raw CUDA
kernels**, with a NumPy fallback so the same code runs anywhere, and a
**web frontend** that streams live field data from a GPU server to the
browser.

Grew out of a course project ([archive/](archive/README_course.md)) that
benchmarked 9 implementations of the same solver from Python loops to raw
CUDA C (12,073× speedup); this repo is its production-shaped successor.

```
Browser (canvas UI)  ⇄  WebSocket  ⇄  FastAPI on the GPU server  ⇄  CuPy kernels
```

## Features

- **Yee-grid TM-mode FDTD** (Ez, Hx, Hy), leap-frog, CFL-limited dt
- **CPML absorbing boundaries** (Taflove/Gedney recursive convolution) or
  closed PEC cavity
- **Materials**: per-cell lossy dielectrics (ε_r, σ), magnetics (μ_r), and
  PEC obstacles — including obstacles painted live in the browser
- **Sources**: Gaussian, differentiated Gaussian, ramped CW
- **Diagnostics**: batched, sync-free energy monitor and point probes
- **Pluggable solvers**: algorithms register by name; the UI picks them up

## Layout

```
src/fdtd/            the package
  backend.py         CuPy↔NumPy switch (HAVE_GPU, xp, to_host, ...)
  grid.py            Yee grid + CFL dt
  materials.py       per-cell Ca/Cb/Db update coefficients  ← extend materials here
  sources.py         waveform generators                    ← extend sources here
  boundaries.py      PEC / CPML profile builder
  kernels/tm2d.cu    raw CUDA kernels (material + CPML aware)
  solvers/           registry + TM2D solver (GPU & CPU paths) ← new algorithms here
  diagnostics.py     energy monitor, field probes
  simulation.py      Simulation facade + JSON-friendly SimConfig
server/app.py        FastAPI + WebSocket frame streaming
frontend/index.html  buildless browser UI (canvas, obstacle painting)
examples/            headless run scripts
tests/               physics regression tests (run on CPU or GPU)
archive/             the original course project (notebooks, reports, demos)
```

## Install

```bash
# On the GPU server (pick the cupy build matching your CUDA toolkit):
pip install -e ".[gpu,server]"

# CPU-only development machine:
pip install -e ".[server,dev]"
```

## Run

```bash
# Web UI — start on the GPU server, open http://<server>:8000/
uvicorn server.app:app --host 0.0.0.0 --port 8000

# Headless examples
python examples/vacuum_pulse_pec.py
python examples/dielectric_slab_cpml.py

# Tests
pytest
```

The backend is chosen automatically: CuPy if a CUDA device is visible,
NumPy otherwise (`/api/info` and the UI header show which).

## Using the library

```python
from fdtd import Simulation, SimConfig, MaterialGrid
from fdtd.grid import Grid

cfg = SimConfig(nx=400, ny=400, n_steps=3000, boundary="cpml", npml=10)
grid = Grid(nx=cfg.nx, ny=cfg.ny)

materials = (MaterialGrid(grid)
             .add_rect(220, 40, 260, 360, eps_r=4.0)     # dielectric slab
             .add_circle(150, 280, 20, pec=True))        # metal cylinder

sim = Simulation(cfg, materials=materials).run()
steps, energy = sim.energy.values()
```

## Extending

- **New material behaviour** (non-dispersive): fill arrays in
  `MaterialGrid` — the kernels only see the compiled `Ca/Cb/Db`
  coefficients, so no kernel changes are needed.
- **New algorithm** (TE mode, 3D, dispersive ADE, higher order): subclass
  `Solver`, decorate with `@register_solver("name")`, ship its kernels as
  a new `.cu` file. The server and frontend list solvers dynamically.
- **New source**: subclass `Source` and add it to `SOURCE_TYPES`.

Two invariants keep the GPU path fast — new code should preserve them:

1. **Nothing leaves the device inside the step loop.** Frames and energy
   samples are computed on the GPU and transferred in batches.
2. **The CPU path is the reference.** Every kernel has a vectorized NumPy
   twin, kept index-for-index identical and cross-checked in tests.

## Roadmap

- [ ] Dispersive materials (Drude/Lorentz via ADE solver)
- [ ] TE-mode / full-vector 2D, then 3D solver
- [ ] TF/SF plane-wave source
- [ ] Multi-GPU domain decomposition
