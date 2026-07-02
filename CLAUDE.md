# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`fdtd-sim`: a modular, GPU-first 2D FDTD electromagnetic simulator (CuPy raw
CUDA kernels with a NumPy fallback), served to a browser UI via FastAPI +
WebSocket. It replaced a course project whose material lives frozen in
`archive/` — don't modify archive contents; the executed notebooks there are
records of real P100/T4 runs that cannot be regenerated.

Development machines may have no GPU (this one doesn't): the NumPy path runs
everything, including tests. The CuPy path activates automatically on a
machine with a CUDA device.

## Commands

```bash
.venv/bin/python -m pytest tests/ -q          # physics regression tests
.venv/bin/python -m pytest tests/test_tm2d.py::test_cpml_absorbs_outgoing_wave  # single test
.venv/bin/uvicorn server.app:app --port 8000  # server + frontend at http://localhost:8000/
.venv/bin/python examples/vacuum_pulse_pec.py # headless runs
pip install -e ".[gpu,server]"                # GPU server install (cupy-cuda12x)
```

Local venv is `.venv/` (numpy, pytest, fastapi, uvicorn, websockets installed).

## Architecture — the invariants that matter

**Backend switch** (`src/fdtd/backend.py`): every module imports `xp`
(CuPy or NumPy) from here; `HAVE_GPU` gates kernel launches. Never import
cupy directly elsewhere.

**Materials are per-cell coefficient arrays, not scalars.** The update
equations read `Ca/Cb/Db` arrays compiled by `MaterialGrid.build_coefficients()`
(lossy dielectric form; PEC cell = Ca=Cb=0). Adding non-dispersive materials
means filling arrays in `materials.py` — kernels must NOT grow
material-specific branches. Dispersive media (ADE) get a new solver instead.

**Solver registry** (`src/fdtd/solvers/__init__.py`): algorithms are classes
decorated `@register_solver("name")`, subclassing `Solver` (owns device state,
`advance(n)` contract). The server and frontend enumerate solvers dynamically.
Registered: `tm2d` (Yee), `tm2d_lorentz` (ADE dispersive media, Taflove 2e
§9.5.2 — three-level Ez rotation + J polarization currents, strict superset of
tm2d), `tm2d_o4` (4th-order stencil, dt_factor 6/7, homogeneous media only).
Solver steps are phase-decomposed (`_update_H`/`_update_E`/`_post_E` + hooked
source callbacks) — subclass and override only what changes.

**Compatibility rules live in `src/fdtd/compat.py`** — solver/source/boundary/
material combinations are validated there (errors block, warnings surface in
the UI via POST /api/check). When adding a component, add its rules. Preset
material scenes: `src/fdtd/scenes.py`.

**TF/SF plane wave** (`sources.py:TFSFPlaneWave`, hooked source): book-spec
consistency corrections + dispersion-matched 1D incident grid (Newton-solved
vphi), Mur-terminated. Backend-agnostic xp ops. Measured leakage: ~1e-6 at
phi=0, ~1.5e-2 at 45 deg (linear-interpolation bound, shrinks as Nlam^-2).
Contour must sit in vacuum (compat-enforced).

**Dual-path physics**: each solver has a GPU path (raw kernels in
`src/fdtd/kernels/*.cu`) and a vectorized NumPy path kept index-for-index
identical — the CPU path is the reference implementation, cross-checked by
`test_gpu_matches_cpu_reference` (skipped without GPU). If you change one
path, change the other; the PML strip slices and their ±1 offsets
(`slice(sl.start-1, sl.stop-1)` for the curl-array offset) are the easy place
to desync.

**No host syncs inside the step loop.** Diagnostics accumulate 0-d device
arrays and transfer in one batch (`EnergyMonitor.values()`); frames are
quantized to uint8 on the device before the single D2H copy
(`Simulation.frame_u8`). The archived course project measured a 77%/8×
penalty for violating this — keep it.

**Server protocol** (`server/app.py` docstring is the spec): JSON commands
in, binary frames out (16-byte header: step/nx/ny/scale + uint8 payload).
`frontend/index.html` is single-file vanilla JS, no build step.

## Physics conventions

- Arrays are `(nx, ny)` float32, C-order, indexed `[i, j]` = `[x, y]`;
  flat `idx = i*Ny + j`.
- Outer boundary is always PEC (edge cells simply never updated); CPML
  (`boundaries.py`, Taflove/Gedney) sits inside it when `npml > 0`;
  `npml == 0` degrades to the plain closed cavity.
- Sources are soft/additive (required next to CPML). Keep materials out of
  the PML strips — the layer is matched to vacuum.
- Energy sampled at leap-frog-staggered times oscillates ~2% per sample;
  tests compare window means, not extrema — don't "fix" flatness by
  tightening extrema tolerances.
