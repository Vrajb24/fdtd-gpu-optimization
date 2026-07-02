"""
Physics regression tests. These run on the NumPy fallback so they work
on any machine; on a GPU server the same tests exercise the CUDA path,
plus an extra CPU/GPU cross-check.
"""

import numpy as np
import pytest

from fdtd import HAVE_GPU, MaterialGrid, SimConfig, Simulation
from fdtd.grid import Grid


def small(boundary="pec", **kw):
    defaults = dict(
        nx=80, ny=80, n_steps=600, boundary=boundary, npml=10,
        source_type="diff_gaussian", energy_interval=10,
    )
    defaults.update(kw)
    return SimConfig(**defaults)


def test_pec_cavity_conserves_energy():
    sim = Simulation(small("pec")).run()
    steps, e = sim.energy.values()
    # After the source dies (~60 steps), total energy must stay flat.
    # The sample-time staggering (E at n, H at n-1/2) makes each sample
    # oscillate ~2%, so compare window means, not extrema.
    settled = e[steps > 100]
    k = max(1, len(settled) // 5)
    drift = abs(settled[-k:].mean() - settled[:k].mean()) / settled.mean()
    assert drift < 0.01, f"energy drift {drift:.3%} in a closed cavity"


def test_cpml_absorbs_outgoing_wave():
    sim = Simulation(small("cpml", n_steps=1500)).run()
    steps, e = sim.energy.values()
    residual = e[-1] / e.max()
    # 10-cell CPML should kill ~all of the pulse energy.
    assert residual < 1e-4, f"CPML residual {residual:.2e}"


def test_pec_obstacle_pins_field_to_zero():
    cfg = small("pec")
    grid = Grid(nx=cfg.nx, ny=cfg.ny, dx=cfg.dx, dy=cfg.dy, courant=cfg.courant)
    mat = MaterialGrid(grid).add_rect(50, 30, 60, 50, pec=True)
    sim = Simulation(cfg, materials=mat).run()
    ez = sim.field_host("Ez")
    assert np.abs(ez[50:60, 30:50]).max() == 0.0
    assert np.abs(ez).max() > 0.0  # ...while the wave itself exists


def test_dielectric_slows_wave():
    """Wavefront must arrive later through a dielectric than vacuum."""
    n_steps = 260
    probe = (70, 40)

    def first_arrival(mat):
        cfg = small("pec", n_steps=n_steps)
        sim = Simulation(cfg, materials=mat)
        arrivals = []

        def watch(s):
            v = abs(float(s.field_host("Ez")[probe]))
            arrivals.append((s.step_index, v))

        sim.run(on_frame=watch, frame_every=5)
        thresh = max(v for _, v in arrivals) * 0.05
        return next(s for s, v in arrivals if v > thresh)

    grid = Grid(nx=80, ny=80)
    vacuum = MaterialGrid(grid)
    slab = MaterialGrid(grid).add_rect(55, 0, 80, 80, eps_r=4.0)
    assert first_arrival(slab) > first_arrival(vacuum)


def test_lossy_material_dissipates_energy():
    cfg = small("pec", n_steps=1200)
    grid = Grid(nx=cfg.nx, ny=cfg.ny)
    lossy = MaterialGrid(grid).add_rect(0, 0, 80, 80, sigma_e=0.05)
    sim = Simulation(cfg, materials=lossy).run()
    steps, e = sim.energy.values()
    settled = e[steps > 100]
    assert settled[-1] < 0.5 * settled[0], "conductive medium must dissipate"


def test_material_coefficients_vacuum_identity():
    grid = Grid(nx=32, ny=32)
    ca, cb, db = MaterialGrid(grid).build_coefficients(grid.dt)
    assert np.allclose(ca, 1.0)
    assert np.ptp(cb) == 0 and np.ptp(db) == 0  # spatially uniform


@pytest.mark.skipif(not HAVE_GPU, reason="needs CUDA GPU")
def test_gpu_matches_cpu_reference():
    """Cross-check raw-kernel path against the NumPy reference."""
    import fdtd.backend as backend
    from fdtd.boundaries import make_boundary
    from fdtd.solvers.tm2d import TM2DSolver
    from fdtd.sources import DifferentiatedGaussian

    grid = Grid(nx=64, ny=64)
    results = {}
    for force_cpu in (False, True):
        real = backend.HAVE_GPU
        backend.HAVE_GPU = real and not force_cpu
        try:
            solver = TM2DSolver(
                grid, MaterialGrid(grid), DifferentiatedGaussian(),
                make_boundary("cpml"),
            )
            solver.set_duration(300)
            solver.advance(300)
            results[force_cpu] = backend.to_host(solver.Ez)
        finally:
            backend.HAVE_GPU = real
    diff = np.abs(results[False] - results[True]).max()
    ref = np.abs(results[True]).max()
    assert diff / ref < 1e-4
