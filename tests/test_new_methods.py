"""Tests for the ADE-Lorentz solver, TF/SF source, o4 solver, and compat rules."""

import numpy as np
import pytest

from fdtd import (
    IncompatibleConfigError,
    LorentzMedium,
    LorentzPole,
    SimConfig,
    Simulation,
    check_compatibility,
)
from fdtd.grid import Grid
from fdtd.materials import MaterialGrid
from fdtd.scenes import build_scene


def test_lorentz_solver_reduces_to_tm2d_on_vacuum():
    kw = dict(nx=80, ny=80, n_steps=300, boundary="cpml",
              source_type="diff_gaussian")
    a = Simulation(SimConfig(solver="tm2d", **kw)).run().field_host()
    b = Simulation(SimConfig(solver="tm2d_lorentz", **kw),
                   strict=False).run().field_host()
    # exact 0 on CPU (identical arithmetic); on GPU the two kernels order
    # float32 fast-math ops differently -> ~1e-3 relative after 300 steps
    assert np.abs(a - b).max() <= 1e-2 * np.abs(a).max()


def test_lorentz_slab_stable_and_dispersive():
    cfg = SimConfig(solver="tm2d_lorentz", scene="lorentz_slab",
                    nx=100, ny=100, n_steps=800, boundary="cpml",
                    source_type="modulated",
                    source_params={"frequency": 20e9, "ix": 25})
    sim = Simulation(cfg).run()
    ez = sim.field_host()
    assert np.isfinite(ez).all()
    # J state actually engaged inside the slab
    from fdtd.backend import to_host
    assert float(np.abs(to_host(sim.solver.J)).max()) > 0


def test_lorentz_underresolved_pole_raises():
    grid = Grid(nx=32, ny=32)
    bad = LorentzMedium(eps_inf=1.5, poles=(
        LorentzPole(omega0=2 * np.pi * 500e9, delta=1e9, delta_eps=1.0),))
    mat = MaterialGrid(grid).add_rect(10, 10, 20, 20, lorentz=bad)
    with pytest.raises(ValueError, match="under-resolved"):
        mat.build_lorentz_coefficients(grid.dt)


def _tfsf_leak(angle, n=120, steps=500):
    cfg = SimConfig(solver="tm2d", boundary="cpml", nx=n, ny=n,
                    n_steps=steps, source_type="tfsf",
                    source_params={"angle_deg": angle,
                                   "waveform_type": "modulated",
                                   "waveform_params": {"frequency": 15e9}})
    sim = Simulation(cfg)
    i0, i1, j0, j1 = sim.source.rect
    out = np.ones((n, n), bool)
    out[i0 - 1:i1 + 2, j0 - 1:j1 + 2] = False
    mi = mo = 0.0

    def watch(s):
        nonlocal mi, mo
        ez = s.field_host()
        mi = max(mi, np.abs(ez[i0 + 2:i1 - 1, j0 + 2:j1 - 1]).max())
        mo = max(mo, np.abs(ez[out]).max())

    sim.run(on_frame=watch, frame_every=10)
    return mo / mi


def test_tfsf_leakage_on_axis():
    assert _tfsf_leak(0.0) < 1e-3      # measured ~1.3e-6


def test_tfsf_leakage_oblique():
    # bounded by linear-interpolation error ~(k*dx)^2/8 at 20 cells/lambda
    assert _tfsf_leak(45.0) < 3e-2     # measured ~1.5e-2


def test_o4_conserves_energy_in_cavity():
    sim = Simulation(SimConfig(solver="tm2d_o4", boundary="pec", nx=80, ny=80,
                               n_steps=600, source_type="diff_gaussian")).run()
    st, e = sim.energy.values()
    sel = e[st > 150]
    k = max(1, len(sel) // 5)
    assert abs(sel[-k:].mean() - sel[:k].mean()) / sel.mean() < 0.02


def test_compat_lorentz_scene_needs_ade_solver():
    grid = Grid(nx=64, ny=64)
    mat = build_scene("lorentz_slab", grid)
    issues = check_compatibility(SimConfig(nx=64, ny=64, solver="tm2d"), mat)
    assert any(i.code == "lorentz-solver" and i.severity == "error"
               for i in issues)
    with pytest.raises(IncompatibleConfigError):
        Simulation(SimConfig(nx=64, ny=64, solver="tm2d",
                             scene="lorentz_slab"))


def test_compat_o4_rejects_pec_obstacles():
    grid = Grid(nx=64, ny=64)
    mat = MaterialGrid(grid).add_circle(32, 32, 6, pec=True)
    issues = check_compatibility(SimConfig(nx=64, ny=64, solver="tm2d_o4"), mat)
    assert any(i.code == "o4-pec" and i.severity == "error" for i in issues)


def test_compat_tfsf_contour_must_be_vacuum():
    cfg = SimConfig(nx=100, ny=100, solver="tm2d", source_type="tfsf",
                    boundary="cpml")
    grid = Grid(nx=100, ny=100)
    mat = MaterialGrid(grid).add_rect(0, 0, 100, 100, eps_r=4.0)
    issues = check_compatibility(cfg, mat)
    assert any(i.code == "tfsf-contour" for i in issues)


def test_compat_warnings_are_nonblocking():
    # gaussian + cpml → DC-residue warning, but simulation constructs
    sim = Simulation(SimConfig(nx=64, ny=64, source_type="gaussian",
                               boundary="cpml", n_steps=10))
    assert any(i.code == "dc-residue" for i in sim.issues)
