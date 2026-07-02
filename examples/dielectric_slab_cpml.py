"""
Open domain (CPML) with a dielectric slab and a PEC cylinder — shows
the material system and absorbing boundaries together.

Writes energy_decay.png if matplotlib is installed.
"""

import time

from fdtd import MaterialGrid, SimConfig, Simulation, device_info
from fdtd.grid import Grid

cfg = SimConfig(
    nx=300, ny=300, n_steps=3000,
    boundary="cpml", npml=10,
    source_type="diff_gaussian",
    source_params={"ix": 90, "iy": 150},
    energy_interval=20,
)

grid = Grid(nx=cfg.nx, ny=cfg.ny, dx=cfg.dx, dy=cfg.dy, courant=cfg.courant)
materials = (
    MaterialGrid(grid)
    .add_rect(170, 20, 210, 280, eps_r=4.0)          # dielectric slab
    .add_circle(120, 220, 18, pec=True)              # metal cylinder
)

sim = Simulation(cfg, materials=materials)
print(f"Backend: {device_info()}")

t0 = time.perf_counter()
sim.run()
elapsed = time.perf_counter() - t0
print(f"{cfg.n_steps} steps in {elapsed:.2f}s "
      f"({elapsed / cfg.n_steps * 1e3:.3f} ms/step)")

steps, e = sim.energy.values()
print(f"Peak energy   : {e.max():.3e} J")
print(f"Residual      : {e[-1]:.3e} J ({e[-1] / e.max():.2e} of peak)")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.semilogy(steps * grid.dt * 1e12, e.clip(1e-32), lw=1.5)
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("EM energy in physical region (J)")
    ax.set_title("CPML absorption with dielectric slab + PEC cylinder")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig("energy_decay.png", dpi=130)
    print("Saved energy_decay.png")
except ImportError:
    print("matplotlib not installed — skipping plot")
