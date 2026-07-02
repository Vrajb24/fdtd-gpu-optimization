"""Closed PEC cavity, vacuum: reproduces the course-project setup."""

import time

from fdtd import SimConfig, Simulation, device_info

cfg = SimConfig(
    nx=240, ny=240, n_steps=2000,
    boundary="pec",
    source_type="gaussian",
    energy_interval=40,
)

sim = Simulation(cfg)
print(f"Backend: {device_info()}")

t0 = time.perf_counter()
sim.run()
dt = time.perf_counter() - t0
print(f"{cfg.n_steps} steps in {dt:.2f}s ({dt / cfg.n_steps * 1e3:.3f} ms/step)")

steps, e = sim.energy.values()
settled = e[steps > 100]
k = max(1, len(settled) // 5)
drift = abs(settled[-k:].mean() - settled[:k].mean()) / settled.mean()
print(f"Energy drift after source-off: {drift:.3%} "
      "(per-sample oscillation from E/H time staggering is expected)")
