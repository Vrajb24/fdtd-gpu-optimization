import numpy as np
import matplotlib.pyplot as plt

energy = np.load("/home/claude/energy.npy")
dt = 2.335e-12
t_ps = np.arange(len(energy)) * dt * 1e12

fig, ax = plt.subplots(figsize=(10, 5))
ax.semilogy(t_ps, np.maximum(energy, 1e-32), color="#1b4f72", lw=1.7)

# Phase boundaries (in ps, by inspection of the energy trace)
phases = [
    (0,    70,   "#fde68a", "Phase 1\ninjection"),
    (70,   500,  "#bbf7d0", "Phase 2\nfree propagation\n(energy conserved)"),
    (500,  1100, "#fecaca", "Phase 3\nmain wavefront\nabsorbed by CPML"),
    (1100, t_ps[-1], "#e9d5ff", "Phase 4\ntail absorbed\nresidual floor"),
]
ymin = max(energy[energy > 0].min() * 0.3, 1e-32)
ymax = energy.max() * 10
for x0, x1, colour, label in phases:
    ax.axvspan(x0, x1, alpha=0.30, color=colour, zorder=0)
    ax.text((x0 + x1) / 2, ymin * 4, label, fontsize=9, ha="center",
            va="bottom", color="#333")

# Peak and residual
i_peak = int(np.argmax(energy))
ax.annotate(f"peak  {energy[i_peak]:.2e} J\n(all source energy\nstill in the domain)",
            xy=(t_ps[i_peak], energy[i_peak]),
            xytext=(t_ps[i_peak] + 200, energy[i_peak] * 8),
            arrowprops=dict(arrowstyle="->", color="#444"),
            fontsize=9, color="#444")
ax.annotate(f"residual  {energy[-1]:.2e} J\n≈ {energy[-1]/energy[i_peak]:.1e} × peak\n"
            f"(effective CPML reflection)",
            xy=(t_ps[-1], energy[-1]),
            xytext=(t_ps[-1] * 0.45, energy[-1] * 1e4),
            arrowprops=dict(arrowstyle="->", color="#444"),
            fontsize=9, color="#444")

ax.set_xlabel("time (ps)")
ax.set_ylabel("Total EM energy in physical (non-PML) region (J)")
ax.set_title("Energy conservation and CPML absorption over time")
ax.grid(True, which="both", alpha=0.3)
ax.set_xlim(0, t_ps[-1])
ax.set_ylim(ymin, ymax)

fig.tight_layout()
fig.savefig("/mnt/user-data/outputs/energy_conservation.png", dpi=140)
print("Saved.")
