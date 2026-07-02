"""
Fast FDTD video via direct ffmpeg pipe (bypassing matplotlib animation overhead).

Approach: pre-render each frame as RGB array to a single figure, write the raw
RGB data directly to ffmpeg stdin. ~3x faster than FuncAnimation for long videos.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
import subprocess
import sys

data = np.load("/home/claude/frames.npz")
Ez, Hx, Hy = data["Ez"], data["Hx"], data["Hy"]
energy = np.load("/home/claude/energy.npy")

n_frames_total, Nx, Ny = Ez.shape
save_every = 2
dt = 2.335e-12
npml = 10
t_ps = np.arange(len(energy)) * dt * 1e12

# Strategic frame sampling (same concept as before)
regions = [
    (0,   40,  1),    # source injection
    (40,  120, 2),    # early propagation
    (120, 240, 3),    # main absorption
    (240, 450, 5),    # decay
]
frame_indices = []
for start, stop, stride in regions:
    frame_indices.extend(range(start, min(stop, n_frames_total), stride))
frame_indices = np.array(sorted(set(frame_indices)))
n_frames = len(frame_indices)
print(f"Rendering {n_frames} frames")

# Colour scales
mid = slice(40, 200)
ez_scale = np.percentile(np.abs(Ez[mid]), 99.0)
hx_scale = np.percentile(np.abs(Hx[mid]), 99.0)
hy_scale = np.percentile(np.abs(Hy[mid]), 99.0)

# Figure  — modest size for faster rendering
FPS = 15
W, H = 960, 540        # 16:9 output
dpi = 80
fig = plt.figure(figsize=(W/dpi, H/dpi), dpi=dpi, facecolor="white")
gs = fig.add_gridspec(2, 3, height_ratios=[2.6, 1.2], hspace=0.45, wspace=0.28,
                      left=0.05, right=0.97, top=0.88, bottom=0.14)

ax_E  = fig.add_subplot(gs[0, 0])
ax_Hx = fig.add_subplot(gs[0, 1])
ax_Hy = fig.add_subplot(gs[0, 2])
ax_en = fig.add_subplot(gs[1, :])

imE  = ax_E.imshow (Ez[0].T, origin="lower", cmap="RdBu_r",
                    vmin=-ez_scale, vmax=ez_scale, interpolation="nearest")
imHx = ax_Hx.imshow(Hx[0].T, origin="lower", cmap="PuOr",
                    vmin=-hx_scale, vmax=hx_scale, interpolation="nearest")
imHy = ax_Hy.imshow(Hy[0].T, origin="lower", cmap="PuOr",
                    vmin=-hy_scale, vmax=hy_scale, interpolation="nearest")

ax_E.set_title (r"$E_z$  (out-of-plane electric)",   fontsize=9)
ax_Hx.set_title(r"$H_x$  (magnetic field, x-comp.)", fontsize=9)
ax_Hy.set_title(r"$H_y$  (magnetic field, y-comp.)", fontsize=9)
for ax in (ax_E, ax_Hx, ax_Hy):
    ax.set_xticks([]); ax.set_yticks([])

def shade(ax):
    kw = dict(linewidth=0, facecolor="black", alpha=0.13, zorder=2)
    ax.add_patch(patches.Rectangle((-0.5, -0.5), Nx, npml, **kw))
    ax.add_patch(patches.Rectangle((-0.5, Ny - 0.5 - npml), Nx, npml, **kw))
    ax.add_patch(patches.Rectangle((-0.5, -0.5), npml, Ny, **kw))
    ax.add_patch(patches.Rectangle((Nx - 0.5 - npml, -0.5), npml, Ny, **kw))
    ax.plot([npml, Nx-npml-1, Nx-npml-1, npml, npml],
            [npml, npml, Ny-npml-1, Ny-npml-1, npml],
            color="cyan", lw=0.8, linestyle="--", alpha=0.8, zorder=3)
for ax in (ax_E, ax_Hx, ax_Hy):
    shade(ax)
    ax.plot(Nx // 2, Ny // 2, "+", color="lime", markersize=7, mew=1.2, zorder=4)

ax_en.semilogy(t_ps, np.maximum(energy, 1e-32), color="#1b4f72", lw=1.4)
energy_marker, = ax_en.plot([t_ps[0]], [max(energy[0], 1e-32)],
                             "o", color="crimson", ms=7, zorder=6)
ax_en.set_xlabel("time (ps)", fontsize=9)
ax_en.set_ylabel("energy (J)", fontsize=9)
ax_en.grid(True, which="both", alpha=0.3)
ax_en.set_xlim(t_ps[0], t_ps[-1])
ymin = max(energy[energy > 0].min() * 0.3, 1e-32)
ax_en.set_ylim(ymin, energy.max() * 5)
ax_en.tick_params(labelsize=8)

# Phase markers
for x_ps, lbl in [(70, "source off"), (520, "wave hits PML"), (1200, "tail hits PML")]:
    ax_en.axvline(x_ps, color="gray", linestyle=":", alpha=0.5, zorder=1)
    ax_en.text(x_ps, ymin * 30, lbl, fontsize=7, color="gray",
               ha="center", va="bottom")

title = fig.suptitle("", fontsize=11, fontweight="bold")
phase_text = fig.text(0.5, 0.915, "", ha="center", fontsize=9, color="#444")

def phase_name(step):
    t = step * dt * 1e12
    if t <  70:  return "Phase 1 — source injecting a differentiated Gaussian pulse"
    if t < 500:  return "Phase 2 — wave propagating outward, energy conserved"
    if t < 1100: return "Phase 3 — main wavefront entering CPML, being absorbed"
    return             "Phase 4 — source tail absorbed, residual ~10⁻⁶ of peak"

# Start ffmpeg
out_mp4 = "/mnt/user-data/outputs/fdtd_cpml_simulation.mp4"
cmd = [
    "ffmpeg", "-y", "-loglevel", "error",
    "-f", "rawvideo",
    "-vcodec", "rawvideo",
    "-s", f"{W}x{H}",
    "-pix_fmt", "rgba",
    "-r", str(FPS),
    "-i", "-",
    "-an",
    "-vcodec", "libx264",
    "-pix_fmt", "yuv420p",
    "-crf", "22",
    out_mp4,
]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

import time
t0 = time.time()
for k, idx in enumerate(frame_indices):
    idx = int(idx)
    imE.set_data (Ez[idx].T)
    imHx.set_data(Hx[idx].T)
    imHy.set_data(Hy[idx].T)
    step = idx * save_every
    t_now = step * dt * 1e12
    energy_marker.set_data([t_now], [max(energy[step], 1e-32)])
    title.set_text(f"2D FDTD TM-mode with CPML    step {step:4d}    t = {t_now:6.1f} ps")
    phase_text.set_text(phase_name(step))
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    proc.stdin.write(buf.tobytes())
    if k % 30 == 0:
        print(f"  frame {k}/{n_frames}  elapsed {time.time()-t0:.1f}s")

proc.stdin.close()
proc.wait()
print(f"Done. {n_frames} frames in {time.time()-t0:.1f}s  ->  {out_mp4}")
print(f"Video duration: {n_frames / FPS:.1f}s")

# Check output
import os
if os.path.exists(out_mp4):
    sz = os.path.getsize(out_mp4)
    print(f"File size: {sz/1024:.0f} KB")
