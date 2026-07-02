"""
2D FDTD (TM mode) with CPML absorbing boundary conditions.

Primary target: NVIDIA GPU via CuPy (A100-class).
Falls back to NumPy if CuPy is unavailable, so the same file runs anywhere.

Follows Taflove/Hagness Chapter 7 (Gedney), specifically:
  - CPML stretched-coordinate formulation (eq 7.73, 7.96)
  - Recursive-convolution discretization (eq 7.101-7.107, Roden & Gedney)
  - Polynomial sigma/kappa grading (eq 7.60, 7.67)
  - CFS alpha profile (eq 7.79)
"""

import time
import numpy as np

# -------- Backend selection: CuPy (GPU) preferred, NumPy (CPU) fallback --------
try:
    import cupy as cp
    HAVE_GPU = True
    print("[backend] Using CuPy (GPU) backend.")
except ImportError:
    cp = np          # alias so code below reads naturally
    HAVE_GPU = False
    print("[backend] CuPy not available. Falling back to NumPy (CPU). "
          "Kernels will be emulated with vectorized NumPy ops.")


# =====================================================================
#                        SIMULATION PARAMETERS
# =====================================================================
# Grid  (set larger — e.g. 400x400 or 1024x1024 — when running on GPU)
Nx, Ny = 240, 240
npml   = 10                         # cells of CPML on each side (§7.11 recommends 10)

# Physics
c0     = 2.99792458e8
eps0   = 8.8541878128e-12
mu0    = 4.0e-7 * np.pi
eta0   = np.sqrt(mu0 / eps0)

# Spatial / temporal step (Courant-limited, ~99% of CFL)
dx = dy = 1.0e-3                    # 1 mm cells
dt = 0.99 / (c0 * np.sqrt(1.0/dx**2 + 1.0/dy**2))

# Source: differentiated Gaussian pulse at grid center
n_steps = 900
src_x, src_y = Nx // 2, Ny // 2
t0 = 30.0 * dt
tw = 8.0  * dt
t_axis = np.arange(n_steps) * dt
pulse_np = (-2.0 * (t_axis - t0) / tw
            * np.exp(-((t_axis - t0) / tw)**2)).astype(np.float32)

# FDTD coefficients for free-space update (before kappa stretching)
coeff_hx = (dt / mu0)  / dy          # applied as chx * (Ez[j+1]-Ez[j])/kappa
coeff_hy = (dt / mu0)  / dx
coeff_ez = (dt / eps0)               # divided by dx,dy (kappa-stretched) in kernel

# CPML parameters — values from §7.11.1, tuned for ~3 digits of accuracy on 10-cell PML
M          = 3                       # polynomial order for sigma, kappa
MA         = 1                       # polynomial order for alpha
KAPPA_MAX  = 15.0
ALPHA_MAX  = 0.24
# sigma_opt per eq 7.67 (free space)
sigma_opt  = 0.8 * (M + 1) / (eta0 * dx)
SIGMA_MAX  = 1.0 * sigma_opt          # scale factor = 1.0 is near-optimal


# =====================================================================
#              BUILD 1-D CPML COEFFICIENT PROFILES  (host side)
# =====================================================================
def build_profiles(N, npml, d, dt, half_shift=False):
    """
    Return (kappa, b, c) arrays of length N for one axis.

    half_shift=False  -> profiles at integer grid locations (E-field)
    half_shift=True   -> profiles at half-integer locations (H-field)

    Polynomial grading per eq 7.60; CFS alpha per eq 7.79; b,c per eq 7.102, 7.99.
    """
    sigma = np.zeros(N, dtype=np.float32)
    kappa = np.ones (N, dtype=np.float32)
    alpha = np.zeros(N, dtype=np.float32)

    for i in range(N):
        # Position in units of dx; shift by 0.5 for H-field profiles
        x = i + (0.5 if half_shift else 0.0)

        # Distance from nearest PML outer wall, normalized to [0, 1]
        # dist = 0 at PML-interior interface, dist = 1 at outer PEC wall
        if x < npml:
            dist_sigma = (npml - x) / npml
            dist_alpha = x / npml
        elif x > N - 1 - npml:
            dist_sigma = (x - (N - 1 - npml)) / npml
            dist_alpha = (N - 1 - x) / npml
        else:
            continue  # interior cell: sigma=0, kappa=1, alpha=0

        dist_sigma = max(0.0, min(1.0, dist_sigma))
        dist_alpha = max(0.0, min(1.0, dist_alpha))

        sigma[i] = SIGMA_MAX * dist_sigma**M
        kappa[i] = 1.0 + (KAPPA_MAX - 1.0) * dist_sigma**M
        alpha[i] = ALPHA_MAX * dist_alpha**MA

    # Recursion coefficients (eq 7.102, 7.99)
    b = np.exp(-(sigma/kappa + alpha) * dt / eps0).astype(np.float32)
    denom = sigma * kappa + kappa * kappa * alpha
    c = np.zeros(N, dtype=np.float32)
    mask = denom > 0
    c[mask] = (sigma[mask] * (b[mask] - 1.0) / denom[mask]).astype(np.float32)
    return kappa, b, c


# E-field profiles (integer loc)
kappa_ex_np, be_x_np, ce_x_np = build_profiles(Nx, npml, dx, dt, half_shift=False)
kappa_ey_np, be_y_np, ce_y_np = build_profiles(Ny, npml, dy, dt, half_shift=False)
# H-field profiles (half-integer loc)
kappa_hx_np, bh_x_np, ch_x_np = build_profiles(Nx, npml, dx, dt, half_shift=True)
kappa_hy_np, bh_y_np, ch_y_np = build_profiles(Ny, npml, dy, dt, half_shift=True)


# =====================================================================
#                        GPU PATH (CuPy raw kernels)
# =====================================================================
if HAVE_GPU:
    cupy_H_cpml = cp.RawKernel(r'''
    extern "C" __global__
    void cupy_H_cpml(float* Ez, float* Hx, float* Hy,
                     float* psi_Hxy, float* psi_Hyx,
                     const float* bh_y, const float* ch_y,
                     const float* bh_x, const float* ch_x,
                     const float* kappa_hy, const float* kappa_hx,
                     float chx, float chy,
                     int Nx, int Ny, int npml)
    {
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        int j = blockIdx.y*blockDim.y + threadIdx.y;

        if (i < Nx && j < Ny - 1) {
            int idx = i*Ny + j;
            float dEz = Ez[idx+1] - Ez[idx];
            float k   = kappa_hy[j];
            Hx[idx] -= chx * (dEz / k);
            if (j < npml || j >= Ny - 1 - npml) {
                float psi = bh_y[j]*psi_Hxy[idx] + ch_y[j]*dEz;
                psi_Hxy[idx] = psi;
                Hx[idx] -= chx * psi;
            }
        }
        if (i < Nx - 1 && j < Ny) {
            int idx = i*Ny + j;
            float dEz = Ez[idx+Ny] - Ez[idx];
            float k   = kappa_hx[i];
            Hy[idx] += chy * (dEz / k);
            if (i < npml || i >= Nx - 1 - npml) {
                float psi = bh_x[i]*psi_Hyx[idx] + ch_x[i]*dEz;
                psi_Hyx[idx] = psi;
                Hy[idx] += chy * psi;
            }
        }
    }
    ''', 'cupy_H_cpml')

    cupy_E_cpml = cp.RawKernel(r'''
    extern "C" __global__
    void cupy_E_cpml(float* Ez, const float* Hx, const float* Hy,
                    float* psi_Ezx, float* psi_Ezy,
                    const float* be_x, const float* ce_x,
                    const float* be_y, const float* ce_y,
                    const float* kappa_ex, const float* kappa_ey,
                    float cez, float dx, float dy,
                    int Nx, int Ny, int npml,
                    int sx, int sy,
                    const float* pulse, int step)
    {
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        int j = blockIdx.y*blockDim.y + threadIdx.y;
        if (i >= 1 && i < Nx && j >= 1 && j < Ny) {
            int idx = i*Ny + j;
            float dHy = Hy[idx] - Hy[idx - Ny];
            float dHx = Hx[idx] - Hx[idx - 1];
            float kx  = kappa_ex[i];
            float ky  = kappa_ey[j];
            Ez[idx] += cez * ((dHy / kx) / dx - (dHx / ky) / dy);

            if (i < npml || i >= Nx - npml) {
                float psi = be_x[i]*psi_Ezx[idx] + ce_x[i]*dHy;
                psi_Ezx[idx] = psi;
                Ez[idx] += cez * psi / dx;
            }
            if (j < npml || j >= Ny - npml) {
                float psi = be_y[j]*psi_Ezy[idx] + ce_y[j]*dHx;
                psi_Ezy[idx] = psi;
                Ez[idx] -= cez * psi / dy;
            }

            if (i == sx && j == sy) Ez[idx] += pulse[step];
            if (i == 0 || i == Nx-1 || j == 0 || j == Ny-1) Ez[idx] = 0.0f;
        }
    }
    ''', 'cupy_E_cpml')


# =====================================================================
#              CPU-FALLBACK VECTORIZED EQUIVALENTS (NumPy)
# =====================================================================
def step_H_numpy(Ez, Hx, Hy, psi_Hxy, psi_Hyx,
                 bh_y, ch_y, bh_x, ch_x,
                 kappa_hy, kappa_hx, chx, chy, npml, Nx, Ny):
    # Hx: needs Ez[:, j+1] - Ez[:, j]
    dEz = Ez[:, 1:] - Ez[:, :-1]                              # shape (Nx, Ny-1)
    Hx[:, :-1] -= chx * dEz / kappa_hy[np.newaxis, :Ny-1]
    # psi_Hxy in y-normal PML strips
    bot = slice(0, npml)
    top = slice(Ny - 1 - npml, Ny - 1)
    for sl in (bot, top):
        psi_Hxy[:, sl] = (bh_y[np.newaxis, sl] * psi_Hxy[:, sl]
                          + ch_y[np.newaxis, sl] * dEz[:, sl])
        Hx[:, sl] -= chx * psi_Hxy[:, sl]

    # Hy: needs Ez[i+1, :] - Ez[i, :]
    dEz2 = Ez[1:, :] - Ez[:-1, :]                             # (Nx-1, Ny)
    Hy[:-1, :] += chy * dEz2 / kappa_hx[:Nx-1, np.newaxis]
    lft = slice(0, npml)
    rgt = slice(Nx - 1 - npml, Nx - 1)
    for sl in (lft, rgt):
        psi_Hyx[sl, :] = (bh_x[sl, np.newaxis] * psi_Hyx[sl, :]
                          + ch_x[sl, np.newaxis] * dEz2[sl, :])
        Hy[sl, :] += chy * psi_Hyx[sl, :]


def step_E_numpy(Ez, Hx, Hy, psi_Ezx, psi_Ezy,
                 be_x, ce_x, be_y, ce_y,
                 kappa_ex, kappa_ey, cez, dx, dy,
                 npml, Nx, Ny, sx, sy, pulse, step):
    dHy = Hy[1:, 1:] - Hy[:-1, 1:]                            # shape (Nx-1, Ny-1)
    dHx = Hx[1:, 1:] - Hx[1:, :-1]
    kx = kappa_ex[1:, np.newaxis]
    ky = kappa_ey[np.newaxis, 1:]
    Ez[1:, 1:] += cez * ((dHy / kx) / dx - (dHx / ky) / dy)

    # psi_Ezx in x-normal PML strips (left, right)
    lft = slice(1, npml)
    rgt = slice(Nx - npml, Nx)
    for sl in (lft, rgt):
        psi_Ezx[sl, 1:] = (be_x[sl, np.newaxis] * psi_Ezx[sl, 1:]
                           + ce_x[sl, np.newaxis] * dHy[
                               slice(sl.start-1, sl.stop-1), :])
        Ez[sl, 1:] += cez * psi_Ezx[sl, 1:] / dx

    # psi_Ezy in y-normal PML strips (bottom, top)
    bot = slice(1, npml)
    top = slice(Ny - npml, Ny)
    for sl in (bot, top):
        psi_Ezy[1:, sl] = (be_y[np.newaxis, sl] * psi_Ezy[1:, sl]
                           + ce_y[np.newaxis, sl] * dHx[
                               :, slice(sl.start-1, sl.stop-1)])
        Ez[1:, sl] -= cez * psi_Ezy[1:, sl] / dy

    # source & outer PEC
    Ez[sx, sy] += pulse[step]
    Ez[0, :]  = 0.0
    Ez[-1, :] = 0.0
    Ez[:, 0]  = 0.0
    Ez[:, -1] = 0.0


# =====================================================================
#                         SIMULATION DRIVER
# =====================================================================
def run_simulation(save_every=4):
    xp = cp if HAVE_GPU else np

    # Fields
    Ez = xp.zeros((Nx, Ny), dtype=np.float32)
    Hx = xp.zeros((Nx, Ny), dtype=np.float32)
    Hy = xp.zeros((Nx, Ny), dtype=np.float32)

    # CPML auxiliary (psi) — full-size for simplicity; stay zero outside PML strips
    psi_Ezx = xp.zeros_like(Ez)
    psi_Ezy = xp.zeros_like(Ez)
    psi_Hxy = xp.zeros_like(Ez)
    psi_Hyx = xp.zeros_like(Ez)

    # Profiles to device
    kappa_ex = xp.asarray(kappa_ex_np); be_x = xp.asarray(be_x_np); ce_x = xp.asarray(ce_x_np)
    kappa_ey = xp.asarray(kappa_ey_np); be_y = xp.asarray(be_y_np); ce_y = xp.asarray(ce_y_np)
    kappa_hx = xp.asarray(kappa_hx_np); bh_x = xp.asarray(bh_x_np); ch_x = xp.asarray(ch_x_np)
    kappa_hy = xp.asarray(kappa_hy_np); bh_y = xp.asarray(bh_y_np); ch_y = xp.asarray(ch_y_np)

    pulse = xp.asarray(pulse_np)

    energy  = np.zeros(n_steps, dtype=np.float32)
    frames  = []            # list of (Ez, Hx, Hy) snapshots for animation

    # Pre-cast constants (GPU path)
    if HAVE_GPU:
        BLOCK = (8, 32)
        GRID  = ((Nx + 7) // 8, (Ny + 31) // 32)
        chx_c = np.float32(coeff_hx); chy_c = np.float32(coeff_hy)
        cez_c = np.float32(coeff_ez); dx_c = np.float32(dx); dy_c = np.float32(dy)
        Nx_c = np.int32(Nx); Ny_c = np.int32(Ny); npml_c = np.int32(npml)
        sx_c = np.int32(src_x); sy_c = np.int32(src_y)

    t_start = time.time()
    for n in range(n_steps):
        if HAVE_GPU:
            cupy_H_cpml(GRID, BLOCK,
                (Ez, Hx, Hy, psi_Hxy, psi_Hyx,
                 bh_y, ch_y, bh_x, ch_x, kappa_hy, kappa_hx,
                 chx_c, chy_c, Nx_c, Ny_c, npml_c))
            cupy_E_cpml(GRID, BLOCK,
                (Ez, Hx, Hy, psi_Ezx, psi_Ezy,
                 be_x, ce_x, be_y, ce_y, kappa_ex, kappa_ey,
                 cez_c, dx_c, dy_c, Nx_c, Ny_c, npml_c,
                 sx_c, sy_c, pulse, np.int32(n)))
        else:
            step_H_numpy(Ez, Hx, Hy, psi_Hxy, psi_Hyx,
                         bh_y, ch_y, bh_x, ch_x,
                         kappa_hy, kappa_hx, coeff_hx, coeff_hy, npml, Nx, Ny)
            step_E_numpy(Ez, Hx, Hy, psi_Ezx, psi_Ezy,
                         be_x, ce_x, be_y, ce_y,
                         kappa_ex, kappa_ey, coeff_ez, dx, dy,
                         npml, Nx, Ny, src_x, src_y, pulse, n)

        # Energy over physical (non-PML) region
        p = slice(npml, Nx - npml)
        q = slice(npml, Ny - npml)
        e_cell = 0.5*eps0*Ez[p, q]**2 + 0.5*mu0*(Hx[p, q]**2 + Hy[p, q]**2)
        e_tot  = float((e_cell.sum() * dx * dy) if HAVE_GPU else (e_cell.sum() * dx * dy))
        if HAVE_GPU:
            e_tot = float(cp.asnumpy(e_cell.sum()) * dx * dy)
        energy[n] = e_tot

        # Snapshot for animation
        if n % save_every == 0:
            if HAVE_GPU:
                frames.append((cp.asnumpy(Ez).copy(),
                               cp.asnumpy(Hx).copy(),
                               cp.asnumpy(Hy).copy()))
            else:
                frames.append((Ez.copy(), Hx.copy(), Hy.copy()))

        if (n+1) % 200 == 0:
            print(f"  step {n+1}/{n_steps}  energy={e_tot:.3e}")

    if HAVE_GPU:
        cp.cuda.Device().synchronize()
    t_end = time.time()
    print(f"[timing] {n_steps} steps in {t_end - t_start:.2f} s "
          f"({(t_end - t_start)/n_steps*1000:.3f} ms/step)")

    return energy, frames


if __name__ == "__main__":
    print(f"Grid: {Nx} x {Ny}, dx={dx*1e3:.2f} mm, dt={dt*1e12:.3f} ps, "
          f"{n_steps} steps, CPML={npml} cells")
    energy, frames = run_simulation(save_every=4)
    np.save("/home/claude/energy.npy", energy)
    # Save frames as a compact npz
    Ez_stack = np.stack([f[0] for f in frames])
    Hx_stack = np.stack([f[1] for f in frames])
    Hy_stack = np.stack([f[2] for f in frames])
    np.savez_compressed("/home/claude/frames.npz",
                        Ez=Ez_stack, Hx=Hx_stack, Hy=Hy_stack)
    print(f"Saved {len(frames)} frames.")
