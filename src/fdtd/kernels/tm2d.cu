/*
 * 2D TM-mode FDTD update kernels with per-cell material coefficients
 * and optional CPML absorbing boundaries.
 *
 * Layout: fields are (Nx, Ny) float32, C-order, idx = i*Ny + j.
 * Grid launch covers the full array; guards handle the staggered extents.
 *
 * Materials enter only through Ca/Cb/Db arrays (see materials.py), so
 * new (non-dispersive) materials never require kernel changes.
 * With npml == 0 the psi branches are never taken and this reduces to
 * the plain PEC-cavity update.
 */

extern "C" __global__
void update_H(const float* __restrict__ Ez,
              float* __restrict__ Hx,
              float* __restrict__ Hy,
              const float* __restrict__ Db,
              float* __restrict__ psi_Hxy,
              float* __restrict__ psi_Hyx,
              const float* __restrict__ bh_x, const float* __restrict__ ch_x,
              const float* __restrict__ bh_y, const float* __restrict__ ch_y,
              const float* __restrict__ kappa_hx,
              const float* __restrict__ kappa_hy,
              float inv_dx, float inv_dy,
              int Nx, int Ny, int npml)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= Nx || j >= Ny) return;

    int idx = i * Ny + j;
    float db = Db[idx];

    /* Hx lives at (i, j+1/2): valid for j = 0 .. Ny-2 */
    if (j < Ny - 1) {
        float dEz = Ez[idx + 1] - Ez[idx];
        float acc = dEz / kappa_hy[j];
        if (npml > 0 && (j < npml || j >= Ny - 1 - npml)) {
            float psi = bh_y[j] * psi_Hxy[idx] + ch_y[j] * dEz;
            psi_Hxy[idx] = psi;
            acc += psi;
        }
        Hx[idx] -= db * inv_dy * acc;
    }

    /* Hy lives at (i+1/2, j): valid for i = 0 .. Nx-2 */
    if (i < Nx - 1) {
        float dEz = Ez[idx + Ny] - Ez[idx];
        float acc = dEz / kappa_hx[i];
        if (npml > 0 && (i < npml || i >= Nx - 1 - npml)) {
            float psi = bh_x[i] * psi_Hyx[idx] + ch_x[i] * dEz;
            psi_Hyx[idx] = psi;
            acc += psi;
        }
        Hy[idx] += db * inv_dx * acc;
    }
}

extern "C" __global__
void update_E(float* __restrict__ Ez,
              const float* __restrict__ Hx,
              const float* __restrict__ Hy,
              const float* __restrict__ Ca,
              const float* __restrict__ Cb,
              float* __restrict__ psi_Ezx,
              float* __restrict__ psi_Ezy,
              const float* __restrict__ be_x, const float* __restrict__ ce_x,
              const float* __restrict__ be_y, const float* __restrict__ ce_y,
              const float* __restrict__ kappa_ex,
              const float* __restrict__ kappa_ey,
              float inv_dx, float inv_dy,
              int Nx, int Ny, int npml,
              int src_i, int src_j,
              const float* __restrict__ pulse, int step, int pulse_len)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    /* Interior only: edge cells are never written -> outer PEC wall. */
    if (i < 1 || i >= Nx - 1 || j < 1 || j >= Ny - 1) return;

    int idx = i * Ny + j;
    float dHy = Hy[idx] - Hy[idx - Ny];
    float dHx = Hx[idx] - Hx[idx - 1];

    float curl = (dHy / kappa_ex[i]) * inv_dx - (dHx / kappa_ey[j]) * inv_dy;

    if (npml > 0) {
        if (i < npml || i >= Nx - npml) {
            float psi = be_x[i] * psi_Ezx[idx] + ce_x[i] * dHy;
            psi_Ezx[idx] = psi;
            curl += psi * inv_dx;
        }
        if (j < npml || j >= Ny - npml) {
            float psi = be_y[j] * psi_Ezy[idx] + ce_y[j] * dHx;
            psi_Ezy[idx] = psi;
            curl -= psi * inv_dy;
        }
    }

    float ez = Ca[idx] * Ez[idx] + Cb[idx] * curl;

    /* Soft (additive) source. */
    if (i == src_i && j == src_j && step < pulse_len) {
        ez += pulse[step];
    }

    Ez[idx] = ez;
}
