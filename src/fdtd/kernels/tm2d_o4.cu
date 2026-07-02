/*
 * Fourth-order-in-space TM-mode update kernels (Taflove 2e §4.9.2,
 * eqs 4.70-4.77): staggered stencil  (9/8)(f_{+1/2}−f_{−1/2})
 *                                  − (1/24)(f_{+3/2}−f_{−3/2}), all /Δ.
 *
 * Falls back to the 2nd-order stencil wherever the wide stencil would
 * cross the domain edge or the CPML strips (psi recursion is defined
 * for 2nd-order differences). Interior anisotropy drops from
 * π²/(12Nλ²) to π⁴/(18Nλ⁴); stability requires Δt ≤ (6/7) of the Yee
 * limit — applied via the solver's dt_factor.
 *
 * Intended for homogeneous media (compat layer blocks PEC obstacles and
 * dispersive media; heterogeneous dielectrics degrade to ~2nd order at
 * interfaces).
 */

#define C4A 1.125f      /* 9/8  */
#define C4B 0.0416666666667f  /* 1/24 */

extern "C" __global__
void update_H4(const float* __restrict__ Ez,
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
               int Nx, int Ny, int npml, int margin)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= Nx || j >= Ny) return;

    int idx = i * Ny + j;
    float db = Db[idx];

    if (j < Ny - 1) {
        float acc;
        if (j >= margin && j < Ny - 1 - margin) {
            /* 4th-order d/dy of Ez about (i, j+1/2) */
            acc = C4A * (Ez[idx + 1] - Ez[idx])
                - C4B * (Ez[idx + 2] - Ez[idx - 1]);
        } else {
            float dEz = Ez[idx + 1] - Ez[idx];
            acc = dEz / kappa_hy[j];
            if (npml > 0 && (j < npml || j >= Ny - 1 - npml)) {
                float psi = bh_y[j] * psi_Hxy[idx] + ch_y[j] * dEz;
                psi_Hxy[idx] = psi;
                acc += psi;
            }
        }
        Hx[idx] -= db * inv_dy * acc;
    }

    if (i < Nx - 1) {
        float acc;
        if (i >= margin && i < Nx - 1 - margin) {
            acc = C4A * (Ez[idx + Ny] - Ez[idx])
                - C4B * (Ez[idx + 2 * Ny] - Ez[idx - Ny]);
        } else {
            float dEz = Ez[idx + Ny] - Ez[idx];
            acc = dEz / kappa_hx[i];
            if (npml > 0 && (i < npml || i >= Nx - 1 - npml)) {
                float psi = bh_x[i] * psi_Hyx[idx] + ch_x[i] * dEz;
                psi_Hyx[idx] = psi;
                acc += psi;
            }
        }
        Hy[idx] += db * inv_dx * acc;
    }
}

extern "C" __global__
void update_E4(float* __restrict__ Ez,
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
               int Nx, int Ny, int npml, int margin,
               int src_i, int src_j,
               const float* __restrict__ pulse, int step, int pulse_len)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < 1 || i >= Nx - 1 || j < 1 || j >= Ny - 1) return;

    int idx = i * Ny + j;
    float curl;

    bool o4x = (i >= margin + 1) && (i < Nx - 1 - margin);
    bool o4y = (j >= margin + 1) && (j < Ny - 1 - margin);

    /* d/dx of Hy about (i, j) */
    if (o4x) {
        curl = (C4A * (Hy[idx] - Hy[idx - Ny])
              - C4B * (Hy[idx + Ny] - Hy[idx - 2 * Ny])) * inv_dx;
    } else {
        float dHy = Hy[idx] - Hy[idx - Ny];
        float t = dHy / kappa_ex[i];
        if (npml > 0 && (i < npml || i >= Nx - npml)) {
            float psi = be_x[i] * psi_Ezx[idx] + ce_x[i] * dHy;
            psi_Ezx[idx] = psi;
            t += psi;
        }
        curl = t * inv_dx;
    }

    /* d/dy of Hx about (i, j) */
    if (o4y) {
        curl -= (C4A * (Hx[idx] - Hx[idx - 1])
               - C4B * (Hx[idx + 1] - Hx[idx - 2])) * inv_dy;
    } else {
        float dHx = Hx[idx] - Hx[idx - 1];
        float t = dHx / kappa_ey[j];
        if (npml > 0 && (j < npml || j >= Ny - npml)) {
            float psi = be_y[j] * psi_Ezy[idx] + ce_y[j] * dHx;
            psi_Ezy[idx] = psi;
            t += psi;
        }
        curl -= t * inv_dy;
    }

    float ez = Ca[idx] * Ez[idx] + Cb[idx] * curl;

    if (i == src_i && j == src_j && step < pulse_len) {
        ez += pulse[step];
    }

    Ez[idx] = ez;
}
