/*
 * ADE-Lorentz E-field update kernels (Taflove 2e §9.5.2, eqs 9.75-9.80).
 * The H update is shared with the standard solver (tm2d.cu / update_H).
 *
 * Layout: fields (Nx, Ny) float32 C-order, idx = i*Ny + j.
 * J, J_prev, alpha, xi, gamma are (P, Nx, Ny); plane stride = Nx*Ny.
 *
 * Ez_new = C1*Ez_prev + C2*Ez
 *        + C3*(curlH_stretched + psi_x/dx − psi_y/dy − ½Σp[(1+αp)Jp + ξp·Jp_prev])
 * Jp_new = αp*Jp + ξp*Jp_prev + γp*(Ez_new − Ez_prev)/(2Δt)
 *
 * Ordering (per book p.397): E first (this kernel), then J (update_J),
 * with Ez_prev = E^{n-1} retained. CPML psi runs through the strips —
 * legal for dispersive media because the profiles are eps0-normalized
 * (2e §7.11, eq 7.96).
 */

extern "C" __global__
void update_E_lorentz(const float* __restrict__ Ez,
                      const float* __restrict__ Ez_prev,
                      float* __restrict__ Ez_new,
                      const float* __restrict__ Hx,
                      const float* __restrict__ Hy,
                      const float* __restrict__ C1,
                      const float* __restrict__ C2,
                      const float* __restrict__ C3,
                      const float* __restrict__ J,
                      const float* __restrict__ J_prev,
                      const float* __restrict__ alpha,
                      const float* __restrict__ xi,
                      float* __restrict__ psi_Ezx,
                      float* __restrict__ psi_Ezy,
                      const float* __restrict__ be_x, const float* __restrict__ ce_x,
                      const float* __restrict__ be_y, const float* __restrict__ ce_y,
                      const float* __restrict__ kappa_ex,
                      const float* __restrict__ kappa_ey,
                      float inv_dx, float inv_dy,
                      int Nx, int Ny, int npml, int P,
                      int src_i, int src_j,
                      const float* __restrict__ pulse, int step, int pulse_len)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < 1 || i >= Nx - 1 || j < 1 || j >= Ny - 1) return;

    int idx = i * Ny + j;
    int S = Nx * Ny;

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

    float jsum = 0.0f;
    for (int p = 0; p < P; p++) {
        int pi = p * S + idx;
        jsum += (1.0f + alpha[pi]) * J[pi] + xi[pi] * J_prev[pi];
    }

    float ez = C1[idx] * Ez_prev[idx] + C2[idx] * Ez[idx]
             + C3[idx] * (curl - 0.5f * jsum);

    if (i == src_i && j == src_j && step < pulse_len) {
        ez += pulse[step];
    }

    Ez_new[idx] = ez;
}

/* J recurrence: writes J^{n+1} over J_prev (J^{n-1}); host swaps buffers. */
extern "C" __global__
void update_J(const float* __restrict__ Ez_new,
              const float* __restrict__ Ez_nm1,
              const float* __restrict__ J,
              float* __restrict__ J_prev,
              const float* __restrict__ alpha,
              const float* __restrict__ xi,
              const float* __restrict__ gamma,
              float inv_2dt,
              int Nx, int Ny, int P)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= Nx || j >= Ny) return;

    int idx = i * Ny + j;
    int S = Nx * Ny;
    float dE = (Ez_new[idx] - Ez_nm1[idx]) * inv_2dt;

    for (int p = 0; p < P; p++) {
        int pi = p * S + idx;
        J_prev[pi] = alpha[pi] * J[pi] + xi[pi] * J_prev[pi] + gamma[pi] * dE;
    }
}
