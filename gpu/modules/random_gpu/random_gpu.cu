/*******************************************************************************
*
* File random_gpu.cu
*
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* GPU Gaussian random spinor-field generation using the device RANLXD state.
*
*   __device__ __forceinline__ void gauss_dble_gpu(double *r, int n, int *is_all, double *rd_all, rlx_state_t *state)
*     Fills r with n normally distributed double-precision values from one
*     device RANLXD state.
*
*   static __device__ __forceinline__ void loc_random_sd_gpu(int ix, spinor_field_dble *s, double sigma, int *is_all,
*                                                            double *rd_all, rlx_state_t *state)
*     Generates one double-precision spinor with Gaussian width sigma and
*     stores it at local index ix.
*
*   static __device__ __forceinline__ void loc_random_x0_gpu(int ix, int x0, spinor_field_dble *s, double sigma, int is_all[2],
*                                                            double rd_all[48], rlx_state_t *state)
*     Generates the spatial sites of time slice x0 assigned to one RANLXD
*     state and stores them through global-lattice indexing.
*
*   __global__ void random_x0_kernel(int x0, spinor_field_dble *sd, double sigma, rlx_state_field state, int *is_all,
*                                    double *rd_all)
*     Distributes generation of one time slice over the persistent RANLXD
*     device states and writes their updated state back.
*
*   void random_x0_gpu(int x0, int icom, spinor_field_dble *sd, double sigma)
*     Launches Gaussian generation for time slice x0. The icom argument is
*     accepted by the interface but is not used by this GPU implementation.
*
*   __global__ void random_sd_kernel(int vol, spinor_field_dble *sd, double sigma, rlx_state_field state, int *is_all,
*                                    double *rd_all)
*     Distributes generation of vol spinors over the persistent RANLXD device
*     states and writes their updated state back.
*
*   void random_slice_gpu(int x0, spinor_field_dble *sd, double sigma)
*     Launches Gaussian generation for time slice x0.
*
*   void random_sd_gpu(int vol, int icom, spinor_field_dble *sd, double sigma)
*     Launches Gaussian generation for vol spinors. The icom argument is
*     accepted by the interface but is not used by this GPU implementation.
*
*******************************************************************************/
#define RANLUX_C
#include <stdlib.h>
#include "random_gpu.h"
#include "ranlxd_device.hu"
#include "gpu_geometry.cuh"
#include "ranlux_common_gpu.hu"
#include "cuda_runtime.h"
#include "access_gpu.cuh"
static const double twopi = 6.2831853071795865;

__device__ __forceinline__ void gauss_dble_gpu(double *r, int n, int *is_all, double *rd_all, rlx_state_t *state) {
    double rho, r1, *rm;

    __syncthreads();
    ranlxd_device(r, n, is_all, rd_all, state);
    rm = r + n - (n & 0x1);

    for (; r < rm; r += 2) {
        rho = -log(1.0 - r[0]);
        rho = sqrt(rho);
        r[1] = twopi * (r[1] - 0.5);
        r[0] = rho * sin(r[1]);
        r[1] = rho * cos(r[1]);
    }

    if (n & 0x1) {
        rho = -log(1.0 - r[0]);
        rho = sqrt(rho);
        ranlxd_device(&r1, 1, is_all, rd_all, state);
        r[0] = rho * sin(twopi * (r1 - 0.5));
    }
}

static __device__ __forceinline__ void loc_random_sd_gpu(int ix, spinor_field_dble *s, double sigma, int *is_all,
                                                         double *rd_all, rlx_state_t *state) {
    double r[24];
    spinor_dble sd;

    gauss_dble_gpu(r, 24, is_all, rd_all, state);

    (sd).c1.c1.re = sigma * r[0];
    (sd).c1.c1.im = sigma * r[1];
    (sd).c1.c2.re = sigma * r[2];
    (sd).c1.c2.im = sigma * r[3];
    (sd).c1.c3.re = sigma * r[4];
    (sd).c1.c3.im = sigma * r[5];

    (sd).c2.c1.re = sigma * r[6];
    (sd).c2.c1.im = sigma * r[7];
    (sd).c2.c2.re = sigma * r[8];
    (sd).c2.c2.im = sigma * r[9];
    (sd).c2.c3.re = sigma * r[10];
    (sd).c2.c3.im = sigma * r[11];

    (sd).c3.c1.re = sigma * r[12];
    (sd).c3.c1.im = sigma * r[13];
    (sd).c3.c2.re = sigma * r[14];
    (sd).c3.c2.im = sigma * r[15];
    (sd).c3.c3.re = sigma * r[16];
    (sd).c3.c3.im = sigma * r[17];

    (sd).c4.c1.re = sigma * r[18];
    (sd).c4.c1.im = sigma * r[19];
    (sd).c4.c2.re = sigma * r[20];
    (sd).c4.c2.im = sigma * r[21];
    (sd).c4.c3.re = sigma * r[22];
    (sd).c4.c3.im = sigma * r[23];

    setSpinor_dble(ix, s, &sd);
}

static __device__ __forceinline__ void loc_random_x0_gpu(int ix, int x0, spinor_field_dble *s, double sigma, int is_all[2],
                                                         double rd_all[48], rlx_state_t *state) {
    double r[24];
    spinor_dble sd;

    for (int x1 = 0; x1 < L1; x1++) {
        for (int x2 = 0; x2 < L2; x2++) {
            for (int x3 = 0; x3 < L3; x3++) {
                gauss_dble_gpu(r, 24, is_all, rd_all, state);

                (sd).c1.c1.re = sigma * r[0];
                (sd).c1.c1.im = sigma * r[1];
                (sd).c1.c2.re = sigma * r[2];
                (sd).c1.c2.im = sigma * r[3];
                (sd).c1.c3.re = sigma * r[4];
                (sd).c1.c3.im = sigma * r[5];

                (sd).c2.c1.re = sigma * r[6];
                (sd).c2.c1.im = sigma * r[7];
                (sd).c2.c2.re = sigma * r[8];
                (sd).c2.c2.im = sigma * r[9];
                (sd).c2.c3.re = sigma * r[10];
                (sd).c2.c3.im = sigma * r[11];

                (sd).c3.c1.re = sigma * r[12];
                (sd).c3.c1.im = sigma * r[13];
                (sd).c3.c2.re = sigma * r[14];
                (sd).c3.c2.im = sigma * r[15];
                (sd).c3.c3.re = sigma * r[16];
                (sd).c3.c3.im = sigma * r[17];

                (sd).c4.c1.re = sigma * r[18];
                (sd).c4.c1.im = sigma * r[19];
                (sd).c4.c2.re = sigma * r[20];
                (sd).c4.c2.im = sigma * r[21];
                (sd).c4.c3.re = sigma * r[22];
                (sd).c4.c3.im = sigma * r[23];

                index_lex_to_3d<L2, L3>(ix, x1, x2, x3);

                ix = index_global(x0, x1, x2, x3);
                setSpinor_dble(ix, s, &sd);
            }
        }
    }
}

__global__ void random_x0_kernel(int x0, spinor_field_dble *sd, double sigma, rlx_state_field state, int *is_all,
                                 double *rd_all) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    rlx_state_t st;
    if (ix >= NRANLUX) { return; }
    get_state(ix, state, &st);
    for (int i = ix; i < L1 * L2 * L3; i += NRANLUX) {
        loc_random_x0_gpu(i, x0, sd, sigma, is_all + ix * 16, rd_all + 48 * ix, &st);
    }
    set_state(ix, state, &st);
}

void random_x0_gpu(int x0, int icom, spinor_field_dble *sd, double sigma) {
    random_x0_kernel<<<(NRANLUX + 63) / 64, 64>>>(x0, sd, sigma, *get_state_d(), get_is_all(), get_rd_all());
}

__global__ void random_sd_kernel(int vol, spinor_field_dble *sd, double sigma, rlx_state_field state, int *is_all,
                                 double *rd_all) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    rlx_state_t st;
    if (ix >= NRANLUX) { return; }

    get_state(ix, state, &st);
    for (int i = ix; i < vol; i += NRANLUX) {
        loc_random_sd_gpu(i, sd, sigma, is_all + 16 * ix, rd_all + 48 * ix, &st);
    }
    set_state(ix, state, &st);
}

void random_slice_gpu(int x0, spinor_field_dble *sd, double sigma) {
    random_x0_kernel<<<(NRANLUX + 63) / 64, 64>>>(x0, sd, sigma, *get_state_d(), get_is_all(), get_rd_all());
}

void random_sd_gpu(int vol, int icom, spinor_field_dble *sd, double sigma) {
    random_sd_kernel<<<(NRANLUX + 63) / 64, 64>>>(vol, sd, sigma, *get_state_d(), get_is_all(), get_rd_all());
}
