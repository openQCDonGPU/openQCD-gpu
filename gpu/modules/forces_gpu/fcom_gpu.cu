/*******************************************************************************
*
* File fcom_gpu.cu
*
* Copyright (C) 2024 Antonio Rago and  Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Communication of the boundary force field.
*
* In the positive directions the force links on the exterior boundary,
* perpendicular to the surface are communicated to the neighbors and added
* to the local fields.
* These force variables will be stored in the fourth component of the
* frc_t structure provided by get_force_device().
*
* The offsets for the surfaces are
* 0 -> 0
* 1 -> 3*FACE0
* 2 -> 3*(FACE0+FACE1)
* 3 -> 3*(FACE0+FACE1+FACE2)
* where we first have all FACEX links in the first perpendicular direction,
* followed by the second and thrid direction
* They can be loaded with loadSU3_dble<FACEX>.
*
*   static void init_frc(void)
*     Allocates the GPU force-field storage and lays out its five
*     components in one contiguous device allocation.
*
*   template <int nu, int face> static __global__ void add_bndry(frc_t f, su3_alg_field_dble *buf)
*     Adds one received exterior face to the three force-link directions
*     perpendicular to nu.
*
*   void add_bnd_frc_gpu()
*     Waits for the half-force halo exchange and launches the direction-specific
*     add_bndry kernels for nonempty faces.
*
*   frc_t get_force_field()
*     Returns the allocated GPU force-field descriptor.
*
*   void __global__ set_f2z(double *f)
*     Sets every real component of the GPU force-field allocation to zero.
*
*   void set_frc2zero_gpu()
*     Ensures the force storage exists and launches set_f2z on it.
*
*******************************************************************************/
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
extern "C" {
#include "utils.h"
}
#include "su3.h"
#include "forces_gpu.h"
#include "global.h"
#include "data_gpu.h"
#include "gpu_geometry.cuh"
#include "access_gpu.cuh"
#include "gpu.h"
#include "nthread_gpu.h"
#include "global.h"

static int init = 0;
static frc_t frc;

static void init_frc(void) {
    cudaError_t err;

    if (init == 0) {
        init = 1;
        err = cudaMalloc(&(frc.f[0]), (4 * VOLUME + 3 * BNDRY / 2) * sizeof(su3_alg_dble));
        error_check(err);
        for (int i = 1; i < 5; i++) {
            frc.f[i] = frc.f[i - 1] + VOLUME * sizeof(su3_alg_dble) / sizeof(*(frc.f[0]));
        }
    }
}
template <int nu, int face> static __global__ void add_bndry(frc_t f, su3_alg_field_dble *buf) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int x[4], mu;

    if (ix >= face) { return; }

    surface_point<nu, 0>(ix, x[0], x[1], x[2], x[3]);

    int iy = index_global(x[0], x[1], x[2], x[3]);
    int iz = surface_to_lex(nu, x[0], x[1], x[2], x[3]);

    mu = 0;
    for (int dir = 0; dir < 3; dir++) {
        if (mu == nu) { mu++; }

        for (int k = 0; k < 8; k++) {
            f.f[mu][iy + k * VOLUME] += buf[iz + k * face];
        }
        mu++;
        buf += face * sizeof(su3_alg_dble) / sizeof(*buf);
    }
}

void add_bnd_frc_gpu() {
    su3_alg_field_dble *buf;
    frc_t f = get_force_field();
    constexpr int ff[] = { FACE0, FACE1, FACE2, FACE3 };

#if NPROC > 1
    cudaDeviceSynchronize();

    mpi_HaloExc_start(EXCH_FRC_FIELD_HALF_DBLE);

    mpi_HaloExc_wait(EXCH_FRC_FIELD_HALF_DBLE);
    cudaDeviceSynchronize();

    for (int i = 0; i < 4; i++) {
        if (ff[i] > 0) {
            buf = (su3_alg_field_dble *)(mpi_HaloExc_rcvbuffer_dir(EXCH_FRC_FIELD_HALF_DBLE, 2 * i));
            switch (i) {
            case 0:
                add_bndry<0, FACE0><<<(FACE0 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(f, buf);
                break;
            case 1:
                add_bndry<1, FACE1><<<(FACE1 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(f, buf);
                break;
            case 2:
                add_bndry<2, FACE2><<<(FACE2 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(f, buf);
                break;
            case 3:
                add_bndry<3, FACE3><<<(FACE3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(f, buf);
                break;
            }
        }
    }
#endif
}

frc_t get_force_field() {
    if (0 == init) { init_frc(); }
    return frc;
}

void __global__ set_f2z(double *f) {
    for (int ix = blockDim.x * blockIdx.x + threadIdx.x; ix < 8 * (4 * VOLUME + 3 * (BNDRY / 2));
         ix += blockDim.x * gridDim.x) {
        f[ix] = 0.0;
    }
}

void set_frc2zero_gpu() {
    if (init == 0) { init_frc(); }
    set_f2z<<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(frc.f[0]);
}
