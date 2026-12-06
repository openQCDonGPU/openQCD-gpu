
/*******************************************************************************
*
* File sflds_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2021-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*
* void copy_spinor2host(spinor_field *s, spinor *r)
*  Downloads single-precision device/GPU spinor_field to host/CPU buffer and converts to openQCD layout.
*
* void copy_spinor2host_dble(spinor_field_dble *s, spinor_dble *r)
*  Downloads souble-precision device/GPU spinor_field_dble to host/CPU buffer and converts to openQCD layout.
*
* void copy_spinor2device(spinor *s, spinor_field *r)
*  Converts openQCD single-precision layout to device spinor_field layout and uploads to device/GPU.
*
* void copy_spinor2device_dble(spinor_dble *s, spinor_field_dble *r)
*  Converts openQCD double-precision layout to device spinor_field layout and uploads to device/GPU.
*
* void assign_sd2sap(spinor_field *s, spinor_field *r)
*  Host launcher mapping global layout s to SAP block layout r (with optional temporal BC handling).
*
* void assign_sap2sd(spinor_field *s, spinor_field *r)
*  Host launcher mapping SAP block layout s to global layout r (with optional temporal BC handling).
*
* __host__ void bnd_s2zero_gpu(spinor_field *s)
* Host wrapper computing BC flags and zeroing single-precision spinors on time boundaries.
*
* __host__ void bnd_sd2zero_gpu(spinor_field_dble *s)
* Host wrapper computing BC flags and zeroing double-precision spinors on time boundaries.
*
*  _host__ static void alloc_spinor_host(spinor_field **r)
*  Allocates CPU host memory for a single-precision spinor_field of size VOLUME.
*
* __host__ static void free_spinor_host(spinor_field *r)
*  Frees host memory previously allocated for a single-precision spinor_field.
*
* __host__ static void alloc_spinor_dble_host(spinor_field_dble **r)
*  Allocates CPU host memory for a double-precision spinor_field of size VOLUME.
*
* __host__ static void free_spinor_dble_host(spinor_field_dble *r)
*  Frees host memory previously allocated for a double-precision spinor_field.
*
* __host__ static void copy_field2spinor_dble(spinor_field_dble *r, spinor_dble *s)
*  Copies spinors from spinor_field_dble (device/global) layout to openQCD double-precision layout.
*
* __host__ static void copy_field2spinor(spinor *s, spinor_field *r)
*  Copies spinors from spinor_field (device/global) layout to openQCD single-precision layout.
*
* __host__ static void copy_spinor2field(spinor *s, spinor_field *r)
*  Copies spinors from openQCD single-precision layout into spinor_field (device/global) field layout.
*
* __host__ static void copy_spinor2field_dble(spinor_dble *s, spinor_field_dble *r)
*  Copies spinors from openQCD double-precision layout into spinor_field_dble (device/global) field layout.
*
* template <int B0, int B1, int B2, int B3>
* static __global__ void assign_sd_global2blk(int vol, spinor_field *s, spinor_field *r)
*  Kernel, Reorders from global lattice index to SAP block even/odd lexicographic index and writes to r.
*
* template <int B0, int B1, int B2, int B3>
* static __global__ void assign_sd_global2blk_bc(int vol, spinor_field *s, spinor_field *r, int offset, int bc)
*  Kernel, As assign_sd_global2blk, and in addition enforces temporal boundary conditions: zeros halos per bc/offset.
*
* template <int B0, int B1, int B2, int B3>
* static __global__ void assign_sd_blk2global_kernel(int vol, spinor_field *s, spinor_field *r)
*  Kernel, Reorders from SAP block even/odd lexicographic index back to global lattice index.
*
* template <int B0, int B1, int B2, int B3>
* static __global__ void assign_sd_blk2global_kernel_bc(int vol, spinor_field *s, spinor_field *r, int offset, int bc)
* Kernel, As assign_sd_blk2global_kernel, and in addition enforces temporal BC: zeros sites at t-boundaries per bc/offset.
*
* template <typename TF> static __global__ void bnd_s2zero_kernel(int vol, TF *s, bool iu, bool id)
*  Kernel: Zeros spinors at temporal boundaries t=0 and/or t=L0-1 depending on boundary flags.
*
*
*******************************************************************************/

extern "C" {
#include "utils.h"
#include "flags.h"
}
#include "data_gpu.h"
#include "gpu.h"
#include "su3.h"
#include "uflds.h"
#include "lattice.h"
#include "cuda.h"

#include "global.h"
#include "nthread_gpu.h"
#include "gpu_geometry.cuh"
#include "access_gpu.cuh"

__host__ static void alloc_spinor_host(spinor_field **r) {
    cudaError_t err;
    err = cudaMallocHost((void **)r, VOLUME * sizeof(spinor));
    error_check(err);
}

__host__ static void free_spinor_host(spinor_field *r) {
    cudaError_t err;
    err = cudaFreeHost((void *)r);
    error_check(err);
}

__host__ static void alloc_spinor_dble_host(spinor_field_dble **r) {
    cudaError_t err;
    err = cudaMallocHost((void **)r, VOLUME * sizeof(spinor_dble));
    error_check(err);
}

__host__ static void free_spinor_dble_host(spinor_field_dble *r) {
    cudaError_t err;
    err = cudaFreeHost(r);
    error_check(err);
}

__host__ static void copy_field2spinor_dble(spinor_field_dble *r, spinor_dble *s) {
    int x[4], ix0, ix1;

    for (x[0] = 0; x[0] < L0; x[0]++) {
        for (x[1] = 0; x[1] < L1; x[1]++) {
            for (x[2] = 0; x[2] < L2; x[2]++) {
                for (x[3] = 0; x[3] < L3; x[3]++) {
                    ix0 = ipt[x[3] + L3 * x[2] + L2 * L3 * x[1] + L1 * L2 * L3 * x[0]];
                    ix1 = index_global(x[0], x[1], x[2], x[3]);
                    loadSpinor_dble(ix1, r, s + ix0);
                }
            }
        }
    }
}

__host__ static void copy_field2spinor(spinor *s, spinor_field *r) {
    int x[4], ix0, ix1;

    for (x[0] = 0; x[0] < L0; x[0]++) {
        for (x[1] = 0; x[1] < L1; x[1]++) {
            for (x[2] = 0; x[2] < L2; x[2]++) {
                for (x[3] = 0; x[3] < L3; x[3]++) {
                    ix0 = ipt[x[3] + L3 * x[2] + L2 * L3 * x[1] + L1 * L2 * L3 * x[0]];
                    ix1 = index_global(x[0], x[1], x[2], x[3]);
                    loadSpinor(ix1, r, s + ix0);
                }
            }
        }
    }
}

__host__ static void copy_spinor2field(spinor *s, spinor_field *r) {
    int x[4], ix0, ix1;

    for (x[0] = 0; x[0] < L0; x[0]++) {
        for (x[1] = 0; x[1] < L1; x[1]++) {
            for (x[2] = 0; x[2] < L2; x[2]++) {
                for (x[3] = 0; x[3] < L3; x[3]++) {
                    ix0 = ipt[x[3] + L3 * x[2] + L2 * L3 * x[1] + L1 * L2 * L3 * x[0]];
                    ix1 = index_global(x[0], x[1], x[2], x[3]);
                    setSpinor(ix1, r, s + ix0);
                }
            }
        }
    }
}

__host__ static void copy_spinor2field_dble(spinor_dble *s, spinor_field_dble *r) {
    int x[4], ix0, ix1;

    for (x[0] = 0; x[0] < L0; x[0]++) {
        for (x[1] = 0; x[1] < L1; x[1]++) {
            for (x[2] = 0; x[2] < L2; x[2]++) {
                for (x[3] = 0; x[3] < L3; x[3]++) {
                    ix0 = ipt[x[3] + L3 * x[2] + L2 * L3 * x[1] + L1 * L2 * L3 * x[0]];
                    ix1 = index_global(x[0], x[1], x[2], x[3]);
                    setSpinor_dble(ix1, r, s + ix0);
                }
            }
        }
    }
}

void copy_spinor2host(spinor_field *s, spinor *r) {
    spinor_field *t;
    cudaError_t err;

    alloc_spinor_host(&t);

    err = cudaMemcpy(t, s, 4 * VOLUME * sizeof(su3_vector), cudaMemcpyDeviceToHost);
    error_check(err);

    copy_field2spinor(r, t);

    free_spinor_host(t);
}

void copy_spinor2host_dble(spinor_field_dble *s, spinor_dble *r) {
    spinor_field_dble *t;
    cudaError_t err;

    alloc_spinor_dble_host(&t);

    err = cudaMemcpy(t, s, 4 * VOLUME * sizeof(su3_vector_dble), cudaMemcpyDeviceToHost);
    error_check(err);

    copy_field2spinor_dble(t, r);

    free_spinor_dble_host(t);
}

void copy_spinor2device(spinor *s, spinor_field *r) {
    spinor_field *t;
    cudaError_t err;
    alloc_spinor_host(&t);
    copy_spinor2field(s, t);

    err = cudaMemcpy(r, t, 4 * VOLUME * sizeof(su3_vector), cudaMemcpyHostToDevice);
    error_check(err);

    free_spinor_host(t);
}

void copy_spinor2device_dble(spinor_dble *s, spinor_field_dble *r) {
    spinor_field_dble *t;
    cudaError_t err;
    alloc_spinor_dble_host(&t);
    copy_spinor2field_dble(s, t);

    err = cudaMemcpy(r, t, 4 * VOLUME * sizeof(su3_vector_dble), cudaMemcpyHostToDevice);
    error_check(err);

    free_spinor_dble_host(t);
}

template <int B0, int B1, int B2, int B3>
static __global__ void assign_sd_global2blk(int vol, spinor_field *s, spinor_field *r) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int ig, x0, x1, x2, x3;
    spinor tmp;
    if (ix >= vol) { return; }

    index_blk_lex_eo_to_4d<B0, B1, B2, B3>(ix, x0, x1, x2, x3);
    ig = index_global(x0, x1, x2, x3);

    loadSpinor(ig, s, &tmp);
    setSpinor(ix, r, &tmp);
}

template <int B0, int B1, int B2, int B3>
static __global__ void assign_sd_global2blk_bc(int vol, spinor_field *s, spinor_field *r, int offset, int bc) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int ig, x0, x1, x2, x3;
    spinor tmp;
    if (ix >= vol) { return; }

    index_blk_lex_eo_to_4d<B0, B1, B2, B3>(ix, x0, x1, x2, x3);
    ig = index_global(x0, x1, x2, x3);

    x0 += offset;

    if ((x0 == 0) || (x0 == (NPROC0 * L0 - 1))) {
        zeroSpinor(ix, r);
    } else {
        loadSpinor(ig, s, &tmp);
        setSpinor(ix, r, &tmp);
    }
}

void assign_sd2sap(spinor_field *s, spinor_field *r) {
    int bc = bc_type();
    if (bc == 3) {
        assign_sd_global2blk<SAPBS0, SAPBS1, SAPBS2, SAPBS3>
            <<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(VOLUME, s, r);
    } else {
        assign_sd_global2blk_bc<SAPBS0, SAPBS1, SAPBS2, SAPBS3>
            <<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(VOLUME, s, r, cpr[0] * L0, bc);
    }
}

template <int B0, int B1, int B2, int B3>
static __global__ void assign_sd_blk2global_kernel(int vol, spinor_field *s, spinor_field *r) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int ig, x0, x1, x2, x3;
    spinor tmp;

    if (ix >= vol) { return; }

    index_blk_lex_eo_to_4d<B0, B1, B2, B3>(ix, x0, x1, x2, x3);
    ig = index_global(x0, x1, x2, x3);

    loadSpinor(ix, s, &tmp);
    setSpinor(ig, r, &tmp);
}

template <int B0, int B1, int B2, int B3>
static __global__ void assign_sd_blk2global_kernel_bc(int vol, spinor_field *s, spinor_field *r, int offset, int bc) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int ig, x0, x1, x2, x3;
    spinor tmp;

    if (ix >= vol) { return; }

    index_blk_lex_eo_to_4d<B0, B1, B2, B3>(ix, x0, x1, x2, x3);
    ig = index_global(x0, x1, x2, x3);

    x0 += offset;

    if ((x0 == 0) || (x0 == (NPROC0 * L0 - 1))) {
        zeroSpinor(ig, r);
    } else {
        loadSpinor(ix, s, &tmp);
        setSpinor(ig, r, &tmp);
    }
}

void assign_sap2sd(spinor_field *s, spinor_field *r) {
    int bc = bc_type();
    if (bc == 3) {
        assign_sd_blk2global_kernel<SAPBS0, SAPBS1, SAPBS2, SAPBS3>
            <<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(VOLUME, s, r);
    } else {
        assign_sd_blk2global_kernel_bc<SAPBS0, SAPBS1, SAPBS2, SAPBS3>
            <<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(VOLUME, s, r, cpr[0] * L0, bc);
    }
}

template <typename TF> static __global__ void bnd_s2zero_kernel(int vol, TF *s, bool iu, bool id) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int x0, x1, x2, x3;
    if (ix >= vol) { return; }
    index_global_inv(ix, x0, x1, x2, x3);

    if ((x0 == 0 && !id) || (x0 == L0 - 1 && !iu)) { zeroSpinor<TF, VOLUME>(ix, s); }
}

__host__ void bnd_s2zero_gpu(spinor_field *s) {
    int bc = bc_type();
    bool iu = !((bc == 0) && (cpr[0] == NPROC0 - 1));
    bool id = !((bc != 3) && (cpr[0] == 0));

    bnd_s2zero_kernel<<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(VOLUME, s, iu, id);
}

__host__ void bnd_sd2zero_gpu(spinor_field_dble *s) {
    int bc = bc_type();

    if (bc == 3) { return; }

    bool iu = !((bc == 0) && (cpr[0] == NPROC0 - 1));
    bool id = !((bc != 3) && (cpr[0] == 0));

    bnd_s2zero_kernel<<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(VOLUME, s, iu, id);
}
