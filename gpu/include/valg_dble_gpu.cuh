/*******************************************************************************
*
* File valg_dble_gpu.cuh
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Device kernels for linear algebra on complex (blocked) vector fields.
*
* Kernels (__global__):
*
*   template <int vol, int N_elem>
*   __global__ void vmul_double_gpu_eo_kernel(complex_dble *vout, const complex_dble *A, const complex_dble *vin)
*     Applies the per-block N_elem x N_elem matrix field A to the
*     even half of the vector field vin, writing the result to vout.
*
*   template <typename T, int tvol, int N_elem>
*   static __global__ void vprodN_kernel_l(int vol, int nvec, T *chi0, T *chi, complex_dble *res)
*     Computes the nvec scalar products (chi[i], chi0), i=0..nvec-1,
*     using a block reduction (one Krylov vector per CUDA block), and writes
*     them to res.
*
*   template <int tvol, int N_elem>
*   static __global__ void mulcN_kernel_gpu_minus(int vol, int n, complex *y, complex *x, complex_dble *a)
*     Subtracts the linear combination sum_i a[i]*x[i] from the
*     single-precision field y in place.
*
*   template <int tvol, int N_elem>
*   static __global__ void mulcN_kernel_gpu_minus_dble(int vol, int n, complex_dble *y, complex_dble *x, complex_dble *a)
*     Is the double-precision version of mulcN_kernel_gpu_minus.
*
*
*******************************************************************************/
#ifndef VALG_GPU_CUH
#define VALG_GPU_CUH

#ifndef SU3_H
#include "su3.h"
#endif
#include "gpu.h"
#include "cmat_gpu.cuh"
#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
#include "nthread_gpu.h"
#include "sums_gpu.h"

template <int vol, int N_elem>
__global__ void vmul_double_gpu_eo_kernel(complex_dble *__restrict__ vout, const complex_dble *__restrict__ A,
                                          const complex_dble *__restrict__ vin) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    complex_dble aws[N_elem * N_elem];
    complex_dble vec_in[N_elem];
    complex_dble vec_out[N_elem];

    if (ix < vol / 2) {
        load_cstruct_gpu<complex_dble, vol, N_elem * N_elem>(ix, A, aws);

        load_cstruct_gpu<complex_dble, vol, N_elem>(ix, vin, vec_in);

        cmat_vec_dble_gpu(N_elem, aws, vec_in, vec_out);

        write_cstruct_gpu<complex_dble, vol, N_elem>(ix, vec_out, vout);
    }
}

template <typename T, int tvol, int N_elem>
static __global__ void vprodN_kernel_l(int vol, int nvec, const T *__restrict__ chi0, const T *__restrict__ chi,
                                       complex_dble *res) {
    T vm, vi;

    int ivec = blockIdx.x;
    typedef cub::BlockReduce<double2, NTHREAD_GPU> BlockReduce;
    __shared__ typename BlockReduce::TempStorage tmp_storage;
    double2 tmp;

    tmp.x = tmp.y = 0;

    for (int ix = threadIdx.x; ix < vol; ix += blockDim.x) {
        vm = chi0[ix];
        vi = chi[ix + N_elem * tvol * ivec];
        tmp.x += vi.re * vm.re + vi.im * vm.im;
        tmp.y += vi.re * vm.im - vi.im * vm.re;
    }
    tmp = BlockReduce(tmp_storage).Reduce(tmp, sum_d2());

    if (threadIdx.x == 0) {
        res[ivec].re = tmp.x;
        res[ivec].im = tmp.y;
    }
}

template <int tvol, int N_elem>
static __global__ void mulcN_kernel_gpu_minus(int vol, int n, complex *y, complex *x, complex_dble *a) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= vol) { return; }

    for (; ix < vol; ix += blockDim.x * gridDim.x) {
        complex yy = y[ix];
        for (int i = 0; i < n; i++) {
            complex_dble z = a[i];
            complex_dble w;
            w.re = x[ix + N_elem * tvol * i].re;
            w.im = x[ix + N_elem * tvol * i].im;

            yy.re -= (z.re * w.re - z.im * w.im);
            yy.im -= (z.re * w.im + z.im * w.re);
        }
        y[ix] = yy;
    }
}

template <int tvol, int N_elem>
static __global__ void mulcN_kernel_gpu_minus_dble(int vol, int n, complex_dble *y, complex_dble *x, complex_dble *a) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= vol) { return; }

    for (; ix < vol; ix += blockDim.x * gridDim.x) {
        complex_dble yy = y[ix];
        for (int i = 0; i < n; i++) {
            complex_dble z = a[i];
            complex_dble w = x[ix + N_elem * tvol * i];

            yy.re -= (z.re * w.re - z.im * w.im);
            yy.im -= (z.re * w.im + z.im * w.re);
        }
        y[ix] = yy;
    }
}

#endif
