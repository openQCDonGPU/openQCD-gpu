
/*******************************************************************************
*
* File unorm_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Programs related to the uniform norm of spinor fields.
*
*   float unorm_gpu(int vol, int icom, spinor_field *s)
*     Returns the uniform norm of the single-precision spinor field s. The
*     norm is maximized over all MPI processes if (and only if) icom=1.
*
*   double unorm_dble_gpu(int vol, int icom, spinor_field_dble *s)
*     Returns the uniform norm of the spinor_field_dble s. The
*     norm is maximized over all MPI processes if (and only if) icom=1.
*
*  template <typename T> static __global__ void loc_unorm(int vol, const T *__restrict__ s, double *__restrict__ r)
*     Computes the max squared norm of a spinor field s of type T per block.
*     r is the array of output indexed per block.
*
* The uniform norm of a spinor field psi(x) is defined by
*
*   ||psi||_oo = max_x{||psi(x)||},
*
* where ||s|| denotes the 2-norm of the spinor s.
*
* All programs in this module operate on spinor fields, whose base address
* is passed through the arguments. The length of the arrays is specified by
* the parameter vol.
*
*
*******************************************************************************/

#define UNORM_C

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
extern "C" {
#include "utils.h"
}
#include "su3.h"
#include "data_gpu.h"
#include "gpu.h"
#include "global.h"
#include "linalg_gpu.h"
#include "nthread_gpu.h"
#include <cuda.h>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_reduce.cuh>

/*Defines a structure (max_double) that acts like a function to compare two doubles and return the larger one.*/
struct max_double {
    __host__ __device__ __forceinline__ double operator()(const double &a, const double &b) const {
        return (a > b) ? a : b;
    }
};

template <typename T> static __global__ void loc_unorm(int vol, const T *__restrict__ s, double *__restrict__ r) {
    double nrm, ns;
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    T q;
    const T *sm;

    typedef cub::BlockReduce<double, NTHREAD_GPU> BlockReduce;
    __shared__ typename BlockReduce::TempStorage tmp_storage;

    if (ix >= vol) { return; }
    nrm = 0.0;
    sm = s + vol;

    for (; s < sm; s += blockDim.x * gridDim.x) {
        ns = 0.0;
#pragma unroll
        for (int i = 0; i < 12; i++) {
            q = s[i * VOLUME + ix];
            ns += q.re * q.re + q.im * q.im;
        }
        if (ns > nrm) { nrm = ns; }
    }

    __syncthreads();
    ns = BlockReduce(tmp_storage).Reduce(nrm, max_double());

    if (threadIdx.x == 0) { r[blockIdx.x] = ns; }
}

double unorm_dble_gpu(int vol, int icom, spinor_field_dble *s) {
    double mxn, nrm;
    size_t n = (vol + NTHREAD - 1) / NTHREAD_GPU / 16;
    if (n == 0) { n = 1; }
    static void *d_temp_float = nullptr;
    void *d_tmp_storage = nullptr;
    static size_t tmp_storage_bytes = 0;
    static double *res;
    static size_t inits = 0, initv = 0;

    /*alloc intermediate result*/
    if (inits < n) {
        cudaMalloc(&res, (n + 1) * sizeof(double));
        inits = n;
    }

    /*determine size for cub*/
    cub::DeviceReduce::Max(d_tmp_storage, tmp_storage_bytes, res, res + n, n);

    if (initv < tmp_storage_bytes) {
        cudaError_t err;
        if (initv > 0) { cudaFree(d_temp_float); }
        initv = tmp_storage_bytes;
        err = cudaMalloc(&d_temp_float, tmp_storage_bytes);
        error_check(err);
    }

    loc_unorm<spinor_field_dble><<<n, NTHREAD_GPU>>>(vol, s, res);

    if (n > 1) {
        cub::DeviceReduce::Max(d_temp_float, tmp_storage_bytes, res, res + n, n);
        cudaMemcpy(&mxn, res + n, sizeof(double), cudaMemcpyDeviceToHost);
    } else {
        cudaMemcpy(&mxn, res, sizeof(double), cudaMemcpyDeviceToHost);
    }

    if ((NPROC > 1) && (icom != 0)) {
        nrm = mxn;
        MPI_Allreduce(&nrm, &mxn, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    }

    return sqrt(mxn);
}

float unorm_gpu(int vol, int icom, spinor_field *s) {
    double mxn, nrm;
    size_t n = (vol + NTHREAD - 1) / NTHREAD_GPU / 16;
    static void *d_temp_float = nullptr;
    void *d_tmp_storage = nullptr;
    static size_t tmp_storage_bytes = 0;
    static double *res;
    static size_t inits = 0, initv = 0;

    if (n == 0) { n = 1; }

    /*alloc intermediate result*/
    if (inits < n) {
        cudaMalloc(&res, (n + 1) * sizeof(double));
        inits = n;
    }

    /*determine size for cub*/
    cub::DeviceReduce::Max(d_tmp_storage, tmp_storage_bytes, res, res + n, n);

    if (initv < tmp_storage_bytes) {
        cudaError_t err;
        if (initv > 0) { cudaFree(d_temp_float); }
        initv = tmp_storage_bytes;

        err = cudaMalloc(&d_temp_float, tmp_storage_bytes);
        error_check(err);
    }

    loc_unorm<spinor_field><<<n, NTHREAD_GPU>>>(vol, s, res);

    if (n > 1) {
        cub::DeviceReduce::Max(d_temp_float, tmp_storage_bytes, res, res + n, n);
        cudaMemcpy(&mxn, res + n, sizeof(double), cudaMemcpyDeviceToHost);
    } else {
        cudaMemcpy(&mxn, res, sizeof(double), cudaMemcpyDeviceToHost);
    }

    if ((NPROC > 1) && (icom != 0)) {
        nrm = mxn;
        MPI_Allreduce(&nrm, &mxn, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    }

    return sqrt(mxn);
}
