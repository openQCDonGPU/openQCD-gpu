/*******************************************************************************
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* File plaq_sum_gpu.cu
*
* This module computes the global plaquette sum of the double precision gauge
* field on the GPU. The plaquette value is obtained by evaluating all oriented
*
*  __global__ void print_one_link(links_dble_t lks)
*     Prints one device gauge link for diagnostic use.
*
*  template <int nthread> global void one_plaq(links_dble_t lks, double *res)
*     Computes the contribution to the plaquette sum from all sites in the local sublattice on the GPU.
*     The link field lks must be fully up to date on the device including halo regions.
*
*   double plaq_sum_dble_gpu(int icom)
*      Computes the plaquette sum in double precision using GPU kernels and optionally performs an MPI global reduction.
*
*
********************************************************************************/

#include "gpu_geometry.cuh"
#include "access_gpu.cuh"
#include "data_gpu.h"
#include "global.h"
#include "cub/block/block_reduce.cuh"
#include "su3.h"
#include "gpu.h"
#include "nthread_gpu.h"
#include "su3_func_gpu.cuh"

__global__ void print_one_link(links_dble_t lks) {
    su3_dble u[4];
    int x[4];
    x[0] = 31;
    x[1] = 31;
    x[2] = 0;
    x[3] = 2;
    //load_plaq(x, 0, lks, u);

    //    get_link_mu<1>(lks, x, 0, u + 3);

    int s = x[0] * L2 * L3 + x[2] * L3 + x[3];

    loadSU3_dble<FACE1>(s, lks.u[4] + 3 * FACE0 * SU3_FIELD_SIZE, u + 3);

    printf(" (%lf %lf) (%lf %lf) (%lf %lf)\n (%lf %lf) (%lf %lf) (%lf %lf)\n (%lf %lf) (%lf %lf) (%lf %lf)\n", u[3].c11.re,
           u[3].c11.im, u[3].c12.re, u[3].c12.im, u[3].c13.re, u[3].c13.im, u[3].c21.re, u[3].c21.im, u[3].c22.re, u[3].c22.im,
           u[3].c23.re, u[3].c23.im, u[3].c31.re, u[3].c31.im, u[3].c32.re, u[3].c32.im, u[3].c33.re, u[3].c33.im);
}

template <int nthread> __global__ void one_plaq(links_dble_t lks, double *res) {
    su3_dble u[4], wd1, wd2;
    int x[4];
    double sum = 0, sm;

    typedef cub::BlockReduce<double, nthread> BlockReduce;
    __shared__ typename BlockReduce::TempStorage tmp_storage;

    for (int ix = threadIdx.x; ix < CBLK0 * CBLK1 * CBLK2 * CBLK3; ix += blockDim.x) {
        index_blk_lex_eo_to_4d<CBLK0, CBLK1, CBLK2, CBLK3>(blockIdx.y * CBLK0 * CBLK1 * CBLK2 * CBLK3 + ix, x[0], x[1], x[2],
                                                           x[3]);
        for (int n = 0; n < 6; n++) {
            load_plaq(x, n, lks, u);
            su3xsu3(u + 0, u + 1, &wd1);
            su3dagxsu3dag(u + 3, u + 2, &wd2);
            cm3x3_retr(&wd1, &wd2, &sm);
            sum += sm;
        }
    }
    __syncthreads();
    double p = BlockReduce(tmp_storage).Sum(sum);

    if (threadIdx.x == 0) { atomicAdd(res, p); }
}

double plaq_sum_dble_gpu(int icom) {
    links_dble_t lks = get_links_dble_device();
    double *res, p = 0.0;
    cudaError_t err;
    cudaMalloc(&res, sizeof(double));
    cudaMemcpy(res, &p, sizeof(double), cudaMemcpyHostToDevice);
    one_plaq<NTHREAD_GPU><<<dim3(1, VOLUME / (CBLK0 * CBLK1 * CBLK2 * CBLK3), 1), NTHREAD_GPU>>>(lks, res);

    err = cudaMemcpy(&p, res, sizeof(double), cudaMemcpyDeviceToHost);
    error_check(err);

    if (NPROC > 1 && icom == 1) { global_dsum(&p, 1); }

    return p;
}
