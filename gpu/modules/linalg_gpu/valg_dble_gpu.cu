/*******************************************************************************
*
* File valg_dble_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Generic linear algebra routines for double-precision complex fields.
*
* static __global__ void loc_vprod_dble(int n, complex_dble *v, complex_dble *w, complex_qflt *res)
*       Kernel, Computes the dot product between two complex vectors v and w of length n in quadruple precision.
*       Performs a block-wide reduction and stores the result in *res
*
*   complex_qflt vprod_dble_gpu(int n, int icom, complex_dble *v, complex_dble *w)
*     Returns the scalar product of the n-vectors v and w.
*
*
* All these programs operate on complex n-vectors whose base addresses are
* passed through the arguments. The length n of the arrays is specified by
* the parameter n and the meaning of the parameter icom is explained in
* the file sflds/README.icom.
*
*******************************************************************************/

#define VALG_DBLE_C

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
extern "C" {
#include "utils.h"
}
#include "qflt_gpu.hu"
#include "vfields_gpu.h"
#include "cub/block/block_reduce.cuh"
#include "global.h"
#include "nthread_gpu.h"

/*functor (function object) performs complex number addition, where the components are stored in quadruple-precision format */
struct sum_cqflt {
    __host__ __device__ __forceinline__ complex_qflt operator()(const complex_qflt &a, const complex_qflt &b) const {
        complex_qflt c;
        add_qflt_gpu(a.re.q, b.re.q, c.re.q);
        add_qflt_gpu(a.im.q, b.im.q, c.im.q);
        return c;
    }
};

static __global__ void loc_vprod_dble(int n, complex_dble *v, complex_dble *w, complex_qflt *res) {
    double *qsm[2];
    int ix = threadIdx.x;
    complex_qflt cqsm;
    complex_dble smz, *vm, *vb;

    typedef cub::BlockReduce<complex_qflt, NTHREAD_VALG> BlockReduceQflt;
    __shared__ typename BlockReduceQflt::TempStorage temp_storage;

    qsm[0] = cqsm.re.q;
    qsm[1] = cqsm.im.q;

    qsm[0][0] = 0.0;
    qsm[0][1] = 0.0;
    qsm[1][0] = 0.0;
    qsm[1][1] = 0.0;
    v += ix;
    w += ix;
    vm = v + n;

    for (vb = v; vb < vm;) {
        vb += 32;
        if (vb > vm) { vb = vm; }
        smz.re = 0.0;
        smz.im = 0.0;

        for (; v < vb; v++) {
            smz.re += ((*v).re * (*w).re + (*v).im * (*w).im);
            smz.im += ((*v).re * (*w).im - (*v).im * (*w).re);
            w += 1;
        }

        acc_qflt_gpu(smz.re, qsm[0]);
        acc_qflt_gpu(smz.im, qsm[1]);
    }

    __syncthreads();
    cqsm = BlockReduceQflt(temp_storage).Reduce(cqsm, sum_cqflt());
    if (threadIdx.x == 0) { *res = cqsm; }

    return;
}

complex_qflt vprod_dble_gpu(int n, int icom, complex_dble *v, complex_dble *w) {
    double *qsmm[2];
    complex_qflt *qsmg;
    complex_qflt cqsm;

    // Allocate device memory for result
    cudaMalloc(&qsmg, sizeof(complex_qflt));

    // Initialize cqsm to zero on host
    cqsm.re.q[0] = 0.0;
    cqsm.re.q[1] = 0.0;
    cqsm.im.q[0] = 0.0;
    cqsm.im.q[1] = 0.0;

    // Copy initialized cqsm to device
    cudaMemcpy(qsmg, &cqsm, sizeof(complex_qflt), cudaMemcpyHostToDevice);

    // Launch kernel to compute product, writing result to device memory
    loc_vprod_dble<<<1, NTHREAD_VALG>>>(n, v, w, qsmg);

    // Copy result back to host
    cudaMemcpy(&cqsm, qsmg, sizeof(complex_qflt), cudaMemcpyDeviceToHost);

    // If multiple processes and odd icom bit, do global sum on host data
    if ((NPROC > 1) && (icom & 0x1)) {
        qsmm[0] = cqsm.re.q;
        qsmm[1] = cqsm.im.q;
        global_qsum(2, qsmm, qsmm);
    }

    // Free device memory
    cudaFree(qsmg);

    return cqsm;
}
