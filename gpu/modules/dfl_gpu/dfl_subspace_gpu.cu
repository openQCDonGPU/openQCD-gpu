
/*******************************************************************************
*
* File dfl_subspace_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
*               2022-2024 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Basic programs related to the deflation subspace.
*
*
*
*  void dfl_subspace_gpu(spinor_field **mds)
*    Build (or refresh) a block-local, Gram-Schmidt orthonormal basis of size
*    Ns_GPU for the deflation subspace on the GPU and record the associated
*    per-block projection coefficients in the vector fields returned by vflds_gpu().
*
* template <int B0, int B1, int B2, int B3>
*  global static void blk_spinor_orthogonalize_gpu(int shift, const spinor_field *mds1, complex *sp, spinor_field *mds2)
*  Kernel: Perform a single Gram-Schmidt orthogonalization step on the DFL_BLOCKS grid.
*  For each block and parity, compute the complex inner product
*  sp_b = <mds1_b, mds2_b> (sum over all spin-color components and sites inside the block "b"),
*  store sp_b in the coefficient array sp, and update
*  mds2_b = mds2_b - sp_b * mds1_b  (here the "b" identifies the block index).
*
* template <int B0, int B1, int B2, int B3>
* global static void blk_spinor_normalize_gpu(int shift, complex *sp, spinor_field *mds1)
*   Kernel: Normalizes a spinor field block-wise on the DFL_BLOCKS grid:
*   n_b = |mds1_b| = sqrt(<mds1_b, mds1_b>),
*   write ns_b to the array sp and scales mds1_b = mds1_b / n_b  (here the "b" identifies the block index).
*
* Any spinor field in the deflation subspace is a linear combination of the
* basis elements on the blocks. The associated complex coefficients form a
* vector field of the type described in vflds_gpu/vflds_gpu.cu. Such fields are thus
* in one-to-one correspondence with the deflation modes. In particular, the
* deflation subspace contains the global spinor fields from which it was
* created by the program dfl_subspace().
*
* The program dfl_subspace_gpu() allocates the DFL_BLOCKS block grid if it is
* not already allocated.
*
* The programs dfl_subspace_gpu()
* is assumed to be called by the OpenMP master thread on all MPI processes
* simultaneously.
*
*******************************************************************************/

extern "C" {
#include "utils.h"
#include "vflds.h"
#include "dfl.h"
#include "flags_gpu.h"
#include "su3.h"
#include "global.h"
#include "sflds.h"
#include "sw_term.h"
#include "random.h"
#include "sums_gpu.h"
}
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <omp.h>
#include "flags.h"
#include "utils.h"
#include "sflds.h"
#include "vflds.h"
#include "linalg.h"
#include "block.h"
#include "dfl.h"
#include "global.h"

#include <cuda_runtime.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

#include "gpu.h"
#include "gpu_geometry.cuh"
#include "utils_gpu.h"
#include "dfl_gpu.h"
#include "vfields_gpu.h"
#include "linalg_gpu.h"
#include "sap_gpu.h"
#include "random_gpu.h"
#include "little_gpu.h"
#include "ranlxd_device.hu"
#include <cub/block/block_reduce.cuh>
#include "access_gpu.cuh"
#include "su3_linalg_gpu.h"
#include "nthread_gpu.h"

template <int B0, int B1, int B2, int B3>
__global__ static void blk_spinor_orthogonalize_gpu(int shift, const spinor_field *mds1, complex *sp, spinor_field *mds2) {
    int ix;

    int i0;

    int i1 = blockIdx.y;

    complex z;

    spin_t rs1, rs2;
    float2 f2, f2b;
    typedef cub::BlockReduce<float2, NTHREAD_DFL> BlockReduce2;
    __shared__ typename BlockReduce2::TempStorage tmp_storage;
    __shared__ float zsre, zsim;

    if (blockIdx.y >= DFLVOLUME / 2) { i1 += (shift - 1) * DFLVOLUME / 2; }

    z.re = 0;
    z.im = 0;
    for (ix = threadIdx.x; ix < B0 * B1 * B2 * B3; ix += blockDim.x) {
        bool even;
        i0 = neighbor_blk_lex_eo_global0<B0, B1, B2, B3>(ALL_PTS, (int)blockIdx.y, ix, even);

        loadSpinor(i0, mds1, &rs1.s);
        loadSpinor(i0, mds2, &rs2.s);

        z.re += _vector_prod_re(rs1.s.c1, rs2.s.c1) + _vector_prod_re(rs1.s.c2, rs2.s.c2) +
                _vector_prod_re(rs1.s.c3, rs2.s.c3) + _vector_prod_re(rs1.s.c4, rs2.s.c4);
        z.im += _vector_prod_im(rs1.s.c1, rs2.s.c1) + _vector_prod_im(rs1.s.c2, rs2.s.c2) +
                _vector_prod_im(rs1.s.c3, rs2.s.c3) + _vector_prod_im(rs1.s.c4, rs2.s.c4);
    }

    f2 = make_float2(z.re, z.im);
    __syncthreads();
    f2b = BlockReduce2(tmp_storage).Reduce(f2, sum_f2());
    if (threadIdx.x == 0) {
        zsre = f2b.x;
        zsim = f2b.y;
        sp[i1].re = zsre;
        sp[i1].im = zsim;
    }
    __syncthreads();

    z.re = -zsre;
    z.im = -zsim;

    for (ix = threadIdx.x; ix < B0 * B1 * B2 * B3; ix += blockDim.x) {
        bool even;
        i0 = neighbor_blk_lex_eo_global0<B0, B1, B2, B3>(ALL_PTS, (int)blockIdx.y, ix, even);
        loadSpinor(i0, mds1, &rs1.s);
        loadSpinor(i0, mds2, &rs2.s);

        _vector_mulc_assign(rs2.s.c1, z, rs1.s.c1);
        _vector_mulc_assign(rs2.s.c2, z, rs1.s.c2);
        _vector_mulc_assign(rs2.s.c3, z, rs1.s.c3);
        _vector_mulc_assign(rs2.s.c4, z, rs1.s.c4);
        setSpinor(i0, mds2, &rs2.s);
    }
}

template <int B0, int B1, int B2, int B3>
__global__ static void blk_spinor_normalize_gpu(int shift, complex *sp, spinor_field *mds1) {
    int ix;
    int i0;
    int i1 = blockIdx.y;

    float z = 0.;

    __shared__ float zs;

    spin_t rs1;
    float fb;
    typedef cub::BlockReduce<float, NTHREAD_DFL> BlockReduce;

    __shared__ typename BlockReduce::TempStorage tmp_storage;

    if (blockIdx.y >= DFLVOLUME / 2) { i1 += (shift - 1) * DFLVOLUME / 2; }
    if (blockIdx.y >= DFLVOLUME) { return; }

    for (ix = threadIdx.x; ix < B0 * B1 * B2 * B3; ix += blockDim.x) {
        bool even;
        i0 = neighbor_blk_lex_eo_global0<B0, B1, B2, B3>(ALL_PTS, (int)blockIdx.y, ix, even);

        loadSpinor(i0, mds1, &rs1.s);

        z += _vector_prod_re(rs1.s.c1, rs1.s.c1) + _vector_prod_re(rs1.s.c2, rs1.s.c2) + _vector_prod_re(rs1.s.c3, rs1.s.c3) +
             _vector_prod_re(rs1.s.c4, rs1.s.c4);
    }

    __syncthreads();
    fb = BlockReduce(tmp_storage).Sum(z);

    if (threadIdx.x == 0) {
        sp[i1].re = sqrt(fb);
        sp[i1].im = 0.;
        zs = 1.0 / sp[i1].re;
    }
    __syncthreads();

    z = zs;

    for (ix = threadIdx.x; ix < B0 * B1 * B2 * B3; ix += blockDim.x) {
        bool even;
        i0 = neighbor_blk_lex_eo_global0<B0, B1, B2, B3>(ALL_PTS, (int)blockIdx.y, ix, even);

        loadSpinor(i0, mds1, &rs1.s);

        _vector_mul_assign(rs1.s.c1, z);
        _vector_mul_assign(rs1.s.c2, z);
        _vector_mul_assign(rs1.s.c3, z);
        _vector_mul_assign(rs1.s.c4, z);

        setSpinor(i0, mds1, &rs1.s);
    }
}

void dfl_subspace_gpu(spinor_field **mds) {
    int i, j;
    spinor_field **lmds = get_dfl_subspace_spinor_gpu();

    complex **vs_gpu;

    vs_gpu = vflds_gpu() + Ns_GPU;

    set_v2zero_gpu(1, vs_gpu[0]);

    for (i = 0; i < Ns_GPU; i++) {
        assign_s2s_gpu(VOLUME, mds[i], lmds[i]);

        for (j = 0; j < i; j++) {
            blk_spinor_orthogonalize_gpu<DFLBS0, DFLBS1, DFLBS2, DFLBS3>
                <<<dim3(1, DFLVOLUME, 1), NTHREAD_DFL>>>(Ns_GPU, lmds[j], vs_gpu[i] + j * DFLVOLUME / 2, lmds[i]);
        }

        blk_spinor_normalize_gpu<DFLBS0, DFLBS1, DFLBS2, DFLBS3>
            <<<dim3(1, DFLVOLUME, 1), NTHREAD_DFL>>>(Ns_GPU, vs_gpu[i] + i * DFLVOLUME / 2, lmds[i]);
    }

    set_flags_gpu(ERASED_AW_GPU);
    set_flags_gpu(ERASED_AWHAT_GPU);
}
