/*******************************************************************************
*
* File Aw_com_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Computation of the contributions of hopping terms of the little Dirac operator.
*
*
*   __host__ void Aw_hop_bulk_gpu(int dir, complex_dble **Aw, spinor_field **sl)
*     Computes the hopping terms of the double-precision little Dirac
*     operator for every link that is not shared by multiple nodes.
*
*   __host__ void Aw_hop_send_gpu(int dir, spinor_field **mds)
*     Fill the send buffers for the evaluation of the hopping terms of the double-precision little Dirac
*     operator for every link that is shared by multiple nodes in direction +-dir, with 0<=dir<4.
*
*    __host__ void Aw_hop_rcv_gpu(int dir, spinor_field **mds)
*     Evaluation the hopping terms of the double-precision little Dirac
*     operator for every link that is shared by multiple nodes in direction +-dir, with 0<=dir<4.
*
*    __device__ static void fill_blk_bndry1(int ix0, spinor_field *s, weyl *buf)
*    __device__ static void fill_blk_bndry0(int ix0, spinor_field *s, su3_field *u, weyl *buf)
*    __device__ static void fill_blk_bndry3(int ix0, spinor_field *s, weyl *buf)
*    __device__ static void fill_blk_bndry2(int ix0, spinor_field *s, su3_field *u, weyl *buf)
*    __device__ static void fill_blk_bndry5(int ix0, spinor_field *s, weyl *buf)
*    __device__ static void fill_blk_bndry4(int ix0, spinor_field *s, su3_field *u, weyl *buf)
*    __device__ static void fill_blk_bndry7(int ix0, spinor_field *s, weyl *buf)
*    __device__ static void fill_blk_bndry6(int ix0, spinor_field *s, su3_field *u, weyl *buf)
*    Device functions, fill the send buffer for the evaluation the hopping terms of the double-precision little Dirac
*    The naming convetion is as follow:
*          fill_bndry0 reads the field on the x0=L0-1 face and sends in direction +x
*          fill_bndry1 reads the field on the x0=0 face and send in direction -x
*
*    template <int dir> __global__ static void fill_blk_bndry(int l, spinor_field *s, su3_field *ufl, weyl *snd)
*    Kernel, fill the send buffers snd in both +- dir from the spinor s and the gauge field ufl
*
*    __global__ static void add_blk_bndry0(complex_dble *Aw, spinor_field *s, weyl *buf)
*    __global__ static void add_blk_bndry1(complex_dble *Aw, spinor_field *s, su3_field *ufl, weyl *buf)
*    __global__ static void add_blk_bndry2(complex_dble *Aw, spinor_field *s, weyl *buf)
*    __global__ static void add_blk_bndry3(complex_dble *Aw, spinor_field *s, su3_field *ufl, weyl *buf)
*    __global__ static void add_blk_bndry4(complex_dble *Aw, spinor_field *s, weyl *buf)
*    __global__ static void add_blk_bndry5(complex_dble *Aw, spinor_field *s, su3_field *ufl, weyl *buf)
*    __global__ static void add_blk_bndry6(complex_dble *Aw, spinor_field *s, weyl *buf)
*    __global__ static void add_blk_bndry7(complex_dble *Aw, spinor_field *s, su3_field *ufl, weyl *buf)
*    Kernel functions, followind a send buffer the routine adds the hopping terms of the double-precision little Dirac from buf
*    combined with the approriate spinor_field s and su3_field *ufl to evaluate the Aw field.
*    The naming convetion is as follow:
*          add_blk_bndry0 writes the contribution to A on the  x0=0 face
*          add_blk_bndry1 writes the contribution to A on the  x0=L0 face
*
*
*
* template <int B0, int B1, int B2, int B3>
* __global__ static void add_blk_bulk_p0(complex_dble *Aw, complex_dble *Awnn, su3_field *umu,
*                                        const spinor_field __restrict__ *sl, const spinor_field __restrict__ *sk, bool iu)
* template <int B0, int B1, int B2, int B3>
* __global__ static void add_blk_bulk_p1(complex_dble *Aw, complex_dble *Awnn, su3_field *umu,
*                                        const spinor_field __restrict__ *sl, const spinor_field __restrict__ *sk)
* template <int B0, int B1, int B2, int B3>
* __global__ static void add_blk_bulk_p2(complex_dble *Aw, complex_dble *Awnn, su3_field *umu,
*                                        const spinor_field __restrict__ *sl, const spinor_field __restrict__ *sk)
* template <int B0, int B1, int B2, int B3>
* __global__ static void add_blk_bulk_p3(complex_dble *Aw, complex_dble *Awnn, su3_field *umu,
*                                        const spinor_field __restrict__ *sl, const spinor_field __restrict__ *sk)
*    Kernel, adds the bulk hopping terms of the double-precision little Dirac in positive direction to the field A in positive and negative dir
*    The naming convetion is as follow:
*      add_blk_bulk_p0 evaluates the contribution to A[0] and A[1]
*
*
* The program is assumed to be called on all MPI processes simultaneously.
*
*
*******************************************************************************/

#include <math.h>
#include <stdio.h>
extern "C" {
#include "utils.h"
#include "flags.h"
}
#include "su3.h"
#include "global.h"
#include "data_gpu.h"
#include "gpu_geometry.cuh"
#include "access_gpu.cuh"
#include "sums_gpu.h"
#include "nthread_gpu.h"
#include "utils_gpu.h"
#include "gpu.h"
#include "dfl_gpu.h"
#include "linalg_gpu.h"

#include <cub/block/block_reduce.cuh>

#ifdef DOUBLE_AW
using su3_field_aw_t = su3_field_dble;
using spinor_aw_t = spinor_dble;
using su3_aw_t = su3_dble;
using su3_vector_aw_t = su3_vector_dble;
#else
using su3_field_aw_t = su3_field;
using spinor_aw_t = spinor;
using su3_aw_t = su3;
using su3_vector_aw_t = su3_vector;
#endif

static int hfaces[4] = { FACE0, FACE1, FACE2, FACE3 };

__device__ static void fill_blk_bndry1(int ix0, spinor_field *s, weyl *buf) {
    register spinor r;
    weyl chi;
    int x1, x2, x3, ix;

    index_lex_to_3d<L2, L3>(ix0, x1, x2, x3);
    ix = index_global(0, x1, x2, x3);
    loadSpinor(ix, s, &r);

    _vector_add(chi.c1, r.c1, r.c3);
    _vector_add(chi.c2, r.c2, r.c4);

    buf[ix0] = chi;
}

__device__ static void fill_blk_bndry0(int ix0, spinor_field *s, su3_field_aw_t *u, weyl *buf) {
    register spinor_aw_t r;
    su3_aw_t U;
    su3_vector_aw_t psi;

    weyl chi;

    int x1, x2, x3, ix;

    index_lex_to_3d<L2, L3>(ix0, x1, x2, x3);
    ix = index_global(L0 - 1, x1, x2, x3);

#ifdef DOUBLE_AW
    loadSpinor_flt_to_dble(ix, s, &r);
    loadSU3_dble(ix, u, &U);
#else
    loadSpinor(ix, s, &r);
    loadSU3(ix, u, &U);
#endif

    _vector_sub(psi, r.c1, r.c3);
    _su3_inverse_multiply(chi.c1, U, psi);

    _vector_sub(psi, r.c2, r.c4);
    _su3_inverse_multiply(chi.c2, U, psi);

    buf[ix0] = chi;
}

__device__ static void fill_blk_bndry3(int ix0, spinor_field *s, weyl *buf) {
    register spinor r;
    weyl chi;
    int x0, x2, x3, ix;

    index_lex_to_3d<L2, L3>(ix0, x0, x2, x3);

    ix = index_global(x0, 0, x2, x3);

    loadSpinor(ix, s, &r);
    _vector_i_add(chi.c1, r.c1, r.c4);
    _vector_i_add(chi.c2, r.c2, r.c3);

    buf[ix0] = chi;
}

__device__ static void fill_blk_bndry2(int ix0, spinor_field *s, su3_field_aw_t *u, weyl *buf) {
    register spinor_aw_t r;
    su3_aw_t U;
    su3_vector_aw_t psi;

    weyl chi;
    int x0, x2, x3, ix = ix0;

    index_lex_to_3d<L2, L3>(ix0, x0, x2, x3);
    ix = index_global(x0, L1 - 1, x2, x3);
#ifdef DOUBLE_AW
    loadSpinor_flt_to_dble(ix, s, &r);
    loadSU3_dble(ix, u, &U);
#else
    loadSpinor(ix, s, &r);
    loadSU3(ix, u, &U);
#endif
    _vector_i_sub(psi, r.c1, r.c4);
    _su3_inverse_multiply(chi.c1, U, psi);

    _vector_i_sub(psi, r.c2, r.c3);
    _su3_inverse_multiply(chi.c2, U, psi);

    buf[ix0] = chi;
}

__device__ static void fill_blk_bndry5(int ix0, spinor_field *s, weyl *buf) {
    register spinor r;
    weyl chi;
    int x0, x1, x3, ix;

    index_lex_to_3d<L1, L3>(ix0, x0, x1, x3);

    ix = index_global(x0, x1, 0, x3);

    loadSpinor(ix, s, &r);

    _vector_add(chi.c1, r.c1, r.c4);
    _vector_sub(chi.c2, r.c2, r.c3);

    buf[ix0] = chi;
}

__device__ static void fill_blk_bndry4(int ix0, spinor_field *s, su3_field_aw_t *u, weyl *buf) {
    register spinor_aw_t r;
    su3_aw_t U;
    su3_vector_aw_t psi;

    weyl chi;
    int x0, x1, x3, ix;

    index_lex_to_3d<L1, L3>(ix0, x0, x1, x3);
    ix = index_global(x0, x1, L2 - 1, x3);

#ifdef DOUBLE_AW
    loadSpinor_flt_to_dble(ix, s, &r);
    loadSU3_dble(ix, u, &U);
#else
    loadSpinor(ix, s, &r);
    loadSU3(ix, u, &U);
#endif
    _vector_sub(psi, r.c1, r.c4);
    _su3_inverse_multiply(chi.c1, U, psi);

    _vector_add(psi, r.c2, r.c3);
    _su3_inverse_multiply(chi.c2, U, psi);

    buf[ix0] = chi;
}

__device__ static void fill_blk_bndry7(int ix0, spinor_field *s, weyl *buf) {
    register spinor r;
    weyl chi;
    int x0, x1, x2, ix;

    index_lex_to_3d<L1, L2>(ix0, x0, x1, x2);
    ix = index_global(x0, x1, x2, 0);

    loadSpinor(ix, s, &r);
    _vector_i_add(chi.c1, r.c1, r.c3);
    _vector_i_sub(chi.c2, r.c2, r.c4);

    buf[ix0] = chi;
}

__device__ static void fill_blk_bndry6(int ix0, spinor_field *s, su3_field_aw_t *u, weyl *buf) {
    register spinor_aw_t r;
    su3_aw_t U;
    su3_vector_aw_t psi;

    weyl chi;
    int x0, x1, x2, ix;

    index_lex_to_3d<L1, L2>(ix0, x0, x1, x2);
    ix = index_global(x0, x1, x2, L3 - 1);

#ifdef DOUBLE_AW
    loadSpinor_flt_to_dble(ix, s, &r);
    loadSU3_dble(ix, u, &U);
#else
    loadSpinor(ix, s, &r);
    loadSU3(ix, u, &U);
#endif
    _vector_i_sub(psi, r.c1, r.c3);
    _su3_inverse_multiply(chi.c1, U, psi);

    _vector_i_add(psi, r.c2, r.c4);
    _su3_inverse_multiply(chi.c2, U, psi);

    buf[ix0] = chi;
}

__global__ static void add_blk_bndry0(complex_dble *Aw, spinor_field *s, weyl *buf) {
    register spinor_aw_t r;

    weyl chi;
    int x1, x2, x3, ib1, ib2, ib3, iy, ic;
    int ix, bid;
    complex_dble z0;
    double2 d2, d2b;
    typedef cub::BlockReduce<double2, NTHREAD_DFL2> BlockReduce2;
    __shared__ typename BlockReduce2::TempStorage tmp_storage2;

    index_lex_to_3d<DFLB2, DFLB3>(blockIdx.y, ib1, ib2, ib3);
    ic = (ib1 + ib2 + ib3) % 2;

    bid = blockIdx.y / 2 + ic * DFLVOLUME / 2 * Ns_GPU * Ns_GPU;
    z0.re = z0.im = 0.0;
    for (ix = threadIdx.x; ix < DFLBS1 * DFLBS2 * DFLBS3; ix += blockDim.x) {
        index_lex_to_3d<DFLBS2, DFLBS3>(ix, x1, x2, x3);

        x1 += ib1 * DFLBS1;
        x2 += ib2 * DFLBS2;
        x3 += ib3 * DFLBS3;

        chi = buf[x3 + L3 * x2 + L3 * L2 * x1];

        iy = index_global(0, x1, x2, x3);

#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(iy, s, &r);
#else
        loadSpinor(iy, s, &r);
#endif

        z0.re += (_vector_prod_re((r).c1, (chi).c1) + _vector_prod_re((r).c2, (chi).c2)) -
                 (_vector_prod_re((r).c3, (chi).c1) + _vector_prod_re((r).c4, (chi).c2));
        z0.im += (_vector_prod_im((r).c1, (chi).c1) + _vector_prod_im((r).c2, (chi).c2)) -
                 (_vector_prod_im((r).c3, (chi).c1) + _vector_prod_im((r).c4, (chi).c2));
    }

    __syncthreads();

    d2 = make_double2(z0.re, z0.im);
    d2b = BlockReduce2(tmp_storage2).Reduce(d2, sum_d2());
    if (threadIdx.x == 0) {
        Aw[bid].re = -0.5 * d2b.x;
        Aw[bid].im = -0.5 * d2b.y;
    }
}
__global__ static void add_blk_bndry1(complex_dble *Aw, spinor_field *s, su3_field_aw_t *ufl, weyl *buf) {
    register spinor_aw_t r;
    su3_aw_t U;
    su3_vector_aw_t psi;

    weyl chi;
    int x1, x2, x3, ib1, ib2, ib3, iy, ic;
    int ix, bid;
    complex_dble z0;
    double2 d2, d2b;
    typedef cub::BlockReduce<double2, NTHREAD_DFL2> BlockReduce2;
    __shared__ typename BlockReduce2::TempStorage tmp_storage2;

    index_lex_to_3d<DFLB2, DFLB3>(blockIdx.y, ib1, ib2, ib3);

    ic = (DFLB0 - 1 + ib1 + ib2 + ib3) % 2;

    bid = ((DFLB0 - 1) * DFLB1 * DFLB2 * DFLB3 + ib1 * DFLB2 * DFLB3 + ib2 * DFLB3 + ib3) / 2 +
          ic * DFLVOLUME / 2 * Ns_GPU * Ns_GPU;

    z0.re = z0.im = 0.0;

    for (ix = threadIdx.x; ix < DFLBS1 * DFLBS2 * DFLBS3; ix += blockDim.x) {
        index_lex_to_3d<DFLBS2, DFLBS3>(ix, x1, x2, x3);

        x1 += ib1 * DFLBS1;
        x2 += ib2 * DFLBS2;
        x3 += ib3 * DFLBS3;

        chi = buf[x3 + L3 * x2 + L3 * L2 * x1];

        iy = index_global(L0 - 1, x1, x2, x3);
#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(iy, s, &r);
        loadSU3_dble(iy, ufl, &U);
#else
        loadSpinor(iy, s, &r);
        loadSU3(iy, ufl, &U);
#endif

        _su3_multiply(psi, U, chi.c1);

        z0.re += (_vector_prod_re((r).c1, psi) + _vector_prod_re((r).c3, psi));
        z0.im += (_vector_prod_im((r).c1, psi) + _vector_prod_im((r).c3, psi));

        _su3_multiply(psi, U, chi.c2);

        z0.re += (_vector_prod_re((r).c2, psi) + _vector_prod_re((r).c4, psi));
        z0.im += (_vector_prod_im((r).c2, psi) + _vector_prod_im((r).c4, psi));
    }
    __syncthreads();

    d2 = make_double2(z0.re, z0.im);
    d2b = BlockReduce2(tmp_storage2).Reduce(d2, sum_d2());
    if (threadIdx.x == 0) {
        Aw[bid].re = -0.5 * d2b.x;
        Aw[bid].im = -0.5 * d2b.y;
    }
}
__global__ static void add_blk_bndry2(complex_dble *Aw, spinor_field *s, weyl *buf) {
    register spinor_aw_t r;

    weyl chi;
    int x0, x2, x3, ib0, ib2, ib3, iy, ic;
    int ix, bid;
    complex_dble z0;
    double2 d2, d2b;
    typedef cub::BlockReduce<double2, NTHREAD_DFL2> BlockReduce2;
    __shared__ typename BlockReduce2::TempStorage tmp_storage2;

    index_lex_to_3d<DFLB2, DFLB3>(blockIdx.y, ib0, ib2, ib3);

    ic = (ib0 + ib2 + ib3) % 2;

    bid = ((ib0 * DFLB1 * DFLB2 * DFLB3 + ib2 * DFLB3 + ib3) / 2 + ic * DFLVOLUME / 2 * Ns_GPU * Ns_GPU);
    z0.re = z0.im = 0.0;

    for (ix = threadIdx.x; ix < DFLBS0 * DFLBS2 * DFLBS3; ix += blockDim.x) {
        index_lex_to_3d<DFLBS2, DFLBS3>(ix, x0, x2, x3);

        x0 += ib0 * DFLBS0;
        x2 += ib2 * DFLBS2;
        x3 += ib3 * DFLBS3;

        chi = buf[x3 + L3 * x2 + L3 * L2 * x0];

        iy = index_global(x0, 0, x2, x3);
#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(iy, s, &r);
#else
        loadSpinor(iy, s, &r);
#endif
        z0.re += (_vector_prod_re((r).c1, (chi).c1) + _vector_prod_re((r).c2, (chi).c2)) -
                 (_vector_prod_im((r).c3, (chi).c2) + _vector_prod_im((r).c4, (chi).c1));
        z0.im += _vector_prod_im((r).c1, (chi).c1) + _vector_prod_im((r).c2, (chi).c2) + _vector_prod_re((r).c3, (chi).c2) +
                 _vector_prod_re((r).c4, (chi).c1);
    }

    __syncthreads();

    d2 = make_double2(z0.re, z0.im);
    d2b = BlockReduce2(tmp_storage2).Reduce(d2, sum_d2());
    if (threadIdx.x == 0) {
        Aw[bid].re = -0.5 * d2b.x;
        Aw[bid].im = -0.5 * d2b.y;
    }
}

__global__ static void add_blk_bndry3(complex_dble *Aw, spinor_field *s, su3_field_aw_t *ufl, weyl *buf) {
    register spinor_aw_t r;
    su3_aw_t U;
    su3_vector_aw_t psi;
    weyl chi;
    int x0, x2, x3, ib0, ib2, ib3, iy, ic;
    int ix, bid;
    complex_dble z0;
    double2 d2, d2b;
    typedef cub::BlockReduce<double2, NTHREAD_DFL2> BlockReduce2;
    __shared__ typename BlockReduce2::TempStorage tmp_storage2;

    index_lex_to_3d<DFLB2, DFLB3>(blockIdx.y, ib0, ib2, ib3);

    ic = (ib0 + DFLB1 - 1 + ib2 + ib3) % 2;

    bid = ((ib0 * DFLB1 * DFLB2 * DFLB3 + (DFLB1 - 1) * DFLB2 * DFLB3 + ib2 * DFLB3 + ib3) / 2 +
           ic * DFLVOLUME / 2 * Ns_GPU * Ns_GPU);

    z0.re = z0.im = 0.0;

    for (ix = threadIdx.x; ix < DFLBS0 * DFLBS2 * DFLBS3; ix += blockDim.x) {
        index_lex_to_3d<DFLBS2, DFLBS3>(ix, x0, x2, x3);

        x0 += ib0 * DFLBS0;
        x2 += ib2 * DFLBS2;
        x3 += ib3 * DFLBS3;

        chi = buf[x3 + L3 * x2 + L3 * L2 * x0];

        iy = index_global(x0, L1 - 1, x2, x3);
#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(iy, s, &r);
        loadSU3_dble(iy, ufl, &U);
#else
        loadSpinor(iy, s, &r);
        loadSU3(iy, ufl, &U);
#endif
        _su3_multiply(psi, U, chi.c1);

        z0.re += (_vector_prod_re((r).c1, psi) + _vector_prod_im((r).c4, psi));
        z0.im += (_vector_prod_im((r).c1, psi) - (_vector_prod_re((r).c4, psi)));

        _su3_multiply(psi, U, chi.c2);

        z0.re += (_vector_prod_re((r).c2, psi) + _vector_prod_im((r).c3, psi));
        z0.im += (_vector_prod_im((r).c2, psi) - (_vector_prod_re((r).c3, psi)));
    }
    __syncthreads();

    d2 = make_double2(z0.re, z0.im);
    d2b = BlockReduce2(tmp_storage2).Reduce(d2, sum_d2());
    if (threadIdx.x == 0) {
        Aw[bid].re = -0.5 * d2b.x;
        Aw[bid].im = -0.5 * d2b.y;
    }
}

__global__ static void add_blk_bndry4(complex_dble *Aw, spinor_field *s, weyl *buf) {
    register spinor_aw_t r;
    weyl chi;
    int x0, x1, x3, ib0, ib1, ib3, iy, ic;
    int ix, bid;
    complex_dble z0;
    double2 d2, d2b;
    typedef cub::BlockReduce<double2, NTHREAD_DFL2> BlockReduce2;
    __shared__ typename BlockReduce2::TempStorage tmp_storage2;

    index_lex_to_3d<DFLB1, DFLB3>(blockIdx.y, ib0, ib1, ib3);

    ic = (ib0 + ib1 + ib3) % 2;

    bid = (ib0 * DFLB1 * DFLB2 * DFLB3 + ib1 * DFLB2 * DFLB3 + ib3) / 2 + ic * DFLVOLUME / 2 * Ns_GPU * Ns_GPU;
    z0.re = z0.im = 0.0;

    for (ix = threadIdx.x; ix < DFLBS0 * DFLBS1 * DFLBS3; ix += blockDim.x) {
        index_lex_to_3d<DFLBS1, DFLBS3>(ix, x0, x1, x3);

        x0 += ib0 * DFLBS0;
        x1 += ib1 * DFLBS1;
        x3 += ib3 * DFLBS3;

        chi = buf[x3 + L3 * x1 + L3 * L1 * x0];

        iy = index_global(x0, x1, 0, x3);
#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(iy, s, &r);
#else
        loadSpinor(iy, s, &r);
#endif
        z0.re += _vector_prod_re((r).c1, (chi).c1) + _vector_prod_re((r).c2, (chi).c2) + _vector_prod_re((r).c3, (chi).c2) -
                 (_vector_prod_re((r).c4, (chi).c1));
        z0.im += _vector_prod_im((r).c1, (chi).c1) + _vector_prod_im((r).c2, (chi).c2) + _vector_prod_im((r).c3, (chi).c2) -
                 (_vector_prod_im((r).c4, (chi).c1));
    }

    __syncthreads();

    d2 = make_double2(z0.re, z0.im);
    d2b = BlockReduce2(tmp_storage2).Reduce(d2, sum_d2());
    if (threadIdx.x == 0) {
        Aw[bid].re = -0.5 * d2b.x;
        Aw[bid].im = -0.5 * d2b.y;
    }
}

__global__ static void add_blk_bndry5(complex_dble *Aw, spinor_field *s, su3_field_aw_t *ufl, weyl *buf) {
    register spinor_aw_t r;
    su3_aw_t U;
    su3_vector_aw_t psi;
    weyl chi;
    int x0, x1, x3, ib0, ib1, ib3, iy, ic;
    int ix, bid;
    complex_dble z0;
    double2 d2, d2b;

    typedef cub::BlockReduce<double2, NTHREAD_DFL2> BlockReduce2;
    __shared__ typename BlockReduce2::TempStorage tmp_storage2;

    index_lex_to_3d<DFLB1, DFLB3>(blockIdx.y, ib0, ib1, ib3);

    ic = (ib0 + ib1 + DFLB2 - 1 + ib3) % 2;

    bid = (ib0 * DFLB1 * DFLB2 * DFLB3 + ib1 * DFLB2 * DFLB3 + (DFLB2 - 1) * DFLB3 + ib3) / 2 +
          ic * DFLVOLUME / 2 * Ns_GPU * Ns_GPU;

    z0.re = z0.im = 0.0;

    for (ix = threadIdx.x; ix < DFLBS0 * DFLBS1 * DFLBS3; ix += blockDim.x) {
        index_lex_to_3d<DFLBS1, DFLBS3>(ix, x0, x1, x3);

        x0 += ib0 * DFLBS0;
        x1 += ib1 * DFLBS1;
        x3 += ib3 * DFLBS3;

        chi = buf[x3 + L3 * x1 + L3 * L1 * x0];

        iy = index_global(x0, x1, L2 - 1, x3);

#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(iy, s, &r);
        loadSU3_dble(iy, ufl, &U);
#else
        loadSpinor(iy, s, &r);
        loadSU3(iy, ufl, &U);
#endif

        _su3_multiply(psi, U, chi.c1);

        z0.re += _vector_prod_re((r).c1, psi) + _vector_prod_re((r).c4, psi);
        z0.im += _vector_prod_im((r).c1, psi) + _vector_prod_im((r).c4, psi);

        _su3_multiply(psi, U, chi.c2);

        z0.re += _vector_prod_re((r).c2, psi) - (_vector_prod_re((r).c3, psi));
        z0.im += _vector_prod_im((r).c2, psi) - (_vector_prod_im((r).c3, psi));
    }
    __syncthreads();

    d2 = make_double2(z0.re, z0.im);
    d2b = BlockReduce2(tmp_storage2).Reduce(d2, sum_d2());
    if (threadIdx.x == 0) {
        Aw[bid].re = -0.5 * d2b.x;
        Aw[bid].im = -0.5 * d2b.y;
    }
}

__global__ static void add_blk_bndry6(complex_dble *Aw, spinor_field *s, weyl *buf) {
    register spinor_aw_t r;
    weyl chi;
    int x0, x1, x2, ib0, ib1, ib2, iy, ic;
    int ix, bid;
    complex_dble z0;
    double2 d2, d2b;
    typedef cub::BlockReduce<double2, NTHREAD_DFL2> BlockReduce2;
    __shared__ typename BlockReduce2::TempStorage tmp_storage2;

    index_lex_to_3d<DFLB1, DFLB2>(blockIdx.y, ib0, ib1, ib2);
    ic = (ib0 + ib1 + ib2) % 2;

    bid = (ib0 * DFLB1 * DFLB2 * DFLB3 + ib1 * DFLB2 * DFLB3 + ib2 * DFLB3) / 2 + ic * DFLVOLUME / 2 * Ns_GPU * Ns_GPU;
    z0.re = z0.im = 0.0;

    for (ix = threadIdx.x; ix < DFLBS0 * DFLBS1 * DFLBS2; ix += blockDim.x) {
        index_lex_to_3d<DFLBS1, DFLBS2>(ix, x0, x1, x2);

        x0 += ib0 * DFLBS0;
        x1 += ib1 * DFLBS1;
        x2 += ib2 * DFLBS2;

        chi = buf[x2 + L2 * x1 + L2 * L1 * x0];

        iy = index_global(x0, x1, x2, 0);

#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(iy, s, &r);
#else
        loadSpinor(iy, s, &r);
#endif
        z0.re += _vector_prod_re((r).c1, (chi).c1) + _vector_prod_re((r).c2, (chi).c2) - (_vector_prod_im((r).c3, (chi).c1)) +
                 _vector_prod_im((r).c4, (chi).c2);
        z0.im += _vector_prod_im((r).c1, (chi).c1) + _vector_prod_im((r).c2, (chi).c2) + _vector_prod_re((r).c3, (chi).c1) -
                 (_vector_prod_re((r).c4, (chi).c2));
    }

    __syncthreads();

    d2 = make_double2(z0.re, z0.im);
    d2b = BlockReduce2(tmp_storage2).Reduce(d2, sum_d2());
    if (threadIdx.x == 0) {
        Aw[bid].re = -0.5 * d2b.x;
        Aw[bid].im = -0.5 * d2b.y;
    }
}

__global__ static void add_blk_bndry7(complex_dble *Aw, spinor_field *s, su3_field_aw_t *ufl, weyl *buf) {
    register spinor_aw_t r;
    su3_aw_t U;
    su3_vector_aw_t psi;

    weyl chi;
    int x0, x1, x2, ib0, ib1, ib2, iy, ic;
    int ix, bid;
    complex_dble z0;
    double2 d2, d2b;

    typedef cub::BlockReduce<double2, NTHREAD_DFL2> BlockReduce2;
    __shared__ typename BlockReduce2::TempStorage tmp_storage2;

    index_lex_to_3d<DFLB1, DFLB2>(blockIdx.y, ib0, ib1, ib2);

    ic = (ib0 + ib1 + ib2 + DFLB3 - 1) % 2;

    bid = (ib0 * DFLB1 * DFLB2 * DFLB3 + ib1 * DFLB2 * DFLB3 + ib2 * DFLB3 + DFLB3 - 1) / 2 +
          ic * DFLVOLUME / 2 * Ns_GPU * Ns_GPU;

    z0.re = z0.im = 0.0;

    for (ix = threadIdx.x; ix < DFLBS0 * DFLBS1 * DFLBS2; ix += blockDim.x) {
        index_lex_to_3d<DFLBS1, DFLBS2>(ix, x0, x1, x2);

        x0 += ib0 * DFLBS0;
        x1 += ib1 * DFLBS1;
        x2 += ib2 * DFLBS2;

        chi = buf[x2 + L2 * x1 + L2 * L1 * x0];

        iy = index_global(x0, x1, x2, L3 - 1);
#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(iy, s, &r);
        loadSU3_dble(iy, ufl, &U);
#else
        loadSpinor(iy, s, &r);
        loadSU3(iy, ufl, &U);
#endif
        _su3_multiply(psi, U, chi.c1);

        z0.re += _vector_prod_re((r).c1, psi) + _vector_prod_im((r).c3, psi);
        z0.im += _vector_prod_im((r).c1, psi) - (_vector_prod_re((r).c3, psi));

        _su3_multiply(psi, U, chi.c2);

        z0.re += _vector_prod_re((r).c2, psi) - (_vector_prod_im((r).c4, psi));
        z0.im += _vector_prod_im((r).c2, psi) + _vector_prod_re((r).c4, psi);
    }
    __syncthreads();

    d2 = make_double2(z0.re, z0.im);
    d2b = BlockReduce2(tmp_storage2).Reduce(d2, sum_d2());
    if (threadIdx.x == 0) {
        Aw[bid].re = -0.5 * d2b.x;
        Aw[bid].im = -0.5 * d2b.y;
    }
}

template <int dir> __global__ static void fill_blk_bndry(int l, spinor_field *s, su3_field_aw_t *ufl, weyl *snd) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    if (dir == 0) {
        if (ix < FACE0) {
            fill_blk_bndry1(ix, s, snd + (l + Ns_GPU) * FACE0);
        } else if (ix < 2 * FACE0) {
            fill_blk_bndry0(ix - FACE0, s, ufl, snd + l * FACE0);
        }
    } else if (dir == 1) {
        if (ix < FACE1) {
            fill_blk_bndry3(ix, s, snd + (l + Ns_GPU) * FACE1);
        } else if (ix < 2 * FACE1) {
            fill_blk_bndry2(ix - FACE1, s, ufl, snd + l * FACE1);
        }
    } else if (dir == 2) {
        if (ix < FACE2) {
            fill_blk_bndry5(ix, s, snd + (l + Ns_GPU) * FACE2);
        } else if (ix < 2 * FACE2) {
            fill_blk_bndry4(ix - FACE2, s, ufl, snd + l * FACE2);
        }
    } else if (dir == 3) {
        if (ix < FACE3) {
            fill_blk_bndry7(ix, s, snd + (l + Ns_GPU) * FACE3);
        } else if (ix < 2 * FACE3) {
            fill_blk_bndry6(ix - FACE3, s, ufl, snd + l * FACE3);
        }
    }
}

__host__ void Aw_hop_send_gpu(int dir, spinor_field **mds) {
    int bc = bc_type();
    if (hfaces[dir] == 0) { return; }

    weyl *snd_buf = (weyl *)(mpi_HaloExc_sndbuffer_dir(EXCH_DFL_WEYL_DIR_FLT, 2 * dir));
#ifdef DOUBLE_AW
    links_dble_t uf = get_links_dble_device();
#else
    links_t uf = get_links_device();
#endif
    if (dir == 0) {
        if (((cpr[0] == 0) && (bc != 3)) || ((cpr[0] == (NPROC0 - 1)) && (bc == 0))) {
            for (int i = 0; i < Ns_GPU; i++) {
                fill_blk_bndry<0><<<(2 * FACE0 + NTHREAD_DFL2 - 1) / NTHREAD_DFL2, NTHREAD_DFL2>>>(i, mds[i], uf.u[0], snd_buf);
            }
        } else {
            for (int i = 0; i < Ns_GPU; i++) {
                fill_blk_bndry<0><<<(2 * FACE0 + NTHREAD_DFL2 - 1) / NTHREAD_DFL2, NTHREAD_DFL2>>>(i, mds[i], uf.u[0], snd_buf);
            }
        }
    } else if (dir == 1) {
        for (int i = 0; i < Ns_GPU; i++) {
            fill_blk_bndry<1><<<(2 * FACE1 + NTHREAD_DFL2 - 1) / NTHREAD_DFL2, NTHREAD_DFL2>>>(i, mds[i], uf.u[1], snd_buf);
        }
    } else if (dir == 2) {
        for (int i = 0; i < Ns_GPU; i++) {
            fill_blk_bndry<2><<<(2 * FACE2 + NTHREAD_DFL2 - 1) / NTHREAD_DFL2, NTHREAD_DFL2>>>(i, mds[i], uf.u[2], snd_buf);
        }
    } else if (dir == 3) {
        for (int i = 0; i < Ns_GPU; i++) {
            fill_blk_bndry<3><<<(2 * FACE3 + NTHREAD_DFL2 - 1) / NTHREAD_DFL2, NTHREAD_DFL2>>>(i, mds[i], uf.u[3], snd_buf);
        }
    }

    GPU_MPI_PRESYNC();
    mpi_HaloExc_start_dir(EXCH_DFL_WEYL_DIR_FLT, 2 * dir);
    mpi_HaloExc_start_dir(EXCH_DFL_WEYL_DIR_FLT, 2 * dir + 1);
}

__host__ void Aw_hop_rcv_gpu(int dir, complex_dble **Aw, spinor_field **mds) {
    int bc = bc_type();
    if (hfaces[dir] == 0) { return; }

    bool iu = !((bc == 0) && (cpr[0] == NPROC0 - 1));
    bool id = !((bc != 3) && (cpr[0] == 0));

    mpi_HaloExc_wait_dir(EXCH_DFL_WEYL_DIR_FLT, 2 * dir);
    mpi_HaloExc_wait_dir(EXCH_DFL_WEYL_DIR_FLT, 2 * dir + 1);

    GPU_MPI_POSTSYNC();

    weyl *rcv_buf = (weyl *)(mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_WEYL_DIR_FLT, 2 * dir));
#ifdef DOUBLE_AW
    links_dble_t uf = get_links_dble_device();
#else
    links_t uf = get_links_device();
#endif
    if (dir == 0) {
        for (int k = 0; k < Ns_GPU; k++) {
            for (int l = 0; l < Ns_GPU; l++) {
                int kl = (k + Ns_GPU * l) * DFLVOLUME / 2;
                if (id) { add_blk_bndry0<<<dim3(1, DFLFACE0, 1), NTHREAD_DFL2>>>(Aw[0] + kl, mds[l], rcv_buf + k * FACE0); }
                if (iu) {
                    add_blk_bndry1<<<dim3(1, DFLFACE0, 1), NTHREAD_DFL2>>>(Aw[1] + kl, mds[l], uf.u[0],
                                                                           rcv_buf + (k + Ns_GPU) * FACE0);
                }
            }
        }
    } else if (dir == 1) {
        for (int k = 0; k < Ns_GPU; k++) {
            for (int l = 0; l < Ns_GPU; l++) {
                int kl = (k + Ns_GPU * l) * DFLVOLUME / 2;
                add_blk_bndry2<<<dim3(1, DFLFACE1, 1), NTHREAD_DFL2>>>(Aw[2] + kl, mds[l], rcv_buf + k * FACE1);
                add_blk_bndry3<<<dim3(1, DFLFACE1, 1), NTHREAD_DFL2>>>(Aw[3] + kl, mds[l], uf.u[1],
                                                                       rcv_buf + (k + Ns_GPU) * FACE1);
            }
        }
    } else if (dir == 2) {
        for (int k = 0; k < Ns_GPU; k++) {
            for (int l = 0; l < Ns_GPU; l++) {
                int kl = (k + Ns_GPU * l) * DFLVOLUME / 2;
                add_blk_bndry4<<<dim3(1, DFLFACE2, 1), NTHREAD_DFL2>>>(Aw[4] + kl, mds[l], rcv_buf + k * FACE2);
                add_blk_bndry5<<<dim3(1, DFLFACE2, 1), NTHREAD_DFL2>>>(Aw[5] + kl, mds[l], uf.u[2],
                                                                       rcv_buf + (k + Ns_GPU) * FACE2);
            }
        }
    } else if (dir == 3) {
        for (int k = 0; k < Ns_GPU; k++) {
            for (int l = 0; l < Ns_GPU; l++) {
                int kl = (k + Ns_GPU * l) * DFLVOLUME / 2;
                add_blk_bndry6<<<dim3(1, DFLFACE3, 1), NTHREAD_DFL2>>>(Aw[6] + kl, mds[l], rcv_buf + k * FACE3);
                add_blk_bndry7<<<dim3(1, DFLFACE3, 1), NTHREAD_DFL2>>>(Aw[7] + kl, mds[l], uf.u[3],
                                                                       rcv_buf + (k + Ns_GPU) * FACE3);
            }
        }
    }
}

template <int B0, int B1, int B2, int B3>
__global__ static void add_blk_bulk_p0(complex_dble *Aw, complex_dble *Awnn, su3_field_aw_t *umu,
                                       const spinor_field __restrict__ *sl, const spinor_field __restrict__ *sk, bool iu) {
    int iy = blockIdx.y, ic;
    int x0, x1, x2, x3, y0, y1, y2, y3, id, idnn;

    register spinor_aw_t r1, r2;
    register su3_aw_t u;
    complex_dble z0, z1;
    int bid, pbid;
    constexpr int NB0 = L0 / B0;
    constexpr int NB1 = L1 / B1;
    constexpr int NB2 = L2 / B2;
    constexpr int NB3 = L3 / B3;
    constexpr int vol = NB0 * NB1 * NB2 * NB3;

    typedef cub::BlockReduce<oqcd_double4, NTHREAD_DFL2> BlockReduce4;
    __shared__ typename BlockReduce4::TempStorage tmp_storage4;

    oqcd_double4 d4, d4b;
    complex_dble z, w;

    if (iy >= vol) { return; }

    index_4d_to_lex_eo_to_4d<NB0, NB1, NB2, NB3>(iy, y0, y1, y2, y3);

    if ((NPROC0 > 1) && (y0 == NB0 - 1)) { return; }

    ic = (iy >= vol / 2) ? 1 : 0;

    iy = blockIdx.y;

    bid = iy + ic * vol / 2 * (Ns_GPU * Ns_GPU - 1);

    pbid = (((y0 + 1) % NB0) * NB1 * NB2 * NB3 + y1 * NB2 * NB3 + y2 * NB3 + y3) / 2 + (1 - ic) * vol / 2 * Ns_GPU * Ns_GPU;

    z0.re = z0.im = 0.0;
    z1.re = z1.im = 0.0;

    for (int ix = threadIdx.x; ix < B1 * B2 * B3; ix += blockDim.x) {
        index_lex_to_3d<B2, B3>(ix, x1, x2, x3);
        x0 = (y0 + 1) * B0 - 1;
        if (!iu && x0 == L0 - 1) { continue; }
        x1 += y1 * B1;
        x2 += y2 * B2;
        x3 += y3 * B3;

        id = index_global(x0, x1, x2, x3);
        idnn = index_global((x0 + 1) % L0, x1, x2, x3);
#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(idnn, sk, &r2);
        loadSU3_dble(id, umu, &u);
#else
        loadSpinor(idnn, sk, &r2);
        loadSU3(id, umu, &u);
#endif
        _su3_multiply(r1.c1, u, r2.c1);
        _su3_multiply(r1.c2, u, r2.c2);
        _su3_multiply(r1.c3, u, r2.c3);
        _su3_multiply(r1.c4, u, r2.c4);

#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(id, sl, &r2);
#else
        loadSpinor(id, sl, &r2);
#endif

        z0.re += (_vector_prod_re((r2).c1, (r1).c1) + _vector_prod_re((r2).c2, (r1).c2) + _vector_prod_re((r2).c3, (r1).c3) +
                  _vector_prod_re((r2).c4, (r1).c4));
        z0.im += (_vector_prod_im((r2).c1, (r1).c1) + _vector_prod_im((r2).c2, (r1).c2) + _vector_prod_im((r2).c3, (r1).c3) +
                  _vector_prod_im((r2).c4, (r1).c4));
        z1.re -= (_vector_prod_re((r2).c1, (r1).c3) + _vector_prod_re((r2).c2, (r1).c4) + _vector_prod_re((r2).c3, (r1).c1) +
                  _vector_prod_re((r2).c4, (r1).c2));
        z1.im -= (_vector_prod_im((r2).c1, (r1).c3) + _vector_prod_im((r2).c2, (r1).c4) + _vector_prod_im((r2).c3, (r1).c1) +
                  _vector_prod_im((r2).c4, (r1).c2));
    }

    d4 = make_oqcd_double4(z0.re, z0.im, z1.re, z1.im);
    __syncthreads();

    d4b = BlockReduce4(tmp_storage4).Reduce(d4, sum_d4());
    if (threadIdx.x == 0) {
        z.re = -0.5 * (d4b.x - d4b.z);
        z.im = -0.5 * (d4b.y - d4b.w);

        w.re = -0.5 * (d4b.x + d4b.z);
        w.im = 0.5 * (d4b.y + d4b.w);

        Aw[bid].re = z.re;
        Aw[bid].im = z.im;

        Awnn[pbid].re = w.re;
        Awnn[pbid].im = w.im;
    }
}

template <int B0, int B1, int B2, int B3>
__global__ static void add_blk_bulk_p1(complex_dble *Aw, complex_dble *Awnn, su3_field_aw_t *umu,
                                       const spinor_field __restrict__ *sl, const spinor_field __restrict__ *sk) {
    int iy = blockIdx.y;
    int x0, x1, x2, x3, y0, y1, y2, y3, id, idnn, ic;
    register spinor_aw_t r1, r2;
    register su3_aw_t u;

    complex_dble z0, z1;
    int bid, pbid;
    constexpr int NB0 = L0 / B0;
    constexpr int NB1 = L1 / B1;
    constexpr int NB2 = L2 / B2;
    constexpr int NB3 = L3 / B3;
    constexpr int vol = NB0 * NB1 * NB2 * NB3;

    typedef cub::BlockReduce<oqcd_double4, NTHREAD_DFL2> BlockReduce4;
    __shared__ typename BlockReduce4::TempStorage tmp_storage4;

    oqcd_double4 d4, d4b;
    complex_dble z, w;

    if (iy >= vol) { return; }

    index_4d_to_lex_eo_to_4d<NB0, NB1, NB2, NB3>(iy, y0, y1, y2, y3);

    if ((NPROC1 > 1) && (y1 == NB1 - 1)) { return; }

    ic = (iy >= vol / 2) ? 1 : 0;

    iy = blockIdx.y;

    bid = iy + ic * vol / 2 * (Ns_GPU * Ns_GPU - 1);

    pbid = (y0 * NB1 * NB2 * NB3 + ((y1 + 1) % NB1) * NB2 * NB3 + y2 * NB3 + y3) / 2 + (1 - ic) * vol / 2 * Ns_GPU * Ns_GPU;

    z0.re = z0.im = 0.0;
    z1.re = z1.im = 0.0;

    for (int ix = threadIdx.x; ix < DFLBS0 * DFLBS2 * DFLBS3; ix += blockDim.x) {
        index_lex_to_3d<B2, B3>(ix, x0, x2, x3);
        x0 += y0 * B0;
        x1 = (y1 + 1) * B1 - 1;
        x2 += y2 * B2;
        x3 += y3 * B3;
        id = index_global(x0, x1, x2, x3);
        idnn = index_global(x0, (x1 + 1) % L1, x2, x3);
#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(idnn, sk, &r2);
        loadSU3_dble(id, umu, &u);
#else
        loadSpinor(idnn, sk, &r2);
        loadSU3(id, umu, &u);
#endif

        _su3_multiply(r1.c1, u, r2.c1);
        _su3_multiply(r1.c2, u, r2.c2);
        _su3_multiply(r1.c3, u, r2.c3);
        _su3_multiply(r1.c4, u, r2.c4);
#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(id, sl, &r2);
#else
        loadSpinor(id, sl, &r2);
#endif
        z0.re += (_vector_prod_re((r2).c1, (r1).c1) + _vector_prod_re((r2).c2, (r1).c2) + _vector_prod_re((r2).c3, (r1).c3) +
                  _vector_prod_re((r2).c4, (r1).c4));
        z0.im += (_vector_prod_im((r2).c1, (r1).c1) + _vector_prod_im((r2).c2, (r1).c2) + _vector_prod_im((r2).c3, (r1).c3) +
                  _vector_prod_im((r2).c4, (r1).c4));
        z1.re += (_vector_prod_im((r2).c1, (r1).c4) + _vector_prod_im((r2).c2, (r1).c3) - (_vector_prod_im((r2).c3, (r1).c2)) -
                  (_vector_prod_im((r2).c4, (r1).c1)));
        z1.im -= (_vector_prod_re((r2).c1, (r1).c4) + _vector_prod_re((r2).c2, (r1).c3) - (_vector_prod_re((r2).c3, (r1).c2)) -
                  (_vector_prod_re((r2).c4, (r1).c1)));
    }

    d4 = make_oqcd_double4(z0.re, z0.im, z1.re, z1.im);

    __syncthreads();
    d4b = BlockReduce4(tmp_storage4).Reduce(d4, sum_d4());
    if (threadIdx.x == 0) {
        z.re = -0.5 * (d4b.x - d4b.z);
        z.im = -0.5 * (d4b.y - d4b.w);

        w.re = -0.5 * (d4b.x + d4b.z);
        w.im = 0.5 * (d4b.y + d4b.w);

        Aw[bid].re = z.re;
        Aw[bid].im = z.im;

        Awnn[pbid].re = w.re;
        Awnn[pbid].im = w.im;
    }
}

template <int B0, int B1, int B2, int B3>
__global__ static void add_blk_bulk_p2(complex_dble *Aw, complex_dble *Awnn, su3_field_aw_t *umu,
                                       const spinor_field __restrict__ *sl, const spinor_field __restrict__ *sk) {
    int iy = blockIdx.y;
    int x0, x1, x2, x3, y0, y1, y2, y3, id, idnn, ic;
#ifdef DOUBLE_AW
    register spinor_dble r1, r2;
    register su3_dble u;
#else
    register spinor r1, r2;
    register su3 u;
#endif
    complex_dble z0, z1;
    int bid, pbid;
    constexpr int NB0 = L0 / B0;
    constexpr int NB1 = L1 / B1;
    constexpr int NB2 = L2 / B2;
    constexpr int NB3 = L3 / B3;
    constexpr int vol = NB0 * NB1 * NB2 * NB3;

    typedef cub::BlockReduce<oqcd_double4, NTHREAD_DFL2> BlockReduce4;
    __shared__ typename BlockReduce4::TempStorage tmp_storage4;

    oqcd_double4 d4, d4b;
    complex_dble z, w;
    z0.re = z0.im = 0.0;
    z1.re = z1.im = 0.0;

    if (iy >= vol) { return; }

    index_4d_to_lex_eo_to_4d<NB0, NB1, NB2, NB3>(iy, y0, y1, y2, y3);

    if ((NPROC2 > 1) && (y2 == NB2 - 1)) { return; }

    ic = (iy >= vol / 2) ? 1 : 0;

    iy = blockIdx.y;

    bid = iy + ic * vol / 2 * (Ns_GPU * Ns_GPU - 1);

    pbid = (y0 * NB1 * NB2 * NB3 + y1 * NB2 * NB3 + ((y2 + 1) % NB2) * NB3 + y3) / 2 + (1 - ic) * vol / 2 * Ns_GPU * Ns_GPU;

    for (int ix = threadIdx.x; ix < B0 * B1 * B3; ix += blockDim.x) {
        index_lex_to_3d<B1, B3>(ix, x0, x1, x3);
        x0 += y0 * B0;
        x1 += y1 * B1;
        x2 = (y2 + 1) * B2 - 1;
        x3 += y3 * B3;
        id = index_global(x0, x1, x2, x3);
        idnn = index_global(x0, x1, (x2 + 1) % L2, x3);

#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(idnn, sk, &r2);
        loadSU3_dble(id, umu, &u);
#else
        loadSpinor(idnn, sk, &r2);
        loadSU3(id, umu, &u);
#endif
        _su3_multiply(r1.c1, u, r2.c1);
        _su3_multiply(r1.c2, u, r2.c2);
        _su3_multiply(r1.c3, u, r2.c3);
        _su3_multiply(r1.c4, u, r2.c4);

#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(id, sl, &r2);
#else
        loadSpinor(id, sl, &r2);
#endif
        z0.re += (_vector_prod_re((r2).c1, (r1).c1) + _vector_prod_re((r2).c2, (r1).c2) + _vector_prod_re((r2).c3, (r1).c3) +
                  _vector_prod_re((r2).c4, (r1).c4));
        z0.im += (_vector_prod_im((r2).c1, (r1).c1) + _vector_prod_im((r2).c2, (r1).c2) + _vector_prod_im((r2).c3, (r1).c3) +
                  _vector_prod_im((r2).c4, (r1).c4));
        z1.re -= (_vector_prod_re((r2).c1, (r1).c4) + _vector_prod_re((r2).c4, (r1).c1)) -
                 (_vector_prod_re((r2).c2, (r1).c3) + _vector_prod_re((r2).c3, (r1).c2));
        z1.im -= (_vector_prod_im((r2).c1, (r1).c4) + _vector_prod_im((r2).c4, (r1).c1)) -
                 (_vector_prod_im((r2).c2, (r1).c3) + _vector_prod_im((r2).c3, (r1).c2));
    }

    d4 = make_oqcd_double4(z0.re, z0.im, z1.re, z1.im);

    __syncthreads();

    d4b = BlockReduce4(tmp_storage4).Reduce(d4, sum_d4());

    if (threadIdx.x == 0) {
        z.re = -0.5 * (d4b.x - d4b.z);
        z.im = -0.5 * (d4b.y - d4b.w);

        w.re = -0.5 * (d4b.x + d4b.z);
        w.im = 0.5 * (d4b.y + d4b.w);

        Aw[bid].re = z.re;
        Aw[bid].im = z.im;

        Awnn[pbid].re = w.re;
        Awnn[pbid].im = w.im;
    }
}

template <int B0, int B1, int B2, int B3>
__global__ static void add_blk_bulk_p3(complex_dble *Aw, complex_dble *Awnn, su3_field_aw_t *umu,
                                       const spinor_field __restrict__ *sl, const spinor_field __restrict__ *sk) {
    int iy = blockIdx.y;
    int x0, x1, x2, x3, y0, y1, y2, y3, id, idnn, ic;
#ifdef DOUBLE_AW
    register spinor_dble r1, r2;
    register su3_dble u;
#else
    register spinor r1, r2;
    register su3 u;
#endif
    complex_dble z0, z1;
    int bid, pbid;
    constexpr int NB0 = L0 / B0;
    constexpr int NB1 = L1 / B1;
    constexpr int NB2 = L2 / B2;
    constexpr int NB3 = L3 / B3;
    constexpr int vol = NB0 * NB1 * NB2 * NB3;

    typedef cub::BlockReduce<oqcd_double4, NTHREAD_DFL2> BlockReduce4;
    __shared__ typename BlockReduce4::TempStorage tmp_storage4;

    oqcd_double4 d4, d4b;
    complex_dble z, w;

    if (iy >= vol) { return; }

    index_4d_to_lex_eo_to_4d<NB0, NB1, NB2, NB3>(iy, y0, y1, y2, y3);

    if ((NPROC3 > 1) && (y3 == NB3 - 1)) { return; }

    ic = (iy >= vol / 2) ? 1 : 0;

    iy = blockIdx.y;

    bid = iy + ic * vol / 2 * (Ns_GPU * Ns_GPU - 1);

    pbid = (y0 * NB1 * NB2 * NB3 + y1 * NB2 * NB3 + y2 * NB3 + (y3 + 1) % NB3) / 2 + (1 - ic) * vol / 2 * Ns_GPU * Ns_GPU;
    z0.re = z0.im = 0.0;
    z1.re = z1.im = 0.0;

    for (int ix = threadIdx.x; ix < B0 * B1 * B2; ix += blockDim.x) {
        index_lex_to_3d<B1, B2>(ix, x0, x1, x2);
        x0 += y0 * B0;
        x1 += y1 * B1;
        x2 += y2 * B2;
        x3 = (y3 + 1) * B3 - 1;
        id = index_global(x0, x1, x2, x3);
        idnn = index_global(x0, x1, x2, (x3 + 1) % L3);
#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(idnn, sk, &r2);
        loadSU3_dble(id, umu, &u);
#else
        loadSpinor(idnn, sk, &r2);
        loadSU3(id, umu, &u);
#endif
        _su3_multiply(r1.c1, u, r2.c1);
        _su3_multiply(r1.c2, u, r2.c2);
        _su3_multiply(r1.c3, u, r2.c3);
        _su3_multiply(r1.c4, u, r2.c4);
#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(id, sl, &r2);
#else
        loadSpinor(id, sl, &r2);
#endif
        z0.re += (_vector_prod_re((r2).c1, (r1).c1) + _vector_prod_re((r2).c2, (r1).c2) + _vector_prod_re((r2).c3, (r1).c3) +
                  _vector_prod_re((r2).c4, (r1).c4));
        z0.im += (_vector_prod_im((r2).c1, (r1).c1) + _vector_prod_im((r2).c2, (r1).c2) + _vector_prod_im((r2).c3, (r1).c3) +
                  _vector_prod_im((r2).c4, (r1).c4));
        z1.re += (_vector_prod_im((r2).c1, (r1).c3) + _vector_prod_im((r2).c4, (r1).c2)) -
                 (_vector_prod_im((r2).c2, (r1).c4) + _vector_prod_im((r2).c3, (r1).c1));
        z1.im -= (_vector_prod_re((r2).c1, (r1).c3) + _vector_prod_re((r2).c4, (r1).c2)) -
                 (_vector_prod_re((r2).c2, (r1).c4) + _vector_prod_re((r2).c3, (r1).c1));
    }

    d4 = make_oqcd_double4(z0.re, z0.im, z1.re, z1.im);

    __syncthreads();

    d4b = BlockReduce4(tmp_storage4).Reduce(d4, sum_d4());
    if (threadIdx.x == 0) {
        z.re = -0.5 * (d4b.x - d4b.z);
        z.im = -0.5 * (d4b.y - d4b.w);

        w.re = -0.5 * (d4b.x + d4b.z);
        w.im = 0.5 * (d4b.y + d4b.w);

        Aw[bid].re = z.re;
        Aw[bid].im = z.im;

        Awnn[pbid].re = w.re;
        Awnn[pbid].im = w.im;
    }
}

#ifndef CUDA_CALL
#define CUDA_CALL(call)                                                                                          \
    do {                                                                                                         \
        cudaError_t _e = (call);                                                                                 \
        if (_e != cudaSuccess) {                                                                                 \
            fprintf(stderr, "[CUDA] %s:%d: %s failed: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(_e)); \
            abort();                                                                                             \
        }                                                                                                        \
    } while (0)
#endif

#ifndef MAX_AW_STREAMS
#define MAX_AW_STREAMS 64 // safety cap; raise if Ns_GPU can be larger
#endif

__host__ void Aw_hop_bulk_gpu(int dir, complex_dble **Aw, spinor_field **sl) {
#ifdef DOUBLE_AW
    links_dble_t uf = get_links_dble_device();
#else
    links_t uf = get_links_device();
#endif

#ifdef USE_AW_STREAMS
    const int cap = (Ns_GPU < MAX_AW_STREAMS) ? Ns_GPU : MAX_AW_STREAMS;

    cudaStream_t s1[MAX_AW_STREAMS];

    // Create a pool of non-blocking streams
    for (int k = 0; k < cap; ++k) {
        CUDA_CALL(cudaStreamCreateWithFlags(&s1[k], cudaStreamNonBlocking));
    }
#endif

    int bc = bc_type();

    bool iu = !((bc == 0) && (cpr[0] == NPROC0 - 1));

    const dim3 grid(1, DFLVOLUME, 1);
    const dim3 block(NTHREAD_DFL2);
    // Launch: map work for a given k to stream s1[k%cap]
    for (int k = 0; k < Ns_GPU; ++k) {
        for (int l = 0; l < Ns_GPU; ++l) {
#ifdef USE_AW_STREAMS
            cudaStream_t st = s1[k % cap];
#endif

            switch (dir) {
            case 0:
#ifdef USE_AW_STREAMS
                add_blk_bulk_p0<DFLBS0, DFLBS1, DFLBS2, DFLBS3>
                    <<<grid, block, 0, st>>>(Aw[1] + (l + Ns_GPU * k) * DFLVOLUME / 2, Aw[0] + (k + Ns_GPU * l) * DFLVOLUME / 2,
                                             uf.u[0], sl[k], sl[l], iu);
#else
                add_blk_bulk_p0<DFLBS0, DFLBS1, DFLBS2, DFLBS3><<<grid, block>>>(Aw[1] + (l + Ns_GPU * k) * DFLVOLUME / 2,
                                                                                 Aw[0] + (k + Ns_GPU * l) * DFLVOLUME / 2,
                                                                                 uf.u[0], sl[k], sl[l], iu);

#endif
                break;

            case 1:
#ifdef USE_AW_STREAMS
                add_blk_bulk_p1<DFLBS0, DFLBS1, DFLBS2, DFLBS3><<<grid, block, 0, st>>>(
                    Aw[3] + (l + Ns_GPU * k) * DFLVOLUME / 2, Aw[2] + (k + Ns_GPU * l) * DFLVOLUME / 2, uf.u[1], sl[k], sl[l]);
#else
                add_blk_bulk_p1<DFLBS0, DFLBS1, DFLBS2, DFLBS3><<<grid, block>>>(
                    Aw[3] + (l + Ns_GPU * k) * DFLVOLUME / 2, Aw[2] + (k + Ns_GPU * l) * DFLVOLUME / 2, uf.u[1], sl[k], sl[l]);
#endif
                break;

            case 2:
#ifdef USE_AW_STREAMS
                add_blk_bulk_p2<DFLBS0, DFLBS1, DFLBS2, DFLBS3><<<grid, block, 0, st>>>(
                    Aw[5] + (l + Ns_GPU * k) * DFLVOLUME / 2, Aw[4] + (k + Ns_GPU * l) * DFLVOLUME / 2, uf.u[2], sl[k], sl[l]);
#else
                add_blk_bulk_p2<DFLBS0, DFLBS1, DFLBS2, DFLBS3><<<grid, block>>>(
                    Aw[5] + (l + Ns_GPU * k) * DFLVOLUME / 2, Aw[4] + (k + Ns_GPU * l) * DFLVOLUME / 2, uf.u[2], sl[k], sl[l]);
#endif
                break;

            case 3:
#ifdef USE_AW_STREAMS
                add_blk_bulk_p3<DFLBS0, DFLBS1, DFLBS2, DFLBS3><<<grid, block, 0, st>>>(
                    Aw[7] + (l + Ns_GPU * k) * DFLVOLUME / 2, Aw[6] + (k + Ns_GPU * l) * DFLVOLUME / 2, uf.u[3], sl[k], sl[l]);
#else
                add_blk_bulk_p3<DFLBS0, DFLBS1, DFLBS2, DFLBS3><<<grid, block>>>(
                    Aw[7] + (l + Ns_GPU * k) * DFLVOLUME / 2, Aw[6] + (k + Ns_GPU * l) * DFLVOLUME / 2, uf.u[3], sl[k], sl[l]);
#endif
                break;

            default:
                error_gpu(0 == 0, 1, "Aw_hop_bulk_gpu", " invalid dir=%d\n", dir);
            }

#ifndef NDEBUG
            CUDA_CALL(cudaGetLastError());
#endif
        }
    }

#ifdef USE_AW_STREAMS
    // Synchronize all streams (completion barrier)
    for (int k = 0; k < cap; ++k) {
        CUDA_CALL(cudaStreamSynchronize(s1[k]));
        CUDA_CALL(cudaStreamDestroy(s1[k]));
    }
#else
    // Single-stream path: just synchronize device
    CUDA_CALL(cudaDeviceSynchronize());
#endif
}
