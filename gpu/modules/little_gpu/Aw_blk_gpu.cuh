/*******************************************************************************
*
* File Aw_blk_gpu.cuh
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* CUDA blockIdx.y selects the deflation block and support-vector matrix entry.
*
* template <int B0, int B1, int B2, int B3> __global__
*         void blk_spinor_prod_gpu(int shift, complex_dble *__restrict__ A,
*         const spinor_field *__restrict__ mds1, const spinor_field *__restrict__ mds2)
*      Kernel, Evaluate the block product of mds1 and mds2 indexes with the block index and stores the result in A
*
* template <int B0, int B1, int B2, int B3> __global__
*         void blk_spinor_prod_dble_gpu(int shift, complex_dble *__restrict__ A,
*         const spinor_field_dble *__restrict__ mds1, const spinor_field_dble *__restrict__ mds2)
*      Kernel, Evaluate the block product of mds1 and mds2 indexes with the block index and stores the result in A
*
* __global__ void blk_set_Aw_dm0(double dm0, complex_dble * __restrict__ A, const complex_dble *__restrict__ S)
*      Kernel, Updates the diagonal term of the little dirac operator A due a shift in mass dm0, requires S.
*
*
* __global__ void blk_set_Aw_dme(double dme, complex_dble *__restrict__ A, const complex_dble *__restrict__ P)
*      Kernel, Updates the diagonal term of the even part of little dirac operator A due a shift in mass dme, requires P
*
* __global__ void blk_set_Aw_dmo(double dmo, complex_dble *__restrict__ A, const complex_dble *__restrict__ P)
*      Kernel, Updates the diagonal term of the odd part of little dirac operator A due a shift in mass dmo, requires P
*
* template <int B0, int B1, int B2, int B3> __global__
* void blk_set_P_S_diag(complex_dble *__restrict__ Pm, bool evalSm, complex_dble *__restrict__ Sm, spinor_field *__restrict__ s)
*      Kernel, Set the diagonal part of support matrices field P S used for the little dirac operator, given the spinor field s
*
* template <int B0, int B1, int B2, int B3> __global__
* void blk_set_P_S_offdiag(complex_dble *__restrict__ Pmij, complex_dble *__restrict__ Pmji, bool evalSm, complex_dble *__restrict__ Smij, complex_dble *__restrict__ Smji,
*                                   spinor_field *__restrict__ s, spinor_field *__restrict__ r)
*      Kernel, Set the off diagonal part of support matrices field Pij,Pji,Sji,Sij used for the little dirac operator, given the spinor field s and r
*
*
*
*******************************************************************************/

#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include "gpu_geometry.cuh"
#include "access_gpu.cuh"
#include "sums_gpu.h"
#define NTHREAD_GPU 128

__global__ void blk_set_Aw_dm0(double dm0, complex_dble *__restrict__ A, const complex_dble *__restrict__ S) {
    int ix;
    int iy = blockIdx.y * DFLVOLUME / 2;
    int i = blockIdx.y / Ns_GPU;
    int j = blockIdx.y % Ns_GPU;
    if (i == j) {
        for (int l = 0; l < 2; l++) {
            for (ix = threadIdx.x; ix < DFLVOLUME / 2; ix += blockDim.x) {
                A[ix + iy].re += dm0 * S[ix + iy].re;
            }
            iy += Ns_GPU * Ns_GPU * DFLVOLUME / 2;
        }

    } else {
        for (int l = 0; l < 2; l++) {
            for (ix = threadIdx.x; ix < DFLVOLUME / 2; ix += blockDim.x) {
                A[ix + iy].re += dm0 * S[ix + iy].re;
                A[ix + iy].im += dm0 * S[ix + iy].im;
            }
            iy += Ns_GPU * Ns_GPU * DFLVOLUME / 2;
        }
    }
}

__global__ void blk_set_Aw_dme(double dme, complex_dble *__restrict__ A, const complex_dble *__restrict__ P) {
    int ix;
    int iy = blockIdx.y * DFLVOLUME / 2;
    int i = blockIdx.y / Ns_GPU;
    int j = blockIdx.y % Ns_GPU;
    int iyt = (i + j * Ns_GPU) * DFLVOLUME / 2;

    double zre, zim;

    if (i == j) {
        for (int l = 0; l < 2; l++) {
            for (ix = threadIdx.x; ix < DFLVOLUME / 2; ix += blockDim.x) {
                A[ix + iy].im += dme * P[ix + iy].re;
            }
            iy += Ns_GPU * Ns_GPU * DFLVOLUME / 2;
        }
    } else {
        for (int l = 0; l < 2; l++) {
            for (ix = threadIdx.x; ix < DFLVOLUME / 2; ix += blockDim.x) {
                zre = -0.5 * dme * (P[ix + iy].im - P[ix + iyt].im);
                zim = 0.5 * dme * (P[ix + iy].re + P[ix + iyt].re);

                A[ix + iy].re += zre;
                A[ix + iy].im += zim;
            }
            iy += Ns_GPU * Ns_GPU * DFLVOLUME / 2;
            iyt += Ns_GPU * Ns_GPU * DFLVOLUME / 2;
        }
    }
}

__global__ void blk_set_Aw_dmo(double dmo, complex_dble *__restrict__ A, const complex_dble *__restrict__ P) {
    int ix;
    int iy = blockIdx.y * DFLVOLUME / 2;
    int i = blockIdx.y / Ns_GPU;
    int j = blockIdx.y % Ns_GPU;
    int iyt = (i + j * Ns_GPU) * DFLVOLUME / 2;

    double zre, zim;

    if (i == j) {
        for (int l = 0; l < 2; l++) {
            for (ix = threadIdx.x; ix < DFLVOLUME / 2; ix += blockDim.x) {
                A[ix + iy].im += dmo * P[ix + iy].im;
            }
            iy += Ns_GPU * Ns_GPU * DFLVOLUME / 2;
        }
    } else {
        for (int l = 0; l < 2; l++) {
            for (ix = threadIdx.x; ix < DFLVOLUME / 2; ix += blockDim.x) {
                zre = 0.5 * dmo * (P[ix + iy].re - P[ix + iyt].re);
                zim = 0.5 * dmo * (P[ix + iy].im + P[ix + iyt].im);

                A[ix + iy].re += zre;
                A[ix + iy].im += zim;
            }
            iy += Ns_GPU * Ns_GPU * DFLVOLUME / 2;
            iyt += Ns_GPU * Ns_GPU * DFLVOLUME / 2;
        }
    }
}

template <int B0, int B1, int B2, int B3>
__global__ void blk_set_P_S_diag(complex_dble *__restrict__ Pm, bool evalSm, complex_dble *__restrict__ Sm,
                                 spinor_field *__restrict__ s) {
    int ix, i0;
    constexpr int vol = (VOLUME / B0 / B1 / B2 / B3);
#ifdef DOUBLE_AW
    register spin_dble_t rs;
#else
    register spin_t rs;
#endif
    double sn, smz_e, smz_o, db;

    typedef cub::BlockReduce<double, NTHREAD_GPU> BlockReduce;
    __shared__ typename BlockReduce::TempStorage tmp_storage;

    typedef cub::BlockReduce<double2, NTHREAD_GPU> BlockReduce2;
    __shared__ typename BlockReduce2::TempStorage tmp_storage2;

    double2 d2, d2b;

    if (blockIdx.y >= vol) { return; }

    Pm += blockIdx.y;
    Sm += blockIdx.y;

    if (blockIdx.y >= (vol / 2)) {
        Pm += (Ns_GPU * Ns_GPU - 1) * vol / 2;
        Sm += (Ns_GPU * Ns_GPU - 1) * vol / 2;
    }

    smz_e = 0.;
    smz_o = 0.;
    sn = 0.;

    for (ix = threadIdx.x; ix < B0 * B1 * B2 * B3; ix += blockDim.x) {
        bool even;
        double tmp1, tmp2;
        i0 = neighbor_blk_lex_eo_global0<B0, B1, B2, B3>(ALL_PTS, blockIdx.y, ix, even);
#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(i0, s, &rs.s);
#else
        loadSpinor(i0, s, &rs.s);
#endif

        tmp1 = (_vector_prod_re((rs.s).c1, (rs.s).c1)) + (_vector_prod_re((rs.s).c2, (rs.s).c2));
        tmp2 = (_vector_prod_re((rs.s).c3, (rs.s).c3)) + (_vector_prod_re((rs.s).c4, (rs.s).c4));

        if (even) {
            smz_e += tmp1 - tmp2;
        } else {
            smz_o += tmp1 - tmp2;
        }
        /*norm square*/
        if (evalSm) { sn += tmp1 + tmp2; }
    }

    d2 = make_double2(smz_e, smz_o);
    __syncthreads();

    d2b = BlockReduce2(tmp_storage2).Reduce(d2, sum_d2());

    if (evalSm) { db = BlockReduce(tmp_storage).Sum(sn); }
    __syncthreads();

    if (threadIdx.x == 0) {
        Pm[0].re = d2b.x;
        Pm[0].im = d2b.y;

        if (evalSm) {
            Sm[0].re = db;
            Sm[0].im = 0.;
        }
    }
}

template <int B0, int B1, int B2, int B3>
__global__ void blk_set_P_S_offdiag(complex_dble *__restrict__ Pmij, complex_dble *__restrict__ Pmji, bool evalSm,
                                    complex_dble *__restrict__ Smij, complex_dble *__restrict__ Smji,
                                    spinor_field *__restrict__ s, spinor_field *__restrict__ r) {
    int ix, i0, i1;
#ifdef DOUBLE_AW
    register spin_dble_t rs;
    register spin_dble_t rr;
#else
    register spin_t rs;
    register spin_t rr;
#endif
    complex_dble sn;
    complex_dble sme, smo, tmp_u, tmp_d;
    constexpr int vol = VOLUME / (B0 * B1 * B2 * B3);
    typedef cub::BlockReduce<double2, NTHREAD_GPU> BlockReduce2;
    __shared__ typename BlockReduce2::TempStorage tmp_storage2;

    typedef cub::BlockReduce<oqcd_double4, NTHREAD_GPU> BlockReduce4;
    __shared__ typename BlockReduce4::TempStorage tmp_storage4;

    oqcd_double4 d4, d4b;
    double2 d2, d2b;

    if (blockIdx.y >= vol) { return; }

    if (blockIdx.y < vol / 2) {
        i1 = blockIdx.y;
    } else {
        i1 = blockIdx.y + vol / 2 * (Ns_GPU * Ns_GPU - 1);
    }

    sme.re = 0.;
    sme.im = 0.;
    smo.re = 0.;
    smo.im = 0.;
    sn.re = 0.;
    sn.im = 0.;

    for (ix = threadIdx.x; ix < B0 * B1 * B2 * B3; ix += blockDim.x) {
        bool even;
        i0 = neighbor_blk_lex_eo_global0<B0, B1, B2, B3>(ALL_PTS, blockIdx.y, ix, even);
#ifdef DOUBLE_AW
        loadSpinor_flt_to_dble(i0, s, &rs.s);
        loadSpinor_flt_to_dble(i0, r, &rr.s);
#else
        loadSpinor(i0, s, &rs.s);
        loadSpinor(i0, r, &rr.s);
#endif
        tmp_u.re = _vector_prod_re((rs.s).c1, (rr.s).c1) + _vector_prod_re((rs.s).c2, (rr.s).c2);
        tmp_d.re = _vector_prod_re((rs.s).c3, (rr.s).c3) + _vector_prod_re((rs.s).c4, (rr.s).c4);

        tmp_u.im = _vector_prod_im((rs.s).c1, (rr.s).c1) + _vector_prod_im((rs.s).c2, (rr.s).c2);
        tmp_d.im = _vector_prod_im((rs.s).c3, (rr.s).c3) + _vector_prod_im((rs.s).c4, (rr.s).c4);

        if (even) {
            sme.re += tmp_u.re - tmp_d.re;
            sme.im += tmp_u.im - tmp_d.im;
        } else {
            smo.re += tmp_u.re - tmp_d.re;
            smo.im += tmp_u.im - tmp_d.im;
        }

        if (evalSm) {
            sn.re += tmp_u.re + tmp_d.re;
            sn.im += tmp_u.im + tmp_d.im;
        }
    }

    __syncthreads();

    d4 = make_oqcd_double4(sme.re, sme.im, smo.re, smo.im);
    d4b = BlockReduce4(tmp_storage4).Reduce(d4, sum_d4());

    if (evalSm) {
        d2 = make_double2(sn.re, sn.im);
        d2b = BlockReduce2(tmp_storage2).Reduce(d2, sum_d2());
    }

    if (threadIdx.x == 0) {
        Pmij[i1].re = d4b.x - d4b.w;
        Pmij[i1].im = d4b.y + d4b.z;
        Pmji[i1].re = d4b.x + d4b.w;
        Pmji[i1].im = -d4b.y + d4b.z;

        if (evalSm) {
            Smij[i1].re = d2b.x;
            Smij[i1].im = d2b.y;
            Smji[i1].re = d2b.x;
            Smji[i1].im = -d2b.y;
        }
    }

    __syncthreads();
}

template <int B0, int B1, int B2, int B3>
__global__ void blk_spinor_prod_gpu(int shift, complex_dble *__restrict__ A, const spinor_field *__restrict__ mds1,
                                    const spinor_field *__restrict__ mds2) {
    int ix, iy;
    spin_dble_t rs1, rs2;
    double2 d2, d2b;
    int i0;
    constexpr int vol = VOLUME / (B0 * B1 * B2 * B3);
    typedef cub::BlockReduce<double2, NTHREAD_GPU> BlockReduce2;
    __shared__ typename BlockReduce2::TempStorage tmp_storage;
    __shared__ double zsre, zsim;

    complex_dble z;

    if (blockIdx.y < vol / 2) {
        iy = blockIdx.y;
    } else {
        iy = blockIdx.y + (shift - 1) * vol / 2;
    }

    z.re = 0;
    z.im = 0;

    for (ix = threadIdx.x; ix < (B0 * B1 * B2 * B3); ix += blockDim.x) {
        bool even;
        i0 = neighbor_blk_lex_eo_global0<B0, B1, B2, B3>(ALL_PTS, (int)blockIdx.y, ix, even);

        loadSpinor_flt_to_dble(i0, mds1, &rs1.s);
        loadSpinor_flt_to_dble(i0, mds2, &rs2.s);
        z.re += _vector_prod_re(rs1.s.c1, rs2.s.c1) + _vector_prod_re(rs1.s.c2, rs2.s.c2) +
                _vector_prod_re(rs1.s.c3, rs2.s.c3) + _vector_prod_re(rs1.s.c4, rs2.s.c4);
        z.im += _vector_prod_im(rs1.s.c1, rs2.s.c1) + _vector_prod_im(rs1.s.c2, rs2.s.c2) +
                _vector_prod_im(rs1.s.c3, rs2.s.c3) + _vector_prod_im(rs1.s.c4, rs2.s.c4);
    }

    d2 = make_double2(z.re, z.im);
    __syncthreads();
    d2b = BlockReduce2(tmp_storage).Reduce(d2, sum_d2());
    if (threadIdx.x == 0) {
        zsre = d2b.x;
        zsim = d2b.y;

        A[iy].re = zsre;
        A[iy].im = zsim;
    }
}

template <int B0, int B1, int B2, int B3>
__global__ void blk_spinor_prod_dble_gpu(int shift, complex_dble *__restrict__ A, const spinor_field_dble *__restrict__ mds1,
                                         const spinor_field_dble *__restrict__ mds2) {
    int ix, iy;
    spin_dble_t rs1, rs2;
    double2 d2, d2b;
    int i0;
    constexpr int vol = VOLUME / (B0 * B1 * B2 * B3);
    typedef cub::BlockReduce<double2, NTHREAD_GPU> BlockReduce2;
    __shared__ typename BlockReduce2::TempStorage tmp_storage;
    __shared__ double zsre, zsim;

    complex_dble z;

    if (blockIdx.y < vol / 2) {
        iy = blockIdx.y;
    } else {
        iy = blockIdx.y + (shift - 1) * vol / 2;
    }

    z.re = 0;
    z.im = 0;

    for (ix = threadIdx.x; ix < (B0 * B1 * B2 * B3); ix += blockDim.x) {
        bool even;
        i0 = neighbor_blk_lex_eo_global0<B0, B1, B2, B3>(ALL_PTS, (int)blockIdx.y, ix, even);

        loadSpinor_dble(i0, mds1, &rs1.s);
        loadSpinor_dble(i0, mds2, &rs2.s);
        z.re += _vector_prod_re(rs1.s.c1, rs2.s.c1) + _vector_prod_re(rs1.s.c2, rs2.s.c2) +
                _vector_prod_re(rs1.s.c3, rs2.s.c3) + _vector_prod_re(rs1.s.c4, rs2.s.c4);
        z.im += _vector_prod_im(rs1.s.c1, rs2.s.c1) + _vector_prod_im(rs1.s.c2, rs2.s.c2) +
                _vector_prod_im(rs1.s.c3, rs2.s.c3) + _vector_prod_im(rs1.s.c4, rs2.s.c4);
    }

    d2 = make_double2(z.re, z.im);
    __syncthreads();
    d2b = BlockReduce2(tmp_storage).Reduce(d2, sum_d2());
    if (threadIdx.x == 0) {
        zsre = d2b.x;
        zsim = d2b.y;

        A[iy].re = zsre;
        A[iy].im = zsim;
    }
}
