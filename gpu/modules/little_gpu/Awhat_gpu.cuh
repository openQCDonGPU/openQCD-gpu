/*******************************************************************************
*
* File Awhat_gpu.cuh
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Device kernels implementing the even-odd preconditioned hopping part of the
* little Dirac operator (Awhat) on the deflation block grid: a boundary variant
* (one space-time direction at a time) and a bulk variant that accumulates all
* eight directions through atomic additions. All __global__ routines here share
* a per-block shared-memory matrix whose leading dimension is chosen from
* Ns_GPU to avoid shared-memory bank conflicts.
*
*
* Kernels (__global__):
*
* template <int eo, int dir, typename cmplx, int nthread>
* __global__ void Awhat_gpu_kernel_boundary(cmplx *awhat_hop, cmplx *vin, cmplx *vout)
*     Applies the even-odd preconditioned hopping part of the little Dirac
*     operator to the boundary part of the field vin in direction dir and
*     accumulates the result into vout on the even/odd blocks (added for eo==1,
*     subtracted for eo==0). On the odd/even blocks vout is unchanged.
*
* template <int eo, typename cmplx, int nthread>
* __global__ void Awhat_gpu_kernel_bulk_preinit_atomic(cmplx *vine, cmplx *vout)
*     Initializes the output field vout for the atomic bulk accumulation: on the
*     even blocks (eo==0) it copies the diagonal contribution vine into vout, on
*     the odd blocks (eo==1) it sets vout to zero. Must be launched before
*     Awhat_gpu_kernel_bulk_atomic.
*
* template <int eo, typename cmplx, int nthread>
* __global__ void Awhat_gpu_kernel_bulk_atomic(cmplx *awhat_hop, cmplx *vin, cmplx *vout)
*     Applies the even-odd preconditioned hopping part of the little Dirac
*     operator on the bulk. Each CUDA block handles one site (blockIdx.x) and one
*     of the eight directions (blockIdx.y = ifc), skips inactive directions via
*     the neighbour mask, and accumulates its contribution into vout with
*     atomicAdd (added for eo==1, subtracted for eo==0).
*
*
*******************************************************************************/

#ifndef AWHAT_GPU_CUH
#define AWHAT_GPU_CUH

#include "cmat_gpu.cuh"
#include "gpu_geometry.cuh"

complex_dble *get_Awhat_workspace(void);

static_assert(Ns_GPU <= 1024, "Awhat kernels: Ns_GPU exceeds the max threads per block (1024).");

template <int eo, int dir, typename cmplx, int nthread>
__global__ void Awhat_gpu_kernel_boundary(cmplx *awhat_hop, cmplx *vin, cmplx *vout) {
    constexpr int LDA = Ns_GPU + ((Ns_GPU % 2) == 0);

    static_assert((Ns_GPU * LDA + 2 * Ns_GPU) * (int)sizeof(cmplx) <= 48 * 1024,
                  "Awhat boundary kernel: per-block shared-memory footprint exceeds the 48 KB static limit");

    int ix = blockIdx.x;
    int ii = threadIdx.x;
    int ifc, ix1, iy;
    __shared__ cmplx aws[Ns_GPU * LDA];

    __shared__ cmplx vec_in[Ns_GPU];
    __shared__ cmplx vec_out[Ns_GPU];
    constexpr int faces[] = { DFLFACE0, DFLFACE1, DFLFACE2, DFLFACE3 };
    constexpr int face = faces[dir];

    if (ix >= face) { return; }

    /* forward and backward direction x1 is index on one of the surfaces only*/
    ix1 = ix;
    ifc = 2 * dir;

    if (ix1 >= face / 2) {
        ix1 -= face / 2;
        ifc = 2 * dir + 1;
        ix += (Ns_GPU - 1) * face / 2;
    }

    dfl_surface_to_lex_eo(eo, ifc, ix1, iy);

    iy += eo * DFLVOLUME / 2;

    for (int iy1 = ii; iy1 < Ns_GPU; iy1 += nthread) {
        vec_in[iy1] = vin[ix + iy1 * face / 2];
    }

    load_cmat_aos_lda_gpu_i<cmplx, Ns_GPU, LDA, nthread>(iy, ii, awhat_hop + DFLVOLUME * Ns_GPU * Ns_GPU * ifc, aws);

    load_cstruct_gpu_i<cmplx, DFLVOLUME, Ns_GPU, nthread>(iy, ii, vout, vec_out);
    __syncthreads();
    if (eo == 1) {
        cmat_vec_add_assign_lda_gpu_i<cmplx, LDA, nthread>(Ns_GPU, ii, aws, vec_in, vec_out);
    } else {
        cmat_vec_sub_assign_lda_gpu_i<cmplx, LDA, nthread>(Ns_GPU, ii, aws, vec_in, vec_out);
    }
    __syncthreads();

    write_cstruct_gpu_i<cmplx, DFLVOLUME, Ns_GPU, nthread>(iy, ii, vec_out, vout);
}

template <int eo, typename cmplx, int nthread> __global__ void Awhat_gpu_kernel_bulk_preinit_atomic(cmplx *vine, cmplx *vout) {
    int ix = blockIdx.x;
    int ii = threadIdx.x;
    int site0;
    __shared__ cmplx vtmp[Ns_GPU];

    if (ix >= DFLVOLUME / 2) { return; }
    dfl_index_blk_lex_to_lex<DFLB0, DFLB1, DFLB2, DFLB3, eo>(ix, site0);

    if constexpr (eo == 0) {
        load_cstruct_gpu_i<cmplx, DFLVOLUME, Ns_GPU, nthread>(site0, ii, vine, vtmp);
    } else {
        for (int i = ii; i < Ns_GPU; i += nthread) {
            vtmp[i].re = 0;
            vtmp[i].im = 0;
        }
    }
    __syncthreads();
    write_cstruct_gpu_i<cmplx, DFLVOLUME, Ns_GPU, nthread>(site0, ii, vtmp, vout);
}

template <int eo, typename cmplx, int nthread>
__global__ void Awhat_gpu_kernel_bulk_atomic(cmplx *awhat_hop, cmplx *vin, cmplx *vout) {
    constexpr int LDA = Ns_GPU + ((Ns_GPU % 2) == 0);

    static_assert((Ns_GPU * LDA + Ns_GPU) * (int)sizeof(cmplx) <= 48 * 1024,
                  "Awhat bulk kernel: per-block shared-memory footprint exceeds the 48 KB static limit");

    int ix = blockIdx.x;
    int ifc = blockIdx.y;
    int ii = threadIdx.x;
    int siten, iy;
    bool on_bnd;

    __shared__ cmplx aws[Ns_GPU * LDA];
    __shared__ cmplx vec_in[Ns_GPU];

    if (ix >= DFLVOLUME / 2) { return; }
    dfl_index_neighbor_ifc<DFLB0, DFLB1, DFLB2, DFLB3, eo>(ix, ifc, iy, siten, on_bnd);
    if (on_bnd) { return; }

    load_cmat_aos_lda_gpu_i<cmplx, Ns_GPU, LDA, nthread>(iy, ii, awhat_hop + DFLVOLUME * Ns_GPU * Ns_GPU * ifc, aws);
    load_cstruct_gpu_i<cmplx, DFLVOLUME, Ns_GPU, nthread>(siten, ii, vin, vec_in);
    __syncthreads();

    if constexpr (eo == 1) { iy += (Ns_GPU - 1) * DFLVOLUME / 2; }
    for (int row = ii; row < Ns_GPU; row += nthread) {
        const cmplx *a = aws + row * LDA;
        cmplx acc;
        acc.re = 0;
        acc.im = 0;
        for (int j = 0; j < Ns_GPU; j++) {
            acc.re += a[j].re * vec_in[j].re - a[j].im * vec_in[j].im;
            acc.im += a[j].re * vec_in[j].im + a[j].im * vec_in[j].re;
        }
        cmplx *out = &vout[row * DFLVOLUME / 2 + iy];
        if constexpr (eo == 1) {
            atomicAdd(&out->re, acc.re);
            atomicAdd(&out->im, acc.im);
        } else {
            atomicAdd(&out->re, -acc.re);
            atomicAdd(&out->im, -acc.im);
        }
    }
}

#endif
