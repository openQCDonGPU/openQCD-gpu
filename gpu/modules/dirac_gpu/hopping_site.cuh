/*******************************************************************************
*
* File hopping_site.cuh
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2021-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* This header defines GPU device and kernel routines implementing the Wilson-Dirac hopping term in a block-structured,
* communication-aware setting. The code provides pull- and push-based variants that accumulate nearest-neighbour
* contributions in all four space-time directions and even-odd/block index mappings consistent with the global lattice geometry.
*
*
*
* template <int B0, int B1, int B2, int B3>
* static __global__ void dwbnd(int ic, links_t lks, const spinor_field __restrict__ *s, spinor_field __restrict__ *r, int offset, int bc)
*  Kernel: Computes the Wilson-Dirac hopping contributions on block boundaries in all four directions for a given block parity.
*  Uses only a  pull scheme: for each boundary site, loads the appropriate link and neighboring spinor, applies the SU(3)
*  gauge field and spin projectors, and accumulates the result into r.
*  Enforces boundary conditions
*
* template <typename TS, typename TV, typename TU, typename TL, typename TSF, typename TUF>
* static __device__ __forceinline__ TS hopping_site(const unsigned dirs, const int sites[9], const TL lks, const TSF *__restrict__ s)
*  Evaluates the Wilson-Dirac nearest-neighbour hopping term at a single lattice site using a pull approach.
*  The dirs bit mask selects active forward/backward directions; sites encodes neighbor indices;
*  Returns the accumulated spinor contribution scaled by -1/2, suitable for the Wilson-Dirac kernels.
*
* static __device__ __forceinline__ spinor hopping_siteN2(const unsigned dir, const int sites[9], const su3 u[8], const spinor_field __restrict__ *s, spinor &rs)
*  Variant of hopping_site for the SAP modules that operates on a single-site mask dir with preloaded gauge links u[8].
*  Accumulates all selected directional hopping contributions into rs, scaled by -1/2, without reloading links from global memory.
*
* template <int vol, int sign>
* static __device__ __forceinline__ void hopping_site_pushN(const int dirs, const int sites[8], const su3 u[8], spinor s, spinor_field *r)
*  Implements the push version of the hopping term for the SAP modules: starting from local spinor s, distributes its contributions to neighbor
*  sites listed in sites according to the dirs mask and gauge links u[8].
*  Each active direction updates the corresponding neighbor spinor in r in place.
*STEFAN VALIDATE
* static __device__ __forceinline__ spinor hopping_load_siteN2(const unsigned dir, const int sites[9], su3_field *__restrict__ dlinks[], const spinor_field __restrict__ *s, spinor &rs)
*  Evaluates the SAP pull hopping term, loading the required gauge links from dlinks.
*
*STEFAN VALIDATE
* template <int vol, int sign>
* static __device__ __forceinline__ void hopping_site_load_pushN(const int dirs, const int sites[9], su3_field *__restrict__ dlinks[], spinor s, spinor_field *r)
*  Pushes the SAP hopping contribution from s to r while loading each required gauge link.
*******************************************************************************/

#ifndef HOPPING_H
#define HOPPING_H
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include "su3.h"
#include "global.h"
#include "data_gpu.h"
#include "gpu_geometry.cuh"
#include "access_gpu.cuh"
#include "gpu.h"
#include "dirac_gpu.h"
#include "su3_linalg_gpu.h"

/* Application of the Dirac operator. The computation is done to get the result for
 * one site, which is the return value. All is done by "pull", i.e. we do not compute
 * the partial contributions on the neighboring sites.
 * The values of the 8 links are passed in the links[] array, the values of the
 * corresponding spinors in s[]. dirs is the mask which tells the current site
 * in on one of the boundaries.
 */

template <int B0, int B1, int B2, int B3>
static __global__ void dwbnd(int ic, links_t lks, const spinor_field __restrict__ *s, spinor_field __restrict__ *r, int offset,
                             int bc) {
    spinor rs, rr;
    su3_vector psi, chi;
    su3 u;
    int iy = blockIdx.y;
    int y0, y1, y2, y3;
    int x0, x1, x2, x3;

    constexpr double coe = 0.5;

    if (iy >= L0 / B0 * L1 / B1 * L2 / B2 * L3 / B3 / 2) { return; }

    if (ic == 0) { iy += L0 / B0 * L1 / B1 * L2 / B2 * L3 / B3 / 2; }

    index_4d_to_lex_eo_to_4d<L0 / B0, L1 / B1, L2 / B2, L3 / B3>(iy, y0, y1, y2, y3);

    /******************************* direction +0 *********************************/

    __syncthreads();

#if (NPROC0 > 1)
    if (y0 != (L0 / B0 - 1))
#else
    if (!((bc == 0) && (y0 + offset == NPROC0 * L0 / B0 - 1)))
#endif
    {
        for (int ix = threadIdx.x; ix < B1 * B2 * B3; ix += blockDim.x) {
            index_lex_to_3d<B2, B3>(ix, x1, x2, x3);
            int x = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(((y0 + 1) * B0 - 1) % L0, x1 + y1 * B1, x2 + y2 * B2, x3 + y3 * B3);
            int z = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(((y0 + 1) * B0) % L0, x1 + y1 * B1, x2 + y2 * B2, x3 + y3 * B3);
            int xx = index_global(((y0 + 1) * B0 - 1) % L0, x1 + y1 * B1, x2 + y2 * B2, x3 + y3 * B3);

            loadSU3(xx, lks.u[0], &u);
            loadSpinor(z, s, &rs);
            loadSpinor(x, r, &rr);

            _vector_add(psi, rs.c1, rs.c3);
            _su3_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c1, coe, chi);
            _vector_mulr_assign(rr.c3, coe, chi);

            _vector_add(psi, rs.c2, rs.c4);
            _su3_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c2, coe, chi);
            _vector_mulr_assign(rr.c4, coe, chi);

            setSpinor(x, r, &rr);
        }
    }
    __syncthreads();

    /******************************* direction -0 *********************************/

#if (NPROC0 > 1)
    if (y0 != 0)
#else
    if (!((bc == 0) && (y0 + offset == 0)))
#endif
    {
        for (int ix = threadIdx.x; ix < B1 * B2 * B3; ix += blockDim.x) {
            index_lex_to_3d<B2, B3>(ix, x1, x2, x3);
            int x = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(y0 * B0, x1 + y1 * B1, x2 + y2 * B2, x3 + y3 * B3);
            int z = index_4d_to_blk_lex_eo<B0, B1, B2, B3>((y0 * B0 - 1 + L0) % L0, x1 + y1 * B1, x2 + y2 * B2, x3 + y3 * B3);
            int zz = index_global((y0 * B0 - 1 + L0) % L0, x1 + y1 * B1, x2 + y2 * B2, x3 + y3 * B3);

            loadSU3(zz, lks.u[0], &u);
            loadSpinor(z, s, &rs);
            loadSpinor(x, r, &rr);

            _vector_sub(psi, rs.c1, rs.c3);
            _su3_inverse_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c1, coe, chi);
            _vector_mulr_assign(rr.c3, -coe, chi);

            _vector_sub(psi, rs.c2, rs.c4);
            _su3_inverse_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c2, coe, chi);
            _vector_mulr_assign(rr.c4, -coe, chi);

            setSpinor(x, r, &rr);
        }
    }
    __syncthreads();

    /******************************* direction +1 *********************************/

#if NPROC1 > 1
    if (y1 != (L1 / B1 - 1))
#endif
    {
        for (int ix = threadIdx.x; ix < B0 * B2 * B3; ix += blockDim.x) {
            index_lex_to_3d<B2, B3>(ix, x0, x2, x3);
            int x = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0 + y0 * B0, ((y1 + 1) * B1 - 1) % L1, x2 + y2 * B2, x3 + y3 * B3);
            int z = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0 + y0 * B0, ((y1 + 1) * B1) % L1, x2 + y2 * B2, x3 + y3 * B3);
            int xx = index_global(x0 + y0 * B0, ((y1 + 1) * B1 - 1) % L1, x2 + y2 * B2, x3 + y3 * B3);

            loadSU3(xx, lks.u[1], &u);
            loadSpinor(z, s, &rs);
            loadSpinor(x, r, &rr);

            _vector_i_add(psi, rs.c1, rs.c4);
            _su3_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c1, coe, chi);
            _vector_mulir_assign(rr.c4, -coe, chi);

            _vector_i_add(psi, rs.c2, rs.c3);
            _su3_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c2, coe, chi);
            _vector_mulir_assign(rr.c3, -coe, chi);

            setSpinor(x, r, &rr);
        }
    }

    /******************************* direction -1 *********************************/

    __syncthreads();

#if NPROC1 > 1
    if (y1 != 0)
#endif
    {
        for (int ix = threadIdx.x; ix < B0 * B2 * B3; ix += blockDim.x) {
            index_lex_to_3d<B2, B3>(ix, x0, x2, x3);
            int x = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0 + y0 * B0, y1 * B1, x2 + y2 * B2, x3 + y3 * B3);
            int z = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0 + y0 * B0, (y1 * B1 - 1 + L1) % L1, x2 + y2 * B2, x3 + y3 * B3);
            int zz = index_global(x0 + y0 * B0, (y1 * B1 - 1 + L1) % L1, x2 + y2 * B2, x3 + y3 * B3);

            loadSU3(zz, lks.u[1], &u);
            loadSpinor(z, s, &rs);
            loadSpinor(x, r, &rr);

            _vector_i_sub(psi, rs.c1, rs.c4);
            _su3_inverse_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c1, coe, chi);
            _vector_mulir_assign(rr.c4, coe, chi);

            _vector_i_sub(psi, rs.c2, rs.c3);
            _su3_inverse_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c2, coe, chi);
            _vector_mulir_assign(rr.c3, coe, chi);

            setSpinor(x, r, &rr);
        }
    }
    __syncthreads();

    /******************************* direction +2 *********************************/

#if NPROC2 > 1
    if (y2 != (L2 / B2 - 1))
#endif
    {
        for (int ix = threadIdx.x; ix < B0 * B1 * B3; ix += blockDim.x) {
            index_lex_to_3d<B1, B3>(ix, x0, x1, x3);
            int x = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0 + y0 * B0, x1 + y1 * B1, ((y2 + 1) * B2 - 1) % L2, x3 + y3 * B3);
            int z = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0 + y0 * B0, x1 + y1 * B1, ((y2 + 1) * B2) % L2, x3 + y3 * B3);
            int xx = index_global(x0 + y0 * B0, x1 + y1 * B1, ((y2 + 1) * B2 - 1) % L2, x3 + y3 * B3);

            loadSU3(xx, lks.u[2], &u);
            loadSpinor(x, r, &rr);
            loadSpinor(z, s, &rs);

            _vector_add(psi, rs.c1, rs.c4);
            _su3_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c1, coe, chi);
            _vector_mulr_assign(rr.c4, coe, chi);

            _vector_sub(psi, rs.c2, rs.c3);
            _su3_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c2, coe, chi);
            _vector_mulr_assign(rr.c3, -coe, chi);

            setSpinor(x, r, &rr);
        }
    }
    __syncthreads();

    /******************************* direction -2 *********************************/

#if NPROC2 > 1
    if (y2 != 0)
#endif
    {
        for (int ix = threadIdx.x; ix < B0 * B1 * B3; ix += blockDim.x) {
            index_lex_to_3d<B1, B3>(ix, x0, x1, x3);
            int x = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0 + y0 * B0, x1 + y1 * B1, y2 * B2, x3 + y3 * B3);
            int z = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0 + y0 * B0, x1 + y1 * B1, (y2 * B2 - 1 + L2) % L2, x3 + y3 * B3);
            int zz = index_global(x0 + y0 * B0, x1 + y1 * B1, (y2 * B2 - 1 + L2) % L2, x3 + y3 * B3);

            loadSU3(zz, lks.u[2], &u);
            loadSpinor(x, r, &rr);
            loadSpinor(z, s, &rs);

            _vector_sub(psi, rs.c1, rs.c4);
            _su3_inverse_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c1, coe, chi);
            _vector_mulr_assign(rr.c4, -coe, chi);

            _vector_add(psi, rs.c2, rs.c3);
            _su3_inverse_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c2, coe, chi);
            _vector_mulr_assign(rr.c3, coe, chi);

            setSpinor(x, r, &rr);
        }
    }
    __syncthreads();

    /******************************* direction +3 *********************************/

#if NPROC3 > 1
    if (y3 != (L3 / B3 - 1))
#endif
    {
        for (int ix = threadIdx.x; ix < B0 * B1 * B2; ix += blockDim.x) {
            index_lex_to_3d<B1, B2>(ix, x0, x1, x2);
            int x = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0 + y0 * B0, x1 + y1 * B1, x2 + y2 * B2, ((y3 + 1) * B3 - 1) % L3);
            int z = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0 + y0 * B0, x1 + y1 * B1, x2 + y2 * B2, ((y3 + 1) * B3) % L3);
            int xx = index_global(x0 + y0 * B0, x1 + y1 * B1, x2 + y2 * B2, ((y3 + 1) * B3 - 1) % L3);

            loadSU3(xx, lks.u[3], &u);
            loadSpinor(z, s, &rs);
            loadSpinor(x, r, &rr);

            _vector_i_add(psi, rs.c1, rs.c3);
            _su3_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c1, coe, chi);
            _vector_mulir_assign(rr.c3, -coe, chi);

            _vector_i_sub(psi, rs.c2, rs.c4);
            _su3_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c2, coe, chi);
            _vector_mulir_assign(rr.c4, coe, chi);

            setSpinor(x, r, &rr);
        }
    }
    __syncthreads();

    /******************************* direction -3 *********************************/

#if NPROC3 > 1
    if (y3 != 0)
#endif
    {
        for (int ix = threadIdx.x; ix < B0 * B1 * B2; ix += blockDim.x) {
            index_lex_to_3d<B1, B2>(ix, x0, x1, x2);
            int x = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0 + y0 * B0, x1 + y1 * B1, x2 + y2 * B2, y3 * B3);
            int z = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0 + y0 * B0, x1 + y1 * B1, x2 + y2 * B2, (y3 * B3 - 1 + L3) % L3);
            int zz = index_global(x0 + y0 * B0, x1 + y1 * B1, x2 + y2 * B2, (y3 * B3 - 1 + L3) % L3);

            loadSU3(zz, lks.u[3], &u);
            loadSpinor(z, s, &rs);
            loadSpinor(x, r, &rr);

            _vector_i_sub(psi, rs.c1, rs.c3);
            _su3_inverse_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c1, coe, chi);
            _vector_mulir_assign(rr.c3, coe, chi);

            _vector_i_add(psi, rs.c2, rs.c4);
            _su3_inverse_multiply(chi, u, psi);
            _vector_mulr_assign(rr.c2, coe, chi);
            _vector_mulir_assign(rr.c4, -coe, chi);

            setSpinor(x, r, &rr);
        }
    }
    __syncthreads();
}

template <typename TS, typename TV, typename TU, typename TL, typename TSF, typename TUF>
static __device__ __forceinline__ TS hopping_site(const unsigned dirs, const int sites[9], const TL lks,
                                                  const TSF *__restrict__ s) {
    constexpr TS s0 = { { { 0 } } };
    register TS rs;
    register TS rs2;
    register TV psi, chi;
    register TU u;
    constexpr double coe = -0.5;

    /******************************* direction +0 *********************************/

    if (dirs & DIR0) {
        loadSU3T<TUF, TU, VOLUME>(sites[0], lks.u[0], &u);
        loadSpinorT<TSF, TS, VOLUME>(sites[1], s, &rs2);

        _vector_add(psi, rs2.c1, rs2.c3);
        _su3_multiply(rs.c1, u, psi);
        rs.c3 = rs.c1;

        _vector_add(psi, rs2.c2, rs2.c4);
        _su3_multiply(rs.c2, u, psi);
        rs.c4 = rs.c2;
    } else {
        rs = s0;
    }
    /******************************* direction -0 *********************************/

    if (dirs & DIR1) {
        loadSU3T<TUF, TU, VOLUME>(sites[2], lks.u[0], &u);
        loadSpinorT<TSF, TS, VOLUME>(sites[2], s, &rs2);
        _vector_sub(psi, rs2.c1, rs2.c3);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c1, chi);
        _vector_sub_assign(rs.c3, chi);

        _vector_sub(psi, rs2.c2, rs2.c4);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c2, chi);
        _vector_sub_assign(rs.c4, chi);
    }

    /******************************* direction +1 *********************************/

    if (dirs & DIR2) {
        loadSU3T<TUF, TU, VOLUME>(sites[0], lks.u[1], &u);
        loadSpinorT<TSF, TS, VOLUME>(sites[3], s, &rs2);

        _vector_i_add(psi, rs2.c1, rs2.c4);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(rs.c1, chi);
        _vector_i_sub_assign(rs.c4, chi);

        _vector_i_add(psi, rs2.c2, rs2.c3);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(rs.c2, chi);
        _vector_i_sub_assign(rs.c3, chi);
    }

    /******************************* direction -1 *********************************/

    if (dirs & DIR3) {
        loadSU3T<TUF, TU, VOLUME>(sites[4], lks.u[1], &u);
        loadSpinorT<TSF, TS, VOLUME>(sites[4], s, &rs2);
        _vector_i_sub(psi, rs2.c1, rs2.c4);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c1, chi);
        _vector_i_add_assign(rs.c4, chi);

        _vector_i_sub(psi, rs2.c2, rs2.c3);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c2, chi);
        _vector_i_add_assign(rs.c3, chi);
    }

    /******************************* direction +2 *********************************/

    if (dirs & DIR4) {
        loadSU3T<TUF, TU, VOLUME>(sites[0], lks.u[2], &u);
        loadSpinorT<TSF, TS, VOLUME>(sites[5], s, &rs2);
        _vector_add(psi, rs2.c1, rs2.c4);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(rs.c1, chi);
        _vector_add_assign(rs.c4, chi);

        _vector_sub(psi, rs2.c2, rs2.c3);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(rs.c2, chi);
        _vector_sub_assign(rs.c3, chi);
    }

    /******************************* direction -2 *********************************/

    if (dirs & DIR5) {
        loadSU3T<TUF, TU, VOLUME>(sites[6], lks.u[2], &u);
        loadSpinorT<TSF, TS, VOLUME>(sites[6], s, &rs2);
        _vector_sub(psi, rs2.c1, rs2.c4);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c1, chi);
        _vector_sub_assign(rs.c4, chi);

        _vector_add(psi, rs2.c2, rs2.c3);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c2, chi);
        _vector_add_assign(rs.c3, chi);
    }

    /******************************* direction +3 *********************************/

    if (dirs & DIR6) {
        loadSU3T<TUF, TU, VOLUME>(sites[0], lks.u[3], &u);
        loadSpinorT<TSF, TS, VOLUME>(sites[7], s, &rs2);
        _vector_i_add(psi, rs2.c1, rs2.c3);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(rs.c1, chi);
        _vector_i_sub_assign(rs.c3, chi);

        _vector_i_sub(psi, rs2.c2, rs2.c4);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(rs.c2, chi);
        _vector_i_add_assign(rs.c4, chi);
    }

    /******************************* direction -3 *********************************/

    if (dirs & DIR7) {
        loadSU3T<TUF, TU, VOLUME>(sites[8], lks.u[3], &u);
        loadSpinorT<TSF, TS, VOLUME>(sites[8], s, &rs2);
        _vector_i_sub(psi, rs2.c1, rs2.c3);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c1, chi);
        _vector_i_add_assign(rs.c3, chi);

        _vector_i_add(psi, rs2.c2, rs2.c4);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c2, chi);
        _vector_i_sub_assign(rs.c4, chi);
    }

    _vector_mul_assign(rs.c1, coe);
    _vector_mul_assign(rs.c2, coe);
    _vector_mul_assign(rs.c3, coe);
    _vector_mul_assign(rs.c4, coe);

    return rs;
}

static __device__ __forceinline__ spinor hopping_siteN2(const unsigned dir, const int sites[9], const su3 u[8],
                                                        const spinor_field __restrict__ *s, spinor &rs) {
    constexpr spinor s0 = { { { 0 } } };
    register unsigned dirs = dir;
    register spinor rs2;
    register su3_vector psi, chi;
    constexpr double coe = -0.5;

    /******************************* direction +0 *********************************/

    if (dirs & DIR0) {
        loadSpinor(sites[1], s, &rs2);

        _vector_add(psi, rs2.c1, rs2.c3);
        _su3_multiply(rs.c1, u[0], psi);
        rs.c3 = rs.c1;

        _vector_add(psi, rs2.c2, rs2.c4);
        _su3_multiply(rs.c2, u[0], psi);
        rs.c4 = rs.c2;
    } else {
        rs = s0;
    }
    __syncthreads();

    /******************************* direction -0 *********************************/

    if (dirs & DIR1) {
        loadSpinor(sites[2], s, &rs2);
        _vector_sub(psi, rs2.c1, rs2.c3);
        _su3_inverse_multiply(chi, u[1], psi);
        _vector_add_assign(rs.c1, chi);
        _vector_sub_assign(rs.c3, chi);

        _vector_sub(psi, rs2.c2, rs2.c4);
        _su3_inverse_multiply(chi, u[1], psi);
        _vector_add_assign(rs.c2, chi);
        _vector_sub_assign(rs.c4, chi);
    }

    /******************************* direction +1 *********************************/
    __syncthreads();

    if (dirs & DIR2) {
        loadSpinor(sites[3], s, &rs2);

        _vector_i_add(psi, rs2.c1, rs2.c4);
        _su3_multiply(chi, u[2], psi);
        _vector_add_assign(rs.c1, chi);
        _vector_i_sub_assign(rs.c4, chi);

        _vector_i_add(psi, rs2.c2, rs2.c3);
        _su3_multiply(chi, u[2], psi);
        _vector_add_assign(rs.c2, chi);
        _vector_i_sub_assign(rs.c3, chi);
    }

    /******************************* direction -1 *********************************/
    __syncthreads();

    if (dirs & DIR3) {
        loadSpinor(sites[4], s, &rs2);
        _vector_i_sub(psi, rs2.c1, rs2.c4);
        _su3_inverse_multiply(chi, u[3], psi);
        _vector_add_assign(rs.c1, chi);
        _vector_i_add_assign(rs.c4, chi);

        _vector_i_sub(psi, rs2.c2, rs2.c3);
        _su3_inverse_multiply(chi, u[3], psi);
        _vector_add_assign(rs.c2, chi);
        _vector_i_add_assign(rs.c3, chi);
    }

    /******************************* direction +2 *********************************/
    __syncthreads();

    if (dirs & DIR4) {
        loadSpinor(sites[5], s, &rs2);
        _vector_add(psi, rs2.c1, rs2.c4);
        _su3_multiply(chi, u[4], psi);
        _vector_add_assign(rs.c1, chi);
        _vector_add_assign(rs.c4, chi);

        _vector_sub(psi, rs2.c2, rs2.c3);
        _su3_multiply(chi, u[4], psi);
        _vector_add_assign(rs.c2, chi);
        _vector_sub_assign(rs.c3, chi);
    }

    /******************************* direction -2 *********************************/
    __syncthreads();

    if (dirs & DIR5) {
        loadSpinor(sites[6], s, &rs2);
        _vector_sub(psi, rs2.c1, rs2.c4);
        _su3_inverse_multiply(chi, u[5], psi);
        _vector_add_assign(rs.c1, chi);
        _vector_sub_assign(rs.c4, chi);

        _vector_add(psi, rs2.c2, rs2.c3);
        _su3_inverse_multiply(chi, u[5], psi);
        _vector_add_assign(rs.c2, chi);
        _vector_add_assign(rs.c3, chi);
    }

    /******************************* direction +3 *********************************/
    __syncthreads();

    if (dirs & DIR6) {
        loadSpinor(sites[7], s, &rs2);
        _vector_i_add(psi, rs2.c1, rs2.c3);
        _su3_multiply(chi, u[6], psi);
        _vector_add_assign(rs.c1, chi);
        _vector_i_sub_assign(rs.c3, chi);

        _vector_i_sub(psi, rs2.c2, rs2.c4);
        _su3_multiply(chi, u[6], psi);
        _vector_add_assign(rs.c2, chi);
        _vector_i_add_assign(rs.c4, chi);
    }

    /******************************* direction -3 *********************************/
    __syncthreads();

    if (dirs & DIR7) {
        loadSpinor(sites[8], s, &rs2);
        _vector_i_sub(psi, rs2.c1, rs2.c3);
        _su3_inverse_multiply(chi, u[7], psi);
        _vector_add_assign(rs.c1, chi);
        _vector_i_add_assign(rs.c3, chi);

        _vector_i_add(psi, rs2.c2, rs2.c4);
        _su3_inverse_multiply(chi, u[7], psi);
        _vector_add_assign(rs.c2, chi);
        _vector_i_sub_assign(rs.c4, chi);
    }
    __syncthreads();

    _vector_mul_assign(rs.c1, coe);
    _vector_mul_assign(rs.c2, coe);
    _vector_mul_assign(rs.c3, coe);
    _vector_mul_assign(rs.c4, coe);

    return rs;
}

template <int vol, int sign>
static __device__ __forceinline__ void hopping_site_pushN(const int dirs, const int sites[8], const su3 u[8], spinor s,
                                                          spinor_field *r) {
    register su3_vector psi, chi;
    constexpr float ceo = 0.5;

    _vector_mul_assign(s.c1, sign * ceo);
    _vector_mul_assign(s.c2, sign * ceo);
    _vector_mul_assign(s.c3, sign * ceo);
    _vector_mul_assign(s.c4, sign * ceo);

    /******************************* direction +0 *********************************/
    __syncthreads();

    if (dirs & DIR0) {
        spinor t;
        loadSpinor<vol>(sites[0], r, &t);
        _vector_sub(psi, s.c1, s.c3);
        _su3_inverse_multiply(chi, u[0], psi);
        _vector_add_assign(t.c1, chi);
        _vector_sub_assign(t.c3, chi);

        _vector_sub(psi, s.c2, s.c4);
        _su3_inverse_multiply(chi, u[0], psi);
        _vector_add_assign(t.c2, chi);
        _vector_sub_assign(t.c4, chi);
        setSpinor<vol>(sites[0], r, &t);
    }

    /******************************* direction -0 *********************************/

    __syncthreads();
    if (dirs & DIR1) {
        spinor t;
        loadSpinor<vol>(sites[1], r, &t);
        _vector_add(psi, s.c1, s.c3);
        _su3_multiply(chi, u[1], psi);
        _vector_add_assign(t.c1, chi);
        _vector_add_assign(t.c3, chi);

        _vector_add(psi, s.c2, s.c4);
        _su3_multiply(chi, u[1], psi);
        _vector_add_assign(t.c2, chi);
        _vector_add_assign(t.c4, chi);
        setSpinor<vol>(sites[1], r, &t);
    }

    /******************************* direction +1 *********************************/

    __syncthreads();
    if (dirs & DIR2) {
        spinor t;
        loadSpinor<vol>(sites[2], r, &t);

        _vector_i_sub(psi, s.c1, s.c4);
        _su3_inverse_multiply(chi, u[2], psi);
        _vector_add_assign(t.c1, chi);
        _vector_i_add_assign(t.c4, chi);

        _vector_i_sub(psi, s.c2, s.c3);
        _su3_inverse_multiply(chi, u[2], psi);
        _vector_add_assign(t.c2, chi);
        _vector_i_add_assign(t.c3, chi);

        setSpinor<vol>(sites[2], r, &t);
    }

    /******************************* direction -1 *********************************/

    __syncthreads();
    if (dirs & DIR3) {
        spinor t;
        loadSpinor<vol>(sites[3], r, &t);

        _vector_i_add(psi, s.c1, s.c4);
        _su3_multiply(chi, u[3], psi);
        _vector_add_assign(t.c1, chi);
        _vector_i_sub_assign(t.c4, chi);

        _vector_i_add(psi, s.c2, s.c3);
        _su3_multiply(chi, u[3], psi);
        _vector_add_assign(t.c2, chi);
        _vector_i_sub_assign(t.c3, chi);

        setSpinor<vol>(sites[3], r, &t);
    }

    /******************************* direction +2 *********************************/

    __syncthreads();
    if (dirs & DIR4) {
        spinor t;
        loadSpinor<vol>(sites[4], r, &t);

        _vector_sub(psi, s.c1, s.c4);
        _su3_inverse_multiply(chi, u[4], psi);
        _vector_add_assign(t.c1, chi);
        _vector_sub_assign(t.c4, chi);

        _vector_add(psi, s.c2, s.c3);
        _su3_inverse_multiply(chi, u[4], psi);
        _vector_add_assign(t.c2, chi);
        _vector_add_assign(t.c3, chi);

        setSpinor<vol>(sites[4], r, &t);
    }

    /******************************* direction -2 *********************************/

    __syncthreads();
    if (dirs & DIR5) {
        spinor t;
        loadSpinor<vol>(sites[5], r, &t);

        _vector_add(psi, s.c1, s.c4);
        _su3_multiply(chi, u[5], psi);
        _vector_add_assign(t.c1, chi);
        _vector_add_assign(t.c4, chi);

        _vector_sub(psi, s.c2, s.c3);
        _su3_multiply(chi, u[5], psi);
        _vector_add_assign(t.c2, chi);
        _vector_sub_assign(t.c3, chi);

        setSpinor<vol>(sites[5], r, &t);
    }

    /******************************* direction +3 *********************************/

    __syncthreads();
    if (dirs & DIR6) {
        spinor t;
        loadSpinor<vol>(sites[6], r, &t);

        _vector_i_sub(psi, s.c1, s.c3);
        _su3_inverse_multiply(chi, u[6], psi);
        _vector_add_assign(t.c1, chi);
        _vector_i_add_assign(t.c3, chi);

        _vector_i_add(psi, s.c2, s.c4);
        _su3_inverse_multiply(chi, u[6], psi);
        _vector_add_assign(t.c2, chi);
        _vector_i_sub_assign(t.c4, chi);

        setSpinor<vol>(sites[6], r, &t);
    }

    /******************************* direction -3 *********************************/

    __syncthreads();
    if (dirs & DIR7) {
        spinor t;

        loadSpinor<vol>(sites[7], r, &t);

        _vector_i_add(psi, s.c1, s.c3);
        _su3_multiply(chi, u[7], psi);
        _vector_add_assign(t.c1, chi);
        _vector_i_sub_assign(t.c3, chi);

        _vector_i_sub(psi, s.c2, s.c4);
        _su3_multiply(chi, u[7], psi);
        _vector_add_assign(t.c2, chi);
        _vector_i_add_assign(t.c4, chi);

        setSpinor<vol>(sites[7], r, &t);
    }
    __syncthreads();
}

static __device__ __forceinline__ spinor hopping_load_siteN2(const unsigned dir, const int sites[9],
                                                             su3_field *__restrict__ dlinks[],
                                                             const spinor_field __restrict__ *s, spinor &rs) {
    constexpr spinor s0 = { { { 0 } } };
    register unsigned dirs = dir;
    register spinor rs2;
    register su3_vector psi, chi;
    constexpr double coe = -0.5;
    register su3 u;
    constexpr int vol = SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3 / 2;

    /******************************* direction +0 *********************************/

    if (dirs & DIR0) {
        loadSU3T<su3_field, su3, VOLUME / 2>(sites[0] - vol, dlinks[0], &u);

        loadSpinor(sites[1], s, &rs2);

        _vector_add(psi, rs2.c1, rs2.c3);
        _su3_multiply(rs.c1, u, psi);
        rs.c3 = rs.c1;

        _vector_add(psi, rs2.c2, rs2.c4);
        _su3_multiply(rs.c2, u, psi);
        rs.c4 = rs.c2;
    } else {
        rs = s0;
    }
    __syncthreads();

    /******************************* direction -0 *********************************/

    if (dirs & DIR1) {
        loadSU3T<su3_field, su3, VOLUME / 2>(sites[0] - vol, dlinks[1], &u);

        loadSpinor(sites[2], s, &rs2);
        _vector_sub(psi, rs2.c1, rs2.c3);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c1, chi);
        _vector_sub_assign(rs.c3, chi);

        _vector_sub(psi, rs2.c2, rs2.c4);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c2, chi);
        _vector_sub_assign(rs.c4, chi);
    }

    /******************************* direction +1 *********************************/
    __syncthreads();

    if (dirs & DIR2) {
        loadSU3T<su3_field, su3, VOLUME / 2>(sites[0] - vol, dlinks[2], &u);

        loadSpinor(sites[3], s, &rs2);

        _vector_i_add(psi, rs2.c1, rs2.c4);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(rs.c1, chi);
        _vector_i_sub_assign(rs.c4, chi);

        _vector_i_add(psi, rs2.c2, rs2.c3);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(rs.c2, chi);
        _vector_i_sub_assign(rs.c3, chi);
    }

    /******************************* direction -1 *********************************/
    __syncthreads();

    if (dirs & DIR3) {
        loadSU3T<su3_field, su3, VOLUME / 2>(sites[0] - vol, dlinks[3], &u);

        loadSpinor(sites[4], s, &rs2);
        _vector_i_sub(psi, rs2.c1, rs2.c4);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c1, chi);
        _vector_i_add_assign(rs.c4, chi);

        _vector_i_sub(psi, rs2.c2, rs2.c3);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c2, chi);
        _vector_i_add_assign(rs.c3, chi);
    }

    /******************************* direction +2 *********************************/
    __syncthreads();

    if (dirs & DIR4) {
        loadSU3T<su3_field, su3, VOLUME / 2>(sites[0] - vol, dlinks[4], &u);

        loadSpinor(sites[5], s, &rs2);
        _vector_add(psi, rs2.c1, rs2.c4);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(rs.c1, chi);
        _vector_add_assign(rs.c4, chi);

        _vector_sub(psi, rs2.c2, rs2.c3);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(rs.c2, chi);
        _vector_sub_assign(rs.c3, chi);
    }

    /******************************* direction -2 *********************************/
    __syncthreads();

    if (dirs & DIR5) {
        loadSU3T<su3_field, su3, VOLUME / 2>(sites[0] - vol, dlinks[5], &u);

        loadSpinor(sites[6], s, &rs2);
        _vector_sub(psi, rs2.c1, rs2.c4);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c1, chi);
        _vector_sub_assign(rs.c4, chi);

        _vector_add(psi, rs2.c2, rs2.c3);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c2, chi);
        _vector_add_assign(rs.c3, chi);
    }

    /******************************* direction +3 *********************************/
    __syncthreads();

    if (dirs & DIR6) {
        loadSU3T<su3_field, su3, VOLUME / 2>(sites[0] - vol, dlinks[6], &u);

        loadSpinor(sites[7], s, &rs2);
        _vector_i_add(psi, rs2.c1, rs2.c3);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(rs.c1, chi);
        _vector_i_sub_assign(rs.c3, chi);

        _vector_i_sub(psi, rs2.c2, rs2.c4);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(rs.c2, chi);
        _vector_i_add_assign(rs.c4, chi);
    }

    /******************************* direction -3 *********************************/
    __syncthreads();

    if (dirs & DIR7) {
        loadSU3T<su3_field, su3, VOLUME / 2>(sites[0] - vol, dlinks[7], &u);

        loadSpinor(sites[8], s, &rs2);
        _vector_i_sub(psi, rs2.c1, rs2.c3);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c1, chi);
        _vector_i_add_assign(rs.c3, chi);

        _vector_i_add(psi, rs2.c2, rs2.c4);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(rs.c2, chi);
        _vector_i_sub_assign(rs.c4, chi);
    }
    __syncthreads();

    _vector_mul_assign(rs.c1, coe);
    _vector_mul_assign(rs.c2, coe);
    _vector_mul_assign(rs.c3, coe);
    _vector_mul_assign(rs.c4, coe);

    return rs;
}

template <int vol, int sign>
static __device__ __forceinline__ void hopping_site_load_pushN(const int dirs, const int sites[9],
                                                               su3_field *__restrict__ dlinks[], spinor s, spinor_field *r) {
    register su3_vector psi, chi;
    constexpr float ceo = 0.5;
    register su3 u;
    const int s0 = sites[0] - SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3 / 2;

    _vector_mul_assign(s.c1, sign * ceo);
    _vector_mul_assign(s.c2, sign * ceo);
    _vector_mul_assign(s.c3, sign * ceo);
    _vector_mul_assign(s.c4, sign * ceo);

    /******************************* direction +0 *********************************/
    __syncthreads();

    if (dirs & DIR0) {
        spinor t;
        loadSU3T<su3_field, su3, VOLUME / 2>(s0, dlinks[0], &u);

        loadSpinor<vol>(sites[1], r, &t);
        _vector_sub(psi, s.c1, s.c3);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(t.c1, chi);
        _vector_sub_assign(t.c3, chi);

        _vector_sub(psi, s.c2, s.c4);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(t.c2, chi);
        _vector_sub_assign(t.c4, chi);
        setSpinor<vol>(sites[1], r, &t);
    }

    /******************************* direction -0 *********************************/

    __syncthreads();
    if (dirs & DIR1) {
        loadSU3T<su3_field, su3, VOLUME / 2>(s0, dlinks[1], &u);

        spinor t;
        loadSpinor<vol>(sites[2], r, &t);
        _vector_add(psi, s.c1, s.c3);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(t.c1, chi);
        _vector_add_assign(t.c3, chi);

        _vector_add(psi, s.c2, s.c4);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(t.c2, chi);
        _vector_add_assign(t.c4, chi);
        setSpinor<vol>(sites[2], r, &t);
    }

    /******************************* direction +1 *********************************/

    __syncthreads();
    if (dirs & DIR2) {
        loadSU3T<su3_field, su3, VOLUME / 2>(s0, dlinks[2], &u);

        spinor t;
        loadSpinor<vol>(sites[3], r, &t);

        _vector_i_sub(psi, s.c1, s.c4);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(t.c1, chi);
        _vector_i_add_assign(t.c4, chi);

        _vector_i_sub(psi, s.c2, s.c3);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(t.c2, chi);
        _vector_i_add_assign(t.c3, chi);

        setSpinor<vol>(sites[3], r, &t);
    }

    /******************************* direction -1 *********************************/

    __syncthreads();
    if (dirs & DIR3) {
        loadSU3T<su3_field, su3, VOLUME / 2>(s0, dlinks[3], &u);

        spinor t;
        loadSpinor<vol>(sites[4], r, &t);

        _vector_i_add(psi, s.c1, s.c4);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(t.c1, chi);
        _vector_i_sub_assign(t.c4, chi);

        _vector_i_add(psi, s.c2, s.c3);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(t.c2, chi);
        _vector_i_sub_assign(t.c3, chi);

        setSpinor<vol>(sites[4], r, &t);
    }

    /******************************* direction +2 *********************************/

    __syncthreads();
    if (dirs & DIR4) {
        loadSU3T<su3_field, su3, VOLUME / 2>(s0, dlinks[4], &u);

        spinor t;
        loadSpinor<vol>(sites[5], r, &t);

        _vector_sub(psi, s.c1, s.c4);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(t.c1, chi);
        _vector_sub_assign(t.c4, chi);

        _vector_add(psi, s.c2, s.c3);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(t.c2, chi);
        _vector_add_assign(t.c3, chi);

        setSpinor<vol>(sites[5], r, &t);
    }

    /******************************* direction -2 *********************************/

    __syncthreads();
    if (dirs & DIR5) {
        loadSU3T<su3_field, su3, VOLUME / 2>(s0, dlinks[5], &u);

        spinor t;
        loadSpinor<vol>(sites[6], r, &t);

        _vector_add(psi, s.c1, s.c4);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(t.c1, chi);
        _vector_add_assign(t.c4, chi);

        _vector_sub(psi, s.c2, s.c3);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(t.c2, chi);
        _vector_sub_assign(t.c3, chi);

        setSpinor<vol>(sites[6], r, &t);
    }

    /******************************* direction +3 *********************************/

    __syncthreads();
    if (dirs & DIR6) {
        loadSU3T<su3_field, su3, VOLUME / 2>(s0, dlinks[6], &u);

        spinor t;
        loadSpinor<vol>(sites[7], r, &t);

        _vector_i_sub(psi, s.c1, s.c3);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(t.c1, chi);
        _vector_i_add_assign(t.c3, chi);

        _vector_i_add(psi, s.c2, s.c4);
        _su3_inverse_multiply(chi, u, psi);
        _vector_add_assign(t.c2, chi);
        _vector_i_sub_assign(t.c4, chi);

        setSpinor<vol>(sites[7], r, &t);
    }

    /******************************* direction -3 *********************************/

    __syncthreads();
    if (dirs & DIR7) {
        loadSU3T<su3_field, su3, VOLUME / 2>(s0, dlinks[7], &u);

        spinor t;

        loadSpinor<vol>(sites[8], r, &t);

        _vector_i_add(psi, s.c1, s.c3);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(t.c1, chi);
        _vector_i_sub_assign(t.c3, chi);

        _vector_i_sub(psi, s.c2, s.c4);
        _su3_multiply(chi, u, psi);
        _vector_add_assign(t.c2, chi);
        _vector_i_add_assign(t.c4, chi);

        setSpinor<vol>(sites[8], r, &t);
    }
    __syncthreads();
}

#endif
