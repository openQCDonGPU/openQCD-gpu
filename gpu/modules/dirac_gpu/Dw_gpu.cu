/*******************************************************************************
*
* File Dw_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Implements the O(a)-improved Wilson-Dirac operator D on the GPU in single and double precision.
* The file provides bulk and block-structured kernels (with and without temporal boundary handling)
* that implement the CSW  term and the nearest-neighbour hopping term (via hopping_site.cuh),
* including twisted-mass and even/odd options and MPI domain-boundary exchanges.
*
*
* __host__ void Dw_dble_gpu(double mu, spinor_field_dble *s, spinor_field_dble *r)
* Host interface for the double-precision Wilson-Dirac operator. Manages halo communication,
* chooses the appropriate bulk or boundary kernel, applies twisted-mass options, and stores Dw s into r.
*
* __host__ void Dw_gpu(float mu, spinor_field *s, spinor_field *r)
* Host interface for the single-precision Wilson-Dirac operator. Handles halo exchange,
* selects boundary vs bulk kernel based on bc_type and cpr[0], dispatches twisted-mass / non-twisted
* variants via eoflg, and writes Dw s into r.
*
* __host__  void Dw_blk_gpu(float mu, spinor_field *s, spinor_field *r)
* Host wrapper to apply the single-precision Wilson-Dirac operator on the SAP/DFL block grid.
* Selects boundary-aware vs bulk block kernels based on bc_type and MPI rank, using SW and link
* fields on the device.
*
* __host__  void Dw_blk_dble_gpu(double mu, spinor_field_dble *s, spinor_field_dble *r)
* Host wrapper for the double-precision block-grid Wilson-Dirac operator. Dispatches the appropriate
* block kernel (with or without temporal boundaries, with or without twisted mass) using
* double-precision fields.
*
* template <int eoflg>
* __global__ static void Dw_bulk(float mu, links_t lks, pauli_field *dpauli, spinor_field *s, spinor_field *r)
* Kernel: Applies the single-precision O(a)-improved Wilson-Dirac operator on the full local lattice
* without special temporal boundary treatment. For each site, adds the SW (clover) term and the hopping
* contribution (via hopping_site), with optional even/odd twisted-mass modification controlled by eoflg.
*
* template <int eoflg>
* __global__ static void Dw_bulk_bc(float mu, links_t lks, pauli_field *dpauli, spinor_field *s, spinor_field *r, int t0, int t1)
* Kernel: As Dw_bulk, but enforces Dirichlet-like temporal boundary conditions at time slices t0 and t1:
* spinors are zeroed there and no hopping across these boundaries is applied.
*
* template <int eoflg>
* __global__ static void Dw_bulk_dble(double mu, links_dble_t lks, const pauli_field_dble *dpauli, const spinor_field_dble *s, spinor_field_dble *r)
* Kernel: Double-precision analogue of Dw_bulk: applies SW term and hopping term in full volume,
* with optional even/odd twisted mass, using double-precision gauge and spinor fields.
*
* template <int eoflg>
* __global__ static void Dw_bulk_bc_dble(double mu, links_dble_t lks, const pauli_field_dble *dpauli, const spinor_field_dble *s, spinor_field_dble *r, int t0, int t1)
* Double-precision analogue of Dw_bulk_bc: applies D while zeroing spinors and forbidding propagation
* at temporal boundaries t0 and t1.
*
* template <int B0, int B1, int B2, int B3, int tmflg>
* __global__ static void Dw_bulk_blk(float mu0, links_t lks, pauli_field *dpauli, spinor_field *s, spinor_field *r)
* Kernel: Block-structured single-precision kernel: applies Dw on a SAP/DFL-sized block grid using neighbor_blk_lex_eo_global,
* including SW term and hopping_site contributions.
* The tmflg parameter controls whether the twisted-mass term is switched off on odd sites.
*
* template <int B0, int B1, int B2, int B3, int tmflg>
* __global__ static  void Dw_bulk_blk_dble(double mu0, links_dble_t lks, pauli_field_dble *dpauli, spinor_field_dble *s, spinor_field_dble *r)
* Kernel: Double-precision block version of Dw_bulk_blk, using double-precision gauge, SW and spinor fields for block-local application of D.
*
* template <int B0, int B1, int B2, int B3, int tmflg>
* __global__ static  void Dw_bulk_blk_bc(float mu0, links_t lks, pauli_field *dpauli, spinor_field *s, spinor_field *r, int t0, int t1)
* Kernel: Block-structured single-precision kernel with temporal boundary handling: applies D inside blocks while zeroing and excluding sites
* at t0/t1, respecting twisted-mass and block geometry.
*
* template <int B0, int B1, int B2, int B3, int tmflg>
* __global__ static  void Dw_bulk_blk_dble_bc(double mu0, links_dble_t lks, pauli_field_dble *dpauli, spinor_field_dble *s, spinor_field_dble *r, int t0, int t1)
* Kernel: Double-precision analogue of Dw_bulk_blk_bc: evaluates D on block grids with explicit temporal boundaries and optional twisted-mass structure.
*
*******************************************************************************/

extern "C" {
#include "su3.h"
#include "global.h"
#include "flags.h"
}

#include "hopping_site.cuh"

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

#include "sw_term_gpu.h"
#include "data_gpu.h"
#include "gpu_geometry.cuh"
#include "gpu.h"
#include "uflds_gpu.h"
#include "pauli.cuh"
#include "dirac_gpu.h"
#include "nthread_gpu.h"

#ifndef _vector_mul_assign
#define _vector_mul_assign(r, c) \
    (r).c1.re *= (c);            \
    (r).c1.im *= (c);            \
    (r).c2.re *= (c);            \
    (r).c2.im *= (c);            \
    (r).c3.re *= (c);            \
    (r).c3.im *= (c)
#endif

template <int eoflg>
__global__ static void Dw_bulk(float mu, links_t lks, pauli_field *dpauli, spinor_field *s, spinor_field *r) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    register spin_t rs;
    register spin_t rs2 = { { { 0 } } };
    register pauli m;
    int sites[9];
    unsigned dirs;

    if (ix >= VOLUME) { return; }

    index_nglobal(ix, sites, &dirs);

    loadSpinor(sites[0], s, &rs.s);

    if ((eoflg == 1) && (dirs & (1UL << 8))) { mu = 0.0; }

    loadPauli<0>(sites[0], dpauli, &m);
    mul_pauli_gpu(mu, &m, rs.w, rs.w);
    loadPauli<1>(sites[0], dpauli, &m);
    mul_pauli_gpu(-mu, &m, rs.w + 1, rs.w + 1);

    rs2.s = hopping_site<spinor, su3_vector, su3, links_t, spinor_field, su3_field>(dirs, sites, lks, s);

    _vector_add_assign(rs.s.c1, rs2.s.c1);
    _vector_add_assign(rs.s.c2, rs2.s.c2);
    _vector_add_assign(rs.s.c3, rs2.s.c3);
    _vector_add_assign(rs.s.c4, rs2.s.c4);

    setSpinor(sites[0], r, &(rs.s));
}

template <int eoflg>
__global__ static void Dw_bulk_bc(float mu, links_t lks, pauli_field *dpauli, spinor_field *s, spinor_field *r, int t0,
                                  int t1) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    register spin_t rs;
    register spin_t rs2 = { { { 0 } } };
    register pauli m;
    int sites[9];
    unsigned dirs;

    if (ix >= VOLUME) { return; }

    int t = index_nglobal(ix, sites, &dirs);
    if ((t == t0) || (t == t1)) {
        zeroSpinor(sites[0], r);
        zeroSpinor(sites[0], s);

        return;
    }

    loadSpinor(sites[0], s, &rs.s);

    if ((eoflg == 1) && (dirs & (1UL << 8))) { mu = 0.0; }

    loadPauli<0>(sites[0], dpauli, &m);
    mul_pauli_gpu(mu, &m, rs.w, rs.w);
    loadPauli<1>(sites[0], dpauli, &m);
    mul_pauli_gpu(-mu, &m, rs.w + 1, rs.w + 1);

    rs2.s = hopping_site<spinor, su3_vector, su3, links_t, spinor_field, su3_field>(dirs, sites, lks, s);

    _vector_add_assign(rs.s.c1, rs2.s.c1);
    _vector_add_assign(rs.s.c2, rs2.s.c2);
    _vector_add_assign(rs.s.c3, rs2.s.c3);
    _vector_add_assign(rs.s.c4, rs2.s.c4);

    setSpinor(sites[0], r, &(rs.s));
}

__host__ void Dw_gpu(float mu, spinor_field *s, spinor_field *r) {
    links_t uf = get_links_device();
    pauli_field *pf = swfld_gpu();
    tm_parms_t tm = tm_parms();
    int bc = bc_type();
#if (NPROC > 1)
    Dw_send(s, uf);
#endif
    if (((cpr[0] == 0) && (bc != 3)) || ((cpr[0] == (NPROC0 - 1)) && (bc == 0))) {
        int t0 = -1, t1 = -1;
        if (cpr[0] == 0) { t0 = 0; }
        if ((cpr[0] == NPROC0 - 1) && (bc == 0)) { t1 = L0 - 1; }

        if (tm.eoflg == 0) {
            Dw_bulk_bc<0><<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(mu, uf, pf, s, r, t0, t1);
        } else {
            Dw_bulk_bc<1><<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(mu, uf, pf, s, r, t0, t1);
        }
    } else {
        if (tm.eoflg == 0) {
            Dw_bulk<0><<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(mu, uf, pf, s, r);
        } else {
            Dw_bulk<1><<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(mu, uf, pf, s, r);
        }
    }
#if (NPROC > 1)
    Dw_rcv(r, uf);
#endif
}

/* Application of the Dirac operator. The computation is done to get the result for
 * one site, which is the return value. All is done by "pull", i.e. we do not compute
 * the partial contributions on the neighboring sites.
 * The values of the 8 links are passed in the links[] array, the values of the
 * corresponding spinors in s[]. dirs is the mask which tells the current site
 * in on one of the boundaries.
 */

template <int eoflg>
__global__ static void Dw_bulk_dble(double mu, links_dble_t lks, const pauli_field_dble *dpauli, const spinor_field_dble *s,
                                    spinor_field_dble *r) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    spin_dble_t __align__(32) rs = { 0 };
    spin_dble_t __align__(32) rs2 = { 0 };
    pauli_dble __align__(32) m;
    int sites[9];
    unsigned dirs;

    if (ix >= VOLUME) { return; }

    index_nglobal(ix, sites, &dirs);

    if ((eoflg == 1) && (dirs & (1UL << 8))) { mu = 0.0; }

    loadSpinor_dble(sites[0], s, &rs.s);

    loadPauli_dble<0>(sites[0], dpauli, &m);
    mul_pauli_gpu(mu, &m, rs.w, rs.w);
    loadPauli_dble<1>(sites[0], dpauli, &m);
    mul_pauli_gpu(-mu, &m, rs.w + 1, rs.w + 1);

    rs2.s = hopping_site<spinor_dble, su3_vector_dble, su3_dble, links_dble_t, spinor_field_dble, su3_field_dble>(dirs, sites,
                                                                                                                  lks, s);

    _vector_add_assign(rs.s.c1, rs2.s.c1);
    _vector_add_assign(rs.s.c2, rs2.s.c2);
    _vector_add_assign(rs.s.c3, rs2.s.c3);
    _vector_add_assign(rs.s.c4, rs2.s.c4);

    setSpinor_dble(sites[0], r, &(rs.s));
}

template <int eoflg>
__global__ static void Dw_bulk_bc_dble(double mu, links_dble_t lks, const pauli_field_dble *dpauli, const spinor_field_dble *s,
                                       spinor_field_dble *r, int t0, int t1) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    spin_dble_t __align__(32) rs = { 0 };
    spin_dble_t __align__(32) rs2 = { 0 };
    pauli_dble __align__(32) m;
    int sites[9];
    unsigned dirs;

    if (ix >= VOLUME) { return; }

    int t = index_nglobal(ix, sites, &dirs);

    if ((t == t0) || (t == t1)) {
        zeroSpinor(sites[0], r);
        return;
    }

    if ((eoflg == 1) && (dirs & (1UL << 8))) { mu = 0.0; }

    loadSpinor_dble(sites[0], s, &rs.s);

    loadPauli_dble<0>(sites[0], dpauli, &m);
    mul_pauli_gpu(mu, &m, rs.w, rs.w);
    loadPauli_dble<1>(sites[0], dpauli, &m);
    mul_pauli_gpu(-mu, &m, rs.w + 1, rs.w + 1);

    rs2.s = hopping_site<spinor_dble, su3_vector_dble, su3_dble, links_dble_t, spinor_field_dble, su3_field_dble>(dirs, sites,
                                                                                                                  lks, s);

    _vector_add_assign(rs.s.c1, rs2.s.c1);
    _vector_add_assign(rs.s.c2, rs2.s.c2);
    _vector_add_assign(rs.s.c3, rs2.s.c3);
    _vector_add_assign(rs.s.c4, rs2.s.c4);

    setSpinor_dble(sites[0], r, &(rs.s));
}

__host__ void Dw_dble_gpu(double mu, spinor_field_dble *s, spinor_field_dble *r) {
    links_dble_t uf = get_links_dble_device();
    pauli_field_dble *pf = swdfld_gpu();
    tm_parms_t tm = tm_parms();
    int bc = bc_type();

#if (NPROC > 1)
    Dw_send_dble(s, uf);
#endif

    if (((cpr[0] == 0) && (bc != 3)) || ((cpr[0] == (NPROC0 - 1)) && (bc == 0))) {
        int t0 = -1, t1 = -1;
        if (cpr[0] == 0) { t0 = 0; }
        if ((cpr[0] == NPROC0 - 1) && bc == 0) { t1 = L0 - 1; }

        if (tm.eoflg == 0) {
            Dw_bulk_bc_dble<0><<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(mu, uf, pf, s, r, t0, t1);
        } else {
            Dw_bulk_bc_dble<1><<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(mu, uf, pf, s, r, t0, t1);
        }
    } else {
        if (tm.eoflg == 0) {
            Dw_bulk_dble<0><<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(mu, uf, pf, s, r);
        } else {
            Dw_bulk_dble<1><<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(mu, uf, pf, s, r);
        }
    }

#if (NPROC > 1)
    Dw_rcv_dble(r, uf);
#endif
}

/*     Block routines   */

template <int B0, int B1, int B2, int B3, int tmflg>
__global__ static void Dw_bulk_blk(float mu0, links_t lks, pauli_field *dpauli, spinor_field *s, spinor_field *r) {
    float mu;
    int ix, iy = blockIdx.y;
    register spin_t rs;
    register spinor rs2;
    register pauli m;
    int sites[9];
    unsigned dirs;

    if (threadIdx.x >= B0 * B1 * B2 * B3) { return; }
    if (iy >= VOLUME / (B0 * B1 * B2 * B3)) { return; }

    for (ix = threadIdx.x; ix < B0 * B1 * B2 * B3; ix += blockDim.x) {
        neighbor_blk_lex_eo_global<B0, B1, B2, B3>(ALL_PTS, iy, ix, sites, &dirs);

        if ((tmflg == 1) && (dirs & (1UL << 8))) {
            mu = 0.0;
        } else {
            mu = mu0;
        }

        loadSpinor(sites[0], s, &rs.s);
        loadPauli<0>(sites[0], dpauli, &m);
        mul_pauli_gpu(mu, &m, rs.w, rs.w);
        loadPauli<1>(sites[0], dpauli, &m);
        mul_pauli_gpu(-mu, &m, rs.w + 1, rs.w + 1);

        rs2 = hopping_site<spinor, su3_vector, su3, links_t, spinor_field, su3_field>(dirs, sites, lks, s);

        _vector_add_assign(rs.s.c1, rs2.c1);
        _vector_add_assign(rs.s.c2, rs2.c2);
        _vector_add_assign(rs.s.c3, rs2.c3);
        _vector_add_assign(rs.s.c4, rs2.c4);

        setSpinor(sites[0], r, &(rs.s));
    }
}

template <int B0, int B1, int B2, int B3, int tmflg>
__global__ static void Dw_bulk_blk_dble(double mu0, links_dble_t lks, pauli_field_dble *dpauli, spinor_field_dble *s,
                                        spinor_field_dble *r) {
    double mu;
    int ix, iy = blockIdx.y;
    register spin_dble_t rs;
    register spinor_dble rs2;
    register pauli_dble m;
    int sites[9];
    unsigned dirs;

    if (threadIdx.x >= B0 * B1 * B2 * B3) { return; }
    if (iy >= VOLUME / (B0 * B1 * B2 * B3)) { return; }

    for (ix = threadIdx.x; ix < B0 * B1 * B2 * B3; ix += blockDim.x) {
        neighbor_blk_lex_eo_global<B0, B1, B2, B3>(ALL_PTS, iy, ix, sites, &dirs);

        if ((tmflg == 1) && (dirs & (1UL << 8))) {
            mu = 0.0;
        } else {
            mu = mu0;
        }

        loadSpinor_dble(sites[0], s, &rs.s);
        loadPauli_dble<0>(sites[0], dpauli, &m);
        mul_pauli_gpu(mu, &m, rs.w, rs.w);
        loadPauli_dble<1>(sites[0], dpauli, &m);
        mul_pauli_gpu(-mu, &m, rs.w + 1, rs.w + 1);

        rs2 = hopping_site<spinor_dble, su3_vector_dble, su3_dble, links_dble_t, spinor_field_dble, su3_field_dble>(dirs, sites,
                                                                                                                    lks, s);

        _vector_add_assign(rs.s.c1, rs2.c1);
        _vector_add_assign(rs.s.c2, rs2.c2);
        _vector_add_assign(rs.s.c3, rs2.c3);
        _vector_add_assign(rs.s.c4, rs2.c4);

        setSpinor_dble(sites[0], r, &(rs.s));
    }
}

template <int B0, int B1, int B2, int B3, int tmflg>
__global__ static void Dw_bulk_blk_bc(float mu0, links_t lks, pauli_field *dpauli, spinor_field *s, spinor_field *r, int t0,
                                      int t1) {
    float mu;
    int ix, iy = blockIdx.y;
    register spin_t rs;
    register spinor rs2;
    register pauli m;
    int sites[9];
    unsigned dirs;

    if (threadIdx.x >= B0 * B1 * B2 * B3) { return; }
    if (iy >= VOLUME / (B0 * B1 * B2 * B3)) { return; }

    for (ix = threadIdx.x; ix < B0 * B1 * B2 * B3; ix += blockDim.x) {
        int t = neighbor_blk_lex_eo_global<B0, B1, B2, B3>(ALL_PTS, iy, ix, sites, &dirs);
        if ((t == t0) || (t == t1)) {
            zeroSpinor(sites[0], r);
            continue;
        }
        if ((tmflg == 1) && (dirs & (1UL << 8))) {
            mu = 0.0;
        } else {
            mu = mu0;
        }

        loadSpinor(sites[0], s, &rs.s);
        loadPauli<0>(sites[0], dpauli, &m);
        mul_pauli_gpu(mu, &m, rs.w, rs.w);
        loadPauli<1>(sites[0], dpauli, &m);
        mul_pauli_gpu(-mu, &m, rs.w + 1, rs.w + 1);

        rs2 = hopping_site<spinor, su3_vector, su3, links_t, spinor_field, su3_field>(dirs, sites, lks, s);

        _vector_add_assign(rs.s.c1, rs2.c1);
        _vector_add_assign(rs.s.c2, rs2.c2);
        _vector_add_assign(rs.s.c3, rs2.c3);
        _vector_add_assign(rs.s.c4, rs2.c4);

        setSpinor(sites[0], r, &(rs.s));
    }
}

template <int B0, int B1, int B2, int B3, int tmflg>
__global__ static void Dw_bulk_blk_dble_bc(double mu0, links_dble_t lks, pauli_field_dble *dpauli, spinor_field_dble *s,
                                           spinor_field_dble *r, int t0, int t1) {
    double mu;
    int ix, iy = blockIdx.y;
    register spin_dble_t rs;
    register spinor_dble rs2;
    register pauli_dble m;
    int sites[9];
    unsigned dirs;

    if (threadIdx.x >= B0 * B1 * B2 * B3) { return; }
    if (iy >= VOLUME / (B0 * B1 * B2 * B3)) { return; }

    for (ix = threadIdx.x; ix < B0 * B1 * B2 * B3; ix += blockDim.x) {
        int t = neighbor_blk_lex_eo_global<B0, B1, B2, B3>(ALL_PTS, iy, ix, sites, &dirs);
        if ((t == t0) || (t == t1)) {
            zeroSpinor(sites[0], r);
            continue;
        }
        if ((tmflg == 1) && (dirs & (1UL << 8))) {
            mu = 0.0;
        } else {
            mu = mu0;
        }

        loadSpinor_dble(sites[0], s, &(rs.s));
        loadPauli_dble<0>(sites[0], dpauli, &m);
        mul_pauli_gpu(mu, &m, rs.w, rs.w);
        loadPauli_dble<1>(sites[0], dpauli, &m);
        mul_pauli_gpu(-mu, &m, rs.w + 1, rs.w + 1);

        rs2 = hopping_site<spinor_dble, su3_vector_dble, su3_dble, links_dble_t, spinor_field_dble, su3_field_dble>(dirs, sites,
                                                                                                                    lks, s);

        _vector_add_assign(rs.s.c1, rs2.c1);
        _vector_add_assign(rs.s.c2, rs2.c2);
        _vector_add_assign(rs.s.c3, rs2.c3);
        _vector_add_assign(rs.s.c4, rs2.c4);

        setSpinor_dble(sites[0], r, &(rs.s));
    }
}

__host__ void Dw_blk_gpu(float mu, spinor_field *s, spinor_field *r) {
    links_t uf = get_links_device();
    pauli_field *pf = swfld_gpu();
    tm_parms_t tm = tm_parms();
    int bc = bc_type();
    if (((cpr[0] == 0) && (bc != 3)) || ((cpr[0] == (NPROC0 - 1)) && (bc == 0))) {
        int t0 = -1, t1 = -1;
        if (cpr[0] == 0) { t0 = 0; }
        if ((cpr[0] == NPROC0 - 1) && (bc == 0)) { t1 = L0 - 1; }

        if (tm.eoflg == 0) {
            Dw_bulk_blk_bc<DFLBS0, DFLBS1, DFLBS2, DFLBS3, 0><<<dim3(1, DFLVOLUME, 1), NTHREAD_GPU>>>(mu, uf, pf, s, r, t0, t1);
        } else {
            Dw_bulk_blk_bc<DFLBS0, DFLBS1, DFLBS2, DFLBS3, 1><<<dim3(1, DFLVOLUME, 1), NTHREAD_GPU>>>(mu, uf, pf, s, r, t0, t1);
        }
    } else {
        if (tm.eoflg == 0) {
            Dw_bulk_blk<DFLBS0, DFLBS1, DFLBS2, DFLBS3, 0><<<dim3(1, DFLVOLUME, 1), NTHREAD_GPU>>>(mu, uf, pf, s, r);
        } else {
            Dw_bulk_blk<DFLBS0, DFLBS1, DFLBS2, DFLBS3, 1><<<dim3(1, DFLVOLUME, 1), NTHREAD_GPU>>>(mu, uf, pf, s, r);
        }
    }
}

__host__ void Dw_blk_dble_gpu(double mu, spinor_field_dble *s, spinor_field_dble *r) {
    links_dble_t uf = get_links_dble_device();
    pauli_field_dble *pf = swdfld_gpu();
    tm_parms_t tm = tm_parms();
    int bc = bc_type();
    if (((cpr[0] == 0) && (bc != 3)) || ((cpr[0] == (NPROC0 - 1)) && (bc == 0))) {
        int t0 = -1, t1 = -1;
        if (cpr[0] == 0) { t0 = 0; }
        if ((cpr[0] == NPROC0 - 1) && (bc == 0)) { t1 = L0 - 1; }

        if (tm.eoflg == 0) {
            Dw_bulk_blk_dble_bc<DFLBS0, DFLBS1, DFLBS2, DFLBS3, 0>
                <<<dim3(1, DFLVOLUME, 1), NTHREAD_GPU>>>(mu, uf, pf, s, r, t0, t1);
        } else {
            Dw_bulk_blk_dble_bc<DFLBS0, DFLBS1, DFLBS2, DFLBS3, 1>
                <<<dim3(1, DFLVOLUME, 1), NTHREAD_GPU>>>(mu, uf, pf, s, r, t0, t1);
        }
    } else {
        if (tm.eoflg == 0) {
            Dw_bulk_blk_dble<DFLBS0, DFLBS1, DFLBS2, DFLBS3, 0><<<dim3(1, DFLVOLUME, 1), NTHREAD_GPU>>>(mu, uf, pf, s, r);
        } else {
            Dw_bulk_blk_dble<DFLBS0, DFLBS1, DFLBS2, DFLBS3, 1><<<dim3(1, DFLVOLUME, 1), NTHREAD_GPU>>>(mu, uf, pf, s, r);
        }
    }
}
