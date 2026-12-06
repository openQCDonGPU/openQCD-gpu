/*******************************************************************************
*
* File Dw_bnd_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2021-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Communication routines for the Wilson-Dirac operator on the GPU.
*
* The code constructs and applies boundary (halo) contributions required by
* the hopping part of Dw. It packs projected
* Weyl components on the outer faces into send buffers, exchanges them via
* MPI halo-exchange, and then adds the received data back into the boundary
* sites, including the necessary SU(3) transport and spin projectors. Both
* single- and double-precision variants are supported.
*
*
*
* host void Dw_send(spinor_field *s, links_t lks)
* Packs single-precision boundary Weyl components of the spinor field s
* into the EXCH_WEYL_FLT send buffer using fill_bndry(), then starts the
* non-blocking MPI halo exchange for all directions.
*
* host void Dw_rcv(spinor_field *r, links_t lks)
* Completes the single-precision boundary exchange for the Wilson-Dirac
* operator. Waits for directional halo messages, applies temporal boundary
* conditions via the bc mask, and calls add_bndry_pm* kernels to add the
* received Weyl data into the spinor field r at the appropriate boundaries.
*
* host void Dw_send_dble(spinor_field_dble *s, links_dble_t u)
* Double-precision analogue of Dw_send. Packs boundary Weyl components of s
* into the EXCH_WEYL_DBLE send buffer with fill_bndry(), then starts the
* MPI halo exchange for double-precision data.
*
* host void Dw_rcv_dble(spinor_field_dble *r, links_dble_t u)
* Double-precision analogue of Dw_rcv. Waits for completion of Weyl halo
* exchange in all directions, applies temporal boundary rules, and uses the
* add_bndry_pm* kernels with double-precision types to accumulate received
* boundary contributions into r.
*
* template <typename TF, typename TS, typename TW, typename TUF, typename TU, typename TL>
* __global__ void fill_bndry(TF *s, TL ufl,  TW *snd)
* Global kernel that iterates over all boundary indices and dispatches to
* the appropriate fill_bndry* helper for each face. Fills the contiguous
* send buffer snd with projected Weyl boundary data for all directions.
*
* template <typename TF, typename TS, typename TW>
* __device__ static void fill_bndry1(int ix, const TF *__restrict__ s, TW *buf)
* Packs boundary data for the +0 (forward time) face at t = 0 into buf.
* Loads the spinor at the boundary site, applies the appropriate gamma structure
* and stores the resulting Weyl components in the send buffer.
*
* template <typename TF, typename TS, typename TW, typename TUF, typename TU>
* __device__  static void fill_bndry0(int ix, TF *s,TUF *u, TW *buf)
* Packs boundary data for the -0 (backward time) face at t = L0-1 into buf.
* Loads the spinor and temporal link, applies the backward hop with the
* inverse link and gamma structure and writes Weyl components into the send buffer.
*
* ... repeated for the remaining directions
*
*
* template <typename TF, typename TS, typename TW>
* __device__  static void add_bndry1(int ix, TF *s, TW *buf)
* Device boundary add for +0 face (t = 0).
* Reads Weyl data from buf, reconstructs the corresponding contribution
* using the projector structure, and adds/subtracts it to the full
* spinor at the boundary site.
*
* template <typename TF, typename TS, typename TW, typename TUF, typename TU>
* __device__  static void add_bndry0(int ix, TF *s, TUF *ufl, TW *buf)
* Device boundary add for -0 face (t = L0-1).
* Transports Weyl data with the forward 0 link, reconstructs the
* projected contribution and adds it to the boundary spinor components.
*
* ... repeated for the remaining directions
*
*
* template <typename TF, typename TS, typename TW, typename TUF, typename TU, int bsize>
* __global__ static void add_bndry_pm0(TF *s, TUF *ufl, TW *rcv, unsigned bc)
* Adds received Weyl data for the temporal faces (bot +0 and -0) back into s.
* Depending on the bc bit mask, calls add_bndry1 and/or add_bndry0 to
* reconstruct contributions at t=0 and t=L0-1.
*
* ... repeated for the remaining directions
*
*******************************************************************************/

#include <cstddef>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
extern "C" {
#include "utils.h"
#include "flags.h"
}
#include "su3.h"
#include "global.h"
#include "data_gpu.h"
#include "dirac.h"
#include "dirac_gpu.h"
#include "gpu_geometry.cuh"
#include "hopping_site.cuh"

#include "gpu.h"
#include "nthread_gpu.h"

/*
 *    Communication routines for Dw
 */

template <typename TF, typename TS, typename TW> __device__ static void fill_bndry1(int ix, const TF *__restrict__ s, TW *buf) {
    TS r;
    TW chi;
    double r1 = -0.5;
    int x1, x2, x3, iy, ix0 = ix;

    index_lex_to_3d<L2, L3>(ix, x1, x2, x3);
    iy = index_global(0, x1, x2, x3);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);

    _vector_add(chi.c1, r.c1, r.c3);
    _vector_add(chi.c2, r.c2, r.c4);
    _vector_mul(chi.c1, r1, chi.c1);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <typename TF, typename TS, typename TW, typename TUF, typename TU>
__device__ static void fill_bndry0(int ix, TF *s, TUF *u, TW *buf) {
    int iy, ix0 = ix;
    TS r;
    TW chi;
    float r1 = -0.5;
    TU U;
    su3_vector_dble psi;
    int x1, x2, x3;

    index_lex_to_3d<L2, L3>(ix, x1, x2, x3);
    iy = index_global(L0 - 1, x1, x2, x3);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);
    loadSU3T<TUF, TU, VOLUME>(iy, u, &U);

    _vector_sub(psi, r.c1, r.c3);
    _su3_inverse_multiply(chi.c1, U, psi);
    _vector_mul(chi.c1, r1, chi.c1);

    _vector_sub(psi, r.c2, r.c4);
    _su3_inverse_multiply(chi.c2, U, psi);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <typename TF, typename TS, typename TW> __device__ static void fill_bndry3(int ix, TF *s, TW *buf) {
    int iy, ix0 = ix;
    TS r;
    TW chi;
    float r1 = -0.5;
    int x0, x2, x3;

    index_lex_to_3d<L2, L3>(ix, x0, x2, x3);
    iy = index_global(x0, 0, x2, x3);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);

    _vector_i_add(chi.c1, r.c1, r.c4);
    _vector_i_add(chi.c2, r.c2, r.c3);
    _vector_mul(chi.c1, r1, chi.c1);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <typename TF, typename TS, typename TW, typename TUF, typename TU>
__device__ static void fill_bndry2(int ix, TF *s, TUF *u, TW *buf) {
    int iy, ix0 = ix;
    TS r;
    TW chi;
    float r1 = -0.5;
    TU U;
    su3_vector_dble psi;
    int x0, x2, x3;

    index_lex_to_3d<L2, L3>(ix, x0, x2, x3);
    iy = index_global(x0, L1 - 1, x2, x3);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);
    loadSU3T<TUF, TU, VOLUME>(iy, u, &U);

    _vector_i_sub(psi, r.c1, r.c4);
    _su3_inverse_multiply(chi.c1, U, psi);
    _vector_mul(chi.c1, r1, chi.c1);

    _vector_i_sub(psi, r.c2, r.c3);
    _su3_inverse_multiply(chi.c2, U, psi);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <typename TF, typename TS, typename TW> __device__ static void fill_bndry5(int ix, TF *s, TW *buf) {
    int iy, x0, x1, x3, ix0 = ix;
    TS r;
    TW chi;
    float r1 = -0.5;

    index_lex_to_3d<L1, L3>(ix, x0, x1, x3);
    iy = index_global(x0, x1, 0, x3);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);

    _vector_add(chi.c1, r.c1, r.c4);
    _vector_sub(chi.c2, r.c2, r.c3);
    _vector_mul(chi.c1, r1, chi.c1);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <typename TF, typename TS, typename TW, typename TUF, typename TU>
__device__ static void fill_bndry4(int ix, TF *s, TUF *u, TW *buf) {
    int iy, x0, x1, x3, ix0 = ix;
    TS r;
    TW chi;
    float r1 = -0.5;
    TU U;
    su3_vector_dble psi;

    index_lex_to_3d<L1, L3>(ix, x0, x1, x3);
    iy = index_global(x0, x1, L2 - 1, x3);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);
    loadSU3T<TUF, TU, VOLUME>(iy, u, &U);

    _vector_sub(psi, r.c1, r.c4);
    _su3_inverse_multiply(chi.c1, U, psi);
    _vector_mul(chi.c1, r1, chi.c1);

    _vector_add(psi, r.c2, r.c3);
    _su3_inverse_multiply(chi.c2, U, psi);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <typename TF, typename TS, typename TW> __device__ static void fill_bndry7(int ix, TF *s, TW *buf) {
    int iy, x0, x1, x2, ix0 = ix;
    TS r;
    TW chi;
    float r1 = -0.5;

    index_lex_to_3d<L1, L2>(ix, x0, x1, x2);
    iy = index_global(x0, x1, x2, 0);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);

    _vector_i_add(chi.c1, r.c1, r.c3);
    _vector_mul(chi.c1, r1, chi.c1);

    _vector_i_sub(chi.c2, r.c2, r.c4);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <typename TF, typename TS, typename TW, typename TUF, typename TU>
__device__ static void fill_bndry6(int ix, TF *s, TUF *u, TW *buf) {
    int iy, x0, x1, x2, ix0 = ix;
    TS r;
    TW chi;
    float r1 = -0.5;
    TU U;
    su3_vector_dble psi;

    index_lex_to_3d<L1, L2>(ix, x0, x1, x2);
    iy = index_global(x0, x1, x2, L3 - 1);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);
    loadSU3T<TUF, TU, VOLUME>(iy, u, &U);

    _vector_i_sub(psi, r.c1, r.c3);
    _su3_inverse_multiply(chi.c1, U, psi);
    _vector_mul(chi.c1, r1, chi.c1);

    _vector_i_add(psi, r.c2, r.c4);
    _su3_inverse_multiply(chi.c2, U, psi);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <typename TF, typename TS, typename TW> __device__ static void add_bndry1(int ix, TF *s, TW *buf) {
    TS r;
    TW chi;
    int x1, x2, x3, iy;

    chi = buf[(int)ix];

    index_lex_to_3d<L2, L3>(ix, x1, x2, x3);
    iy = index_global(0, x1, x2, x3);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);

    _vector_add(r.c1, r.c1, chi.c1);
    _vector_add(r.c2, r.c2, chi.c2);
    _vector_sub(r.c3, r.c3, chi.c1);
    _vector_sub(r.c4, r.c4, chi.c2);

    setSpinorT<TF, TS, VOLUME>(iy, s, &r);
}

template <typename TF, typename TS, typename TW, typename TUF, typename TU>
__device__ static void add_bndry0(int ix, TF *s, TUF *ufl, TW *buf) {
    TS r;
    TW chi;
    TU U;
    su3_vector_dble psi;
    int x1, x2, x3, iy;

    chi = buf[(int)ix];

    index_lex_to_3d<L2, L3>(ix, x1, x2, x3);
    iy = index_global(L0 - 1, x1, x2, x3);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);
    loadSU3T<TUF, TU, VOLUME>(iy, ufl, &U);

    _su3_multiply(psi, U, chi.c1);
    _vector_add(r.c1, r.c1, psi);
    _vector_add(r.c3, r.c3, psi);

    _su3_multiply(psi, U, chi.c2);
    _vector_add(r.c2, r.c2, psi);
    _vector_add(r.c4, r.c4, psi);

    setSpinorT<TF, TS, VOLUME>(iy, s, &r);
}

template <typename TF, typename TS, typename TW> __device__ static void add_bndry3(int ix, TF *s, TW *buf) {
    int iy, x0, x2, x3;
    TS r;
    TW chi;

    chi = buf[ix];

    index_lex_to_3d<L2, L3>(ix, x0, x2, x3);
    iy = index_global(x0, 0, x2, x3);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);

    _vector_add(r.c1, r.c1, chi.c1);
    _vector_add(r.c2, r.c2, chi.c2);
    _vector_i_add(r.c3, r.c3, chi.c2);
    _vector_i_add(r.c4, r.c4, chi.c1);

    setSpinorT<TF, TS, VOLUME>(iy, s, &r);
}

template <typename TF, typename TS, typename TW, typename TUF, typename TU>
__device__ static void add_bndry2(int ix, TF *s, TUF *u, TW *buf) {
    int iy, x0, x2, x3;
    TS r;
    TW chi;
    TU U;
    su3_vector_dble psi;

    chi = buf[ix];

    index_lex_to_3d<L2, L3>(ix, x0, x2, x3);
    iy = index_global(x0, L1 - 1, x2, x3);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);
    loadSU3T<TUF, TU, VOLUME>(iy, u, &U);

    _su3_multiply(psi, U, chi.c1);
    _vector_add(r.c1, r.c1, psi);
    _vector_i_sub(r.c4, r.c4, psi);

    _su3_multiply(psi, U, chi.c2);
    _vector_add(r.c2, r.c2, psi);
    _vector_i_sub(r.c3, r.c3, psi);

    setSpinorT<TF, TS, VOLUME>(iy, s, &r);
}

template <typename TF, typename TS, typename TW> __device__ static void add_bndry5(int ix, TF *s, TW *buf) {
    int iy, x0, x1, x3;
    TS r;
    TW chi;

    chi = buf[ix];

    index_lex_to_3d<L1, L3>(ix, x0, x1, x3);
    iy = index_global(x0, x1, 0, x3);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);

    _vector_add(r.c1, r.c1, chi.c1);
    _vector_add(r.c2, r.c2, chi.c2);
    _vector_add(r.c3, r.c3, chi.c2);
    _vector_sub(r.c4, r.c4, chi.c1);

    setSpinorT<TF, TS, VOLUME>(iy, s, &r);
}

template <typename TF, typename TS, typename TW, typename TUF, typename TU>
__device__ static void add_bndry4(int ix, TF *s, TUF *u, TW *buf) {
    int iy, x0, x1, x3;
    TS r;
    TW chi;
    TU U;
    su3_vector_dble psi;

    chi = buf[(int)ix];

    index_lex_to_3d<L1, L3>(ix, x0, x1, x3);
    iy = index_global(x0, x1, L2 - 1, x3);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);
    loadSU3T<TUF, TU, VOLUME>(iy, u, &U);

    _su3_multiply(psi, U, chi.c1);
    _vector_add(r.c1, r.c1, psi);
    _vector_add(r.c4, r.c4, psi);

    _su3_multiply(psi, U, chi.c2);
    _vector_add(r.c2, r.c2, psi);
    _vector_sub(r.c3, r.c3, psi);

    setSpinorT<TF, TS, VOLUME>(iy, s, &r);
}

template <typename TF, typename TS, typename TW> __device__ static void add_bndry7(int ix, TF *s, TW *buf) {
    int iy, x0, x1, x2;
    TS r;
    TW chi;

    chi = buf[(int)ix];

    index_lex_to_3d<L1, L2>(ix, x0, x1, x2);
    iy = index_global(x0, x1, x2, 0);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);

    _vector_add(r.c1, r.c1, chi.c1);
    _vector_add(r.c2, r.c2, chi.c2);
    _vector_i_add(r.c3, r.c3, chi.c1);
    _vector_i_sub(r.c4, r.c4, chi.c2);

    setSpinorT<TF, TS, VOLUME>(iy, s, &r);
}

template <typename TF, typename TS, typename TW, typename TUF, typename TU>
__device__ static void add_bndry6(int ix, TF *s, TUF *u, TW *buf) {
    int iy, x0, x1, x2;
    TS r;
    TW chi;
    TU U;
    su3_vector_dble psi;

    chi = buf[(int)ix];

    index_lex_to_3d<L1, L2>(ix, x0, x1, x2);
    iy = index_global(x0, x1, x2, L3 - 1);

    loadSpinorT<TF, TS, VOLUME>(iy, s, &r);
    loadSU3T<TUF, TU, VOLUME>(iy, u, &U);

    _su3_multiply(psi, U, chi.c1);
    _vector_add(r.c1, r.c1, psi);
    _vector_i_sub(r.c3, r.c3, psi);

    _su3_multiply(psi, U, chi.c2);
    _vector_add(r.c2, r.c2, psi);
    _vector_i_add(r.c4, r.c4, psi);

    setSpinorT<TF, TS, VOLUME>(iy, s, &r);
}

template <typename TF, typename TS, typename TW, typename TUF, typename TU, typename TL>
__global__ void fill_bndry(TF *s, TL ufl, TW *snd) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    if (ix < FACE0) {
        fill_bndry0<TF, TS, TW, TUF, TU>(ix, s, ufl.u[0], snd);
    } else if (ix < 2 * FACE0) {
        constexpr int offset = FACE0;
        fill_bndry1<TF, TS, TW>(ix - offset, s, snd + offset);
    } else if (ix < 2 * FACE0 + FACE1) {
        constexpr int offset = 2 * FACE0;
        fill_bndry2<TF, TS, TW, TUF, TU>(ix - offset, s, ufl.u[1], snd + offset);
    } else if (ix < 2 * FACE0 + 2 * FACE1) {
        constexpr int offset = 2 * FACE0 + FACE1;
        fill_bndry3<TF, TS, TW>(ix - offset, s, snd + offset);
    } else if (ix < 2 * FACE0 + 2 * FACE1 + FACE2) {
        constexpr int offset = 2 * FACE0 + 2 * FACE1;
        fill_bndry4<TF, TS, TW, TUF, TU>(ix - offset, s, ufl.u[2], snd + offset);
    } else if (ix < 2 * FACE0 + 2 * FACE1 + 2 * FACE2) {
        constexpr int offset = 2 * FACE0 + 2 * FACE1 + FACE2;
        fill_bndry5<TF, TS, TW>(ix - offset, s, snd + offset);
    } else if (ix < 2 * FACE0 + 2 * FACE1 + 2 * FACE2 + FACE3) {
        constexpr int offset = 2 * FACE0 + 2 * FACE1 + 2 * FACE2;
        fill_bndry6<TF, TS, TW, TUF, TU>(ix - offset, s, ufl.u[3], snd + offset);
    } else if (ix < 2 * FACE0 + 2 * FACE1 + 2 * FACE2 + 2 * FACE3) {
        constexpr int offset = 2 * FACE0 + 2 * FACE1 + 2 * FACE2 + FACE3;
        fill_bndry7<TF, TS, TW>(ix - offset, s, snd + offset);
    }
}

template <typename TF, typename TS, typename TW, typename TUF, typename TU, int bsize>
__global__ static void add_bndry_pm0(TF *s, TUF *ufl, TW *rcv, unsigned bc) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    if (ix < bsize) {
        if (bc & 0x1) { add_bndry1<TF, TS, TW>(ix, s, rcv); }
    } else if (ix < 2 * bsize) {
        if (bc & 0x2) { add_bndry0<TF, TS, TW, TUF, TU>(ix - bsize, s, ufl, rcv + bsize); }
    }
}

template <typename TF, typename TS, typename TW, typename TUF, typename TU, int bsize>
__global__ static void add_bndry_pm1(TF *s, TUF *ufl, TW *rcv) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    if (ix < bsize) {
        add_bndry3<TF, TS, TW>(ix, s, rcv);
    } else if (ix < 2 * bsize) {
        add_bndry2<TF, TS, TW, TUF, TU>(ix - bsize, s, ufl, rcv + bsize);
    }
}

template <typename TF, typename TS, typename TW, typename TUF, typename TU, int bsize>
__global__ static void add_bndry_pm2(TF *s, TUF *ufl, TW *rcv) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    if (ix < bsize) {
        add_bndry5<TF, TS, TW>(ix, s, rcv);
    } else if (ix < 2 * bsize) {
        add_bndry4<TF, TS, TW, TUF, TU>(ix - bsize, s, ufl, rcv + bsize);
    }
}

template <typename TF, typename TS, typename TW, typename TUF, typename TU, int bsize>
__global__ static void add_bndry_pm3(TF *s, TUF *ufl, TW *rcv) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    if (ix < bsize) {
        add_bndry7<TF, TS, TW>(ix, s, rcv);
    } else if (ix < 2 * bsize) {
        add_bndry6<TF, TS, TW, TUF, TU>(ix - bsize, s, ufl, rcv + bsize);
    }
}

__host__ void Dw_send(spinor_field *s, links_t lks) {
    weyl *snd_buf = (weyl *)(mpi_HaloExc_sndbuffer(EXCH_WEYL_FLT));

    fill_bndry<spinor_field, spinor, weyl, su3_field, su3, links_t>
        <<<(BNDRY + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(s, lks, snd_buf);

    cudaDeviceSynchronize();
    mpi_HaloExc_start(EXCH_WEYL_FLT);
}

__host__ void Dw_rcv(spinor_field *r, links_t lks) {
    bc_parms_t bcp = bc_parms();
    unsigned bc = 0x3;
    weyl *rcv_buf;
    if (cpr[0] == 0 && bcp.type != 3) { bc ^= 0x1; }
    if (cpr[0] == NPROC0 - 1 && bcp.type != 3) { bc ^= 0x2; }

    if (NPROC0 > 1) {
        mpi_HaloExc_wait_dir(EXCH_WEYL_FLT, 0);
        mpi_HaloExc_wait_dir(EXCH_WEYL_FLT, 1);
        rcv_buf = (weyl *)(mpi_HaloExc_rcvbuffer_dir(EXCH_WEYL_FLT, 0));
        add_bndry_pm0<spinor_field, spinor, weyl, su3_field, su3, FACE0>
            <<<(2 * FACE0 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(r, lks.u[0], rcv_buf, bc);
    }
    if (NPROC1 > 1) {
        mpi_HaloExc_wait_dir(EXCH_WEYL_FLT, 2);
        mpi_HaloExc_wait_dir(EXCH_WEYL_FLT, 3);
        rcv_buf = (weyl *)(mpi_HaloExc_rcvbuffer_dir(EXCH_WEYL_FLT, 2));
        add_bndry_pm1<spinor_field, spinor, weyl, su3_field, su3, FACE1>
            <<<(2 * FACE1 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(r, lks.u[1], rcv_buf);
    }
    if (NPROC2 > 1) {
        mpi_HaloExc_wait_dir(EXCH_WEYL_FLT, 4);
        mpi_HaloExc_wait_dir(EXCH_WEYL_FLT, 5);
        rcv_buf = (weyl *)(mpi_HaloExc_rcvbuffer_dir(EXCH_WEYL_FLT, 4));
        add_bndry_pm2<spinor_field, spinor, weyl, su3_field, su3, FACE2>
            <<<(2 * FACE2 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(r, lks.u[2], rcv_buf);
    }

    if (NPROC3 > 1) {
        mpi_HaloExc_wait_dir(EXCH_WEYL_FLT, 6);
        mpi_HaloExc_wait_dir(EXCH_WEYL_FLT, 7);
        rcv_buf = (weyl *)(mpi_HaloExc_rcvbuffer_dir(EXCH_WEYL_FLT, 6));
        add_bndry_pm3<spinor_field, spinor, weyl, su3_field, su3, FACE3>
            <<<(2 * FACE3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(r, lks.u[3], rcv_buf);
    }
}

__host__ void Dw_send_dble(spinor_field_dble *s, links_dble_t u) {
    weyl_dble *snd_buf_dble = (weyl_dble *)(mpi_HaloExc_sndbuffer(EXCH_WEYL_DBLE));

    fill_bndry<spinor_field_dble, spinor_dble, weyl_dble, su3_field_dble, su3_dble, links_dble_t>
        <<<(BNDRY + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(s, u, snd_buf_dble);

    cudaDeviceSynchronize();
    mpi_HaloExc_start(EXCH_WEYL_DBLE);
}

__host__ void Dw_rcv_dble(spinor_field_dble *r, links_dble_t u) {
    bc_parms_t bcp = bc_parms();
    unsigned bc = 0x3;
    weyl_dble *rcv_buf_dble;

    if (cpr[0] == 0 && bcp.type != 3) { bc ^= 0x1; }
    if (cpr[0] == NPROC0 - 1 && bcp.type != 3) { bc ^= 0x2; }

    if (NPROC0 > 1) {
        mpi_HaloExc_wait_dir(EXCH_WEYL_DBLE, 0);
        mpi_HaloExc_wait_dir(EXCH_WEYL_DBLE, 1);
        rcv_buf_dble = (weyl_dble *)(mpi_HaloExc_rcvbuffer_dir(EXCH_WEYL_DBLE, 0));
        add_bndry_pm0<spinor_field_dble, spinor_dble, weyl_dble, su3_field_dble, su3_dble, FACE0>
            <<<(2 * FACE0 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(r, u.u[0], rcv_buf_dble, bc);
    }
    if (NPROC1 > 1) {
        mpi_HaloExc_wait_dir(EXCH_WEYL_DBLE, 2);
        mpi_HaloExc_wait_dir(EXCH_WEYL_DBLE, 3);
        rcv_buf_dble = (weyl_dble *)(mpi_HaloExc_rcvbuffer_dir(EXCH_WEYL_DBLE, 2));
        add_bndry_pm1<spinor_field_dble, spinor_dble, weyl_dble, su3_field_dble, su3_dble, FACE1>
            <<<(2 * FACE1 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(r, u.u[1], rcv_buf_dble);
    }
    if (NPROC2 > 1) {
        mpi_HaloExc_wait_dir(EXCH_WEYL_DBLE, 4);
        mpi_HaloExc_wait_dir(EXCH_WEYL_DBLE, 5);
        rcv_buf_dble = (weyl_dble *)(mpi_HaloExc_rcvbuffer_dir(EXCH_WEYL_DBLE, 4));
        add_bndry_pm2<spinor_field_dble, spinor_dble, weyl_dble, su3_field_dble, su3_dble, FACE2>
            <<<(2 * FACE2 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(r, u.u[2], rcv_buf_dble);
    }
    if (NPROC3 > 1) {
        mpi_HaloExc_wait_dir(EXCH_WEYL_DBLE, 6);
        mpi_HaloExc_wait_dir(EXCH_WEYL_DBLE, 7);
        rcv_buf_dble = (weyl_dble *)(mpi_HaloExc_rcvbuffer_dir(EXCH_WEYL_DBLE, 6));
        add_bndry_pm3<spinor_field_dble, spinor_dble, weyl_dble, su3_field_dble, su3_dble, FACE3>
            <<<(2 * FACE3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(r, u.u[3], rcv_buf_dble);
    }
}
