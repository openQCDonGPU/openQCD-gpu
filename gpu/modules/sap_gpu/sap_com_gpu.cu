/*******************************************************************************
*
* File sap_com_gpu.cu
*
* Copyright (C)   2020-2023 Antonio Rago, Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Inter-block Dirac operator in the SAP.
*   void sap_com_gpu(int ic, spinor_field *psi, spinor_field *rho, links_t lks)
*   Applies the inter-block part of the Dirac operator after one SAP-block
*   colour has been updated.
*     ic: color of the blocks (for even numbers in each direction, psi in ic,rho in !ic)
*     psi: source fields
*     rho: result field
*     lks: single precision gauge links
*
*   idx2co3m() and idx3toidx4()
*     Convert SAP block-local indices to four-dimensional local coordinates.
*
*   fill_bndry_blk0() through fill_bndry_blk7() and fill_bndry_blk_pm0()
*   through fill_bndry_blk_pm3()
*     Are device helper families that project and pack the appropriate SAP
*     block faces into directional boundary buffers.
*
*   sub_bndry_blk0() through sub_bndry_blk7() and sub_bndry_blk_pm0()
*   through sub_bndry_blk_pm3()
*     Are device helper families that reconstruct received face terms and
*     subtract them from the neighbouring-block residual field.
*
*   Dw_send_blk() and Dw_rcv_blk()
*     Launch the directional send-buffer and receive-buffer kernels for the
*     block-grid boundary terms. sap_com_gpu() orders those kernels for the
*     two block colours on the local GPU; no MPI collective is issued here.
*
*
*
*******************************************************************************/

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
#include "gpu_geometry.cuh"
#include "hopping_site.cuh"
#include "gpu.h"
#include <nvtx3/nvToolsExt.h>

#if NPROC > 1
static weyl *rcv_buf;
static weyl *snd_buf;
#endif

/*
 *  Communication routines for SAP
 */

template <int B0, int B1, int B2, int C0, int C1, int C2>
__device__ static void idx2co3m(int ic, int ib, int ix, int &x0, int &x1, int &x2, int &ix0) {
    int ib0, ib1, ib2;
    index_lex_to_3d<B1, B2>(ix, x0, x1, x2);

    if (B0 != C0) {
        index_lex_to_3d<C1 / B1, C2 / B2>(ib, ib0, ib1, ib2);
        ib0 += ib0;
        if (((ib1 + ib2) & 1) ^ ic) { ib0++; }
    } else if (B1 != C1) {
        index_lex_to_3d<C0 / B0, C2 / C2>(ib, ib1, ib0, ib2);
        ib1 += ib1;
        if (((ib0 + ib2) & 1) ^ ic) { ib1++; }
    } else {
        ib0 = 0;
        ib1 = 0;
        ib2 = ib / B2;
        ib2 += ib2;
        if (ic) { ib2++; }
    }
    x0 += ib0 * B0;
    x1 += ib1 * B1;
    x2 += ib2 * B2;
    ix0 = ix + ib * B0 * B1 * B2;
}

template <int B0, int B1, int B2, int B3, int mu>
__device__ static void idx3toidx4(int ic, int ib, int ix0, int &iy, int &iy2, int &ix) {
    int x0, x1, x2;

    if (mu == 0) {
        idx2co3m<B1, B2, B3, L1, L2, L3>(ic, ib, ix0, x0, x1, x2, ix);
        iy = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(0, x0, x1, x2);
        iy2 = index_global(0, x0, x1, x2);
    } else if (mu == 1) {
        if (L0 == B0) {
            idx2co3m<B1, B2, B3, L1, L2, L3>(ic, ib, ix0, x0, x1, x2, ix);
        } else {
            idx2co3m<B1, B2, B3, L1, L2, L3>(ic ^ 0x1, ib, ix0, x0, x1, x2, ix);
        }
        iy = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(L0 - 1, x0, x1, x2);
        iy2 = index_global(L0 - 1, x0, x1, x2);
    } else if (mu == 2) {
        idx2co3m<B0, B2, B3, L0, L2, L3>(ic, ib, ix0, x0, x1, x2, ix);
        iy = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0, 0, x1, x2);
        iy2 = index_global(x0, 0, x1, x2);
    } else if (mu == 3) {
        if (L1 == B1) {
            idx2co3m<B0, B2, B3, L0, L2, L3>(ic, ib, ix0, x0, x1, x2, ix);
        } else {
            idx2co3m<B0, B2, B3, L0, L2, L3>(ic ^ 0x1, ib, ix0, x0, x1, x2, ix);
        }
        iy = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0, L1 - 1, x1, x2);
        iy2 = index_global(x0, L1 - 1, x1, x2);
    } else if (mu == 4) {
        idx2co3m<B0, B1, B3, L0, L1, L3>(ic, ib, ix0, x0, x1, x2, ix);
        iy = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0, x1, 0, x2);
        iy2 = index_global(x0, x1, 0, x2);
    } else if (mu == 5) {
        if (L2 == B2) {
            idx2co3m<B0, B1, B3, L0, L1, L3>(ic, ib, ix0, x0, x1, x2, ix);
        } else {
            idx2co3m<B0, B1, B3, L0, L1, L3>(ic ^ 0x1, ib, ix0, x0, x1, x2, ix);
        }
        iy = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0, x1, L2 - 1, x2);
        iy2 = index_global(x0, x1, L2 - 1, x2);
    } else if (mu == 6) {
        idx2co3m<B0, B1, B2, L0, L1, L2>(ic, ib, ix0, x0, x1, x2, ix);
        iy = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0, x1, x2, 0);
        iy2 = index_global(x0, x1, x2, 0);
    } else if (mu == 7) {
        if (L3 == B3) {
            idx2co3m<B0, B1, B2, L0, L1, L2>(ic, ib, ix0, x0, x1, x2, ix);
        } else {
            idx2co3m<B0, B1, B2, L0, L1, L2>(ic ^ 0x1, ib, ix0, x0, x1, x2, ix);
        }
        iy = index_4d_to_blk_lex_eo<B0, B1, B2, B3>(x0, x1, x2, L3 - 1);
        iy2 = index_global(x0, x1, x2, L3 - 1);
    }
}

template <int B0, int B1, int B2, int B3>
__device__ static void fill_bndry_blk1(int ic, int b, int ix, spinor_field *s, weyl *buf) {
    spinor r;
    weyl chi;
    float r1 = -0.5;
    int iy, ix0, iy2;

    idx3toidx4<B0, B1, B2, B3, 0>(ic, b, ix, iy, iy2, ix0);

    loadSpinor(iy, s, &r);

    _vector_add(chi.c1, r.c1, r.c3);
    _vector_add(chi.c2, r.c2, r.c4);
    _vector_mul(chi.c1, r1, chi.c1);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <int B0, int B1, int B2, int B3>
__device__ static void fill_bndry_blk0(int ic, int b, int ix, spinor_field *s, su3_field *u, weyl *buf) {
    spinor r;
    weyl chi;
    float r1 = -0.5;
    su3 U;
    su3_vector psi;
    int iy, iy2;
    int ix0;

    idx3toidx4<B0, B1, B2, B3, 1>(ic, b, ix, iy, iy2, ix0);

    loadSpinor(iy, s, &r);
    loadSU3(iy2, u, &U);

    _vector_sub(psi, r.c1, r.c3);
    _su3_inverse_multiply(chi.c1, U, psi);
    _vector_mul(chi.c1, r1, chi.c1);

    _vector_sub(psi, r.c2, r.c4);
    _su3_inverse_multiply(chi.c2, U, psi);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <int B0, int B1, int B2, int B3>
__device__ static void fill_bndry_blk3(int ic, int b, int ix, spinor_field *s, weyl *buf) {
    int ix0, iy, iy2;
    spinor r;
    weyl chi;
    float r1 = -0.5;

    idx3toidx4<B0, B1, B2, B3, 2>(ic, b, ix, iy, iy2, ix0);

    loadSpinor(iy, s, &r);

    _vector_i_add(chi.c1, r.c1, r.c4);
    _vector_i_add(chi.c2, r.c2, r.c3);
    _vector_mul(chi.c1, r1, chi.c1);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <int B0, int B1, int B2, int B3>
__device__ static void fill_bndry_blk2(int ic, int b, int ix, spinor_field *s, su3_field *u, weyl *buf) {
    int iy, iy2, ix0;
    spinor r;
    weyl chi;
    float r1 = -0.5;
    su3 U;
    su3_vector psi;

    idx3toidx4<B0, B1, B2, B3, 3>(ic, b, ix, iy, iy2, ix0);

    loadSpinor(iy, s, &r);
    loadSU3(iy2, u, &U);

    _vector_i_sub(psi, r.c1, r.c4);
    _su3_inverse_multiply(chi.c1, U, psi);
    _vector_mul(chi.c1, r1, chi.c1);

    _vector_i_sub(psi, r.c2, r.c3);
    _su3_inverse_multiply(chi.c2, U, psi);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <int B0, int B1, int B2, int B3>
__device__ static void fill_bndry_blk5(int ic, int b, int ix, spinor_field *s, weyl *buf) {
    spinor r;
    weyl chi;
    constexpr float r1 = -0.5;
    int iy, iy2, ix0;

    idx3toidx4<B0, B1, B2, B3, 4>(ic, b, ix, iy, iy2, ix0);

    loadSpinor(iy, s, &r);

    _vector_add(chi.c1, r.c1, r.c4);
    _vector_sub(chi.c2, r.c2, r.c3);
    _vector_mul(chi.c1, r1, chi.c1);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <int B0, int B1, int B2, int B3>
__device__ static void fill_bndry_blk4(int ic, int b, int ix, spinor_field *s, su3_field *u, weyl *buf) {
    int ix0, iy, iy2;
    spinor r;
    weyl chi;
    constexpr float r1 = -0.5;
    su3 U;
    su3_vector psi;

    idx3toidx4<B0, B1, B2, B3, 5>(ic, b, ix, iy, iy2, ix0);

    loadSpinor(iy, s, &r);
    loadSU3(iy2, u, &U);

    _vector_sub(psi, r.c1, r.c4);
    _su3_inverse_multiply(chi.c1, U, psi);
    _vector_mul(chi.c1, r1, chi.c1);

    _vector_add(psi, r.c2, r.c3);
    _su3_inverse_multiply(chi.c2, U, psi);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <int B0, int B1, int B2, int B3>
__device__ static void fill_bndry_blk7(int ic, int b, int ix, spinor_field *s, weyl *buf) {
    spinor r;
    weyl chi;
    constexpr float r1 = -0.5;
    int iy, iy2, ix0;

    idx3toidx4<B0, B1, B2, B3, 6>(ic, b, ix, iy, iy2, ix0);

    loadSpinor(iy, s, &r);

    _vector_i_add(chi.c1, r.c1, r.c3);
    _vector_mul(chi.c1, r1, chi.c1);

    _vector_i_sub(chi.c2, r.c2, r.c4);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <int B0, int B1, int B2, int B3>
__device__ static void fill_bndry_blk6(int ic, int b, int ix, spinor_field *s, su3_field *u, weyl *buf) {
    spinor r;
    weyl chi;
    float r1 = -0.5;
    su3 U;
    su3_vector psi;
    int ix0, iy, iy2;

    idx3toidx4<B0, B1, B2, B3, 7>(ic, b, ix, iy, iy2, ix0);

    loadSpinor(iy, s, &r);
    loadSU3(iy2, u, &U);

    _vector_i_sub(psi, r.c1, r.c3);
    _su3_inverse_multiply(chi.c1, U, psi);
    _vector_mul(chi.c1, r1, chi.c1);

    _vector_i_add(psi, r.c2, r.c4);
    _su3_inverse_multiply(chi.c2, U, psi);
    _vector_mul(chi.c2, r1, chi.c2);

    buf[ix0] = chi;
}

template <int B0, int B1, int B2, int B3>
__device__ static void sub_bndry_blk1(int ic, int b, int ix, spinor_field *s, weyl *buf) {
    spinor r;
    weyl chi;
    int ix0, iy, iy2;

    if (B0 == L0) {
        idx3toidx4<B0, B1, B2, B3, 0>(ic, b, ix, iy, iy2, ix0);
    } else {
        idx3toidx4<B0, B1, B2, B3, 0>(!ic, b, ix, iy, iy2, ix0);
    }

    chi = buf[ix0];

    loadSpinor(iy, s, &r);

    _vector_sub(r.c1, r.c1, chi.c1);
    _vector_sub(r.c2, r.c2, chi.c2);
    _vector_add(r.c3, r.c3, chi.c1);
    _vector_add(r.c4, r.c4, chi.c2);

    setSpinor(iy, s, &r);
}

template <int B0, int B1, int B2, int B3>
__device__ __forceinline__ void sub_bndry_blk0(int ic, int b, int ix, spinor_field *s, weyl *buf, su3_field *u) {
    spinor r;
    weyl chi;
    su3 U;
    su3_vector psi;
    int ix0, iy, iy2;

    if (B0 == L0) {
        idx3toidx4<B0, B1, B2, B3, 1>(ic, b, ix, iy, iy2, ix0);
    } else {
        idx3toidx4<B0, B1, B2, B3, 1>(!ic, b, ix, iy, iy2, ix0);
    }
    chi = buf[ix0];

    loadSpinor(iy, s, &r);
    loadSU3(iy2, u, &U);

    _su3_multiply(psi, U, chi.c1);
    _vector_sub(r.c1, r.c1, psi);
    _vector_sub(r.c3, r.c3, psi);

    _su3_multiply(psi, U, chi.c2);
    _vector_sub(r.c2, r.c2, psi);
    _vector_sub(r.c4, r.c4, psi);

    setSpinor(iy, s, &r);
}

template <int B0, int B1, int B2, int B3>
__device__ __forceinline__ void sub_bndry_blk3(int ic, int b, int ix, spinor_field *s, weyl *buf) {
    spinor r;
    weyl chi;
    int ix0, iy, iy2;

    if (B1 == L1) {
        idx3toidx4<B0, B1, B2, B3, 2>(ic, b, ix, iy, iy2, ix0);
    } else {
        idx3toidx4<B0, B1, B2, B3, 2>(!ic, b, ix, iy, iy2, ix0);
    }

    chi = buf[ix0];
    loadSpinor(iy, s, &r);

    _vector_sub(r.c1, r.c1, chi.c1);
    _vector_sub(r.c2, r.c2, chi.c2);
    _vector_i_sub(r.c3, r.c3, chi.c2);
    _vector_i_sub(r.c4, r.c4, chi.c1);

    setSpinor(iy, s, &r);
}

template <int B0, int B1, int B2, int B3>
__device__ void sub_bndry_blk2(int ic, int b, int ix, spinor_field *s, weyl *buf, su3_field *u) {
    spinor r;
    weyl chi;
    su3 U;
    su3_vector psi;
    int iy, iy2, ix0;

    if (B1 == L1) {
        idx3toidx4<B0, B1, B2, B3, 3>(ic, b, ix, iy, iy2, ix0);
    } else {
        idx3toidx4<B0, B1, B2, B3, 3>(!ic, b, ix, iy, iy2, ix0);
    }

    chi = buf[ix0];

    loadSpinor(iy, s, &r);
    loadSU3(iy2, u, &U);

    _su3_multiply(psi, U, chi.c1);
    _vector_sub(r.c1, r.c1, psi);
    _vector_i_add(r.c4, r.c4, psi);

    _su3_multiply(psi, U, chi.c2);
    _vector_sub(r.c2, r.c2, psi);
    _vector_i_add(r.c3, r.c3, psi);

    setSpinor(iy, s, &r);
}

template <int B0, int B1, int B2, int B3> __device__ void sub_bndry_blk5(int ic, int b, int ix, spinor_field *s, weyl *buf) {
    spinor r;
    weyl chi;
    int ix0, iy, iy2;

    if (B2 == L2) {
        idx3toidx4<B0, B1, B2, B3, 4>(ic, b, ix, iy, iy2, ix0);
    } else {
        idx3toidx4<B0, B1, B2, B3, 4>(!ic, b, ix, iy, iy2, ix0);
    }

    chi = buf[ix0];

    loadSpinor(iy, s, &r);

    _vector_sub(r.c1, r.c1, chi.c1);
    _vector_sub(r.c2, r.c2, chi.c2);
    _vector_sub(r.c3, r.c3, chi.c2);
    _vector_add(r.c4, r.c4, chi.c1);

    setSpinor(iy, s, &r);
}

template <int B0, int B1, int B2, int B3>
__device__ void sub_bndry_blk4(int ic, int b, int ix, spinor_field *s, weyl *buf, su3_field *u) {
    spinor r;
    weyl chi;
    su3 U;
    su3_vector psi;
    int ix0, iy, iy2;

    if (B2 == L2) {
        idx3toidx4<B0, B1, B2, B3, 5>(ic, b, ix, iy, iy2, ix0);
    } else {
        idx3toidx4<B0, B1, B2, B3, 5>(!ic, b, ix, iy, iy2, ix0);
    }

    chi = buf[ix0];

    loadSpinor(iy, s, &r);
    loadSU3(iy2, u, &U);

    _su3_multiply(psi, U, chi.c1);
    _vector_sub(r.c1, r.c1, psi);
    _vector_sub(r.c4, r.c4, psi);

    _su3_multiply(psi, U, chi.c2);
    _vector_sub(r.c2, r.c2, psi);
    _vector_add(r.c3, r.c3, psi);

    setSpinor(iy, s, &r);
}

template <int B0, int B1, int B2, int B3> __device__ void sub_bndry_blk7(int ic, int b, int ix, spinor_field *s, weyl *buf) {
    spinor r;
    weyl chi;
    int ix0, iy, iy2;

    if (B2 == L2) {
        idx3toidx4<B0, B1, B2, B3, 6>(ic, b, ix, iy, iy2, ix0);
    } else {
        idx3toidx4<B0, B1, B2, B3, 6>(!ic, b, ix, iy, iy2, ix0);
    }

    chi = buf[ix0];

    loadSpinor(iy, s, &r);

    _vector_sub(r.c1, r.c1, chi.c1);
    _vector_sub(r.c2, r.c2, chi.c2);
    _vector_i_sub(r.c3, r.c3, chi.c1);
    _vector_i_add(r.c4, r.c4, chi.c2);

    setSpinor(iy, s, &r);
}

template <int B0, int B1, int B2, int B3>
__device__ void sub_bndry_blk6(int ic, int b, int ix, spinor_field *s, weyl *buf, su3_field *u) {
    spinor r;
    weyl chi;
    su3 U;
    su3_vector psi;
    int ix0, iy, iy2;

    if (B2 == L2) {
        idx3toidx4<B0, B1, B2, B3, 7>(ic, b, ix, iy, iy2, ix0);
    } else {
        idx3toidx4<B0, B1, B2, B3, 7>(!ic, b, ix, iy, iy2, ix0);
    }

    chi = buf[ix0];

    loadSpinor(iy, s, &r);
    loadSU3(iy2, u, &U);

    _su3_multiply(psi, U, chi.c1);
    _vector_sub(r.c1, r.c1, psi);
    _vector_i_add(r.c3, r.c3, psi);

    _su3_multiply(psi, U, chi.c2);
    _vector_sub(r.c2, r.c2, psi);
    _vector_i_sub(r.c4, r.c4, psi);

    setSpinor(iy, s, &r);
}

template <int B0, int B1, int B2, int B3>
__global__ void fill_bndry_blk_pm0(spinor_field *s, su3_field *ufl, weyl *snd, const int ic) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int iy = blockIdx.y;
    constexpr int nb = FACE0 / B1 / B2 / B3 / 2;

    if (iy < nb) {
        fill_bndry_blk1<B0, B1, B2, B3>(ic, iy, ix, s, snd + FACE0 / 2);
    } else if (iy < 2 * nb) {
        fill_bndry_blk0<B0, B1, B2, B3>(ic, iy - nb, ix, s, ufl, snd);
    }
}

template <int B0, int B1, int B2, int B3>
__global__ void fill_bndry_blk_pm1(spinor_field *s, su3_field *ufl, weyl *snd, const int ic) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int iy = blockIdx.y;
    constexpr int nb = FACE1 / B0 / B2 / B3 / 2;

    if (iy < nb) {
        fill_bndry_blk3<B0, B1, B2, B3>(ic, iy, ix, s, snd + FACE1 / 2);
    } else if (iy < 2 * nb) {
        fill_bndry_blk2<B0, B1, B2, B3>(ic, iy - nb, ix, s, ufl, snd);
    }
}

template <int B0, int B1, int B2, int B3>
__global__ void fill_bndry_blk_pm2(spinor_field *s, su3_field *ufl, weyl *snd, const int ic) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int iy = blockIdx.y;
    constexpr int nb = FACE2 / B0 / B1 / B3 / 2;

    if (iy < nb) {
        fill_bndry_blk5<B0, B1, B2, B3>(ic, iy, ix, s, snd + FACE2 / 2);
    } else if (iy < 2 * nb) {
        fill_bndry_blk4<B0, B1, B2, B3>(ic, iy - nb, ix, s, ufl, snd);
    }
}

template <int B0, int B1, int B2, int B3>
__global__ void fill_bndry_blk_pm3(spinor_field *s, su3_field *ufl, weyl *snd, const int ic) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int iy = blockIdx.y;
    constexpr int nb = FACE3 / B0 / B1 / B2 / 2;

    if (iy < nb) {
        fill_bndry_blk7<B0, B1, B2, B3>(ic, iy, ix, s, snd + FACE3 / 2);
    } else if (iy < 2 * nb) {
        fill_bndry_blk6<B0, B1, B2, B3>(ic, iy - nb, ix, s, ufl, snd);
    }
}

template <int B0, int B1, int B2, int B3>
__global__ void sub_bndry_blk_pm0(spinor_field *s, su3_field *ufl, weyl *rcv, const int ic) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int iy = blockIdx.y;
    constexpr int nb = FACE0 / B1 / B2 / B3 / 2;

    if (iy < nb) {
        sub_bndry_blk1<B0, B1, B2, B3>(ic, iy, ix, s, rcv);
    } else if (iy < 2 * nb) {
        sub_bndry_blk0<B0, B1, B2, B3>(ic, iy - nb, ix, s, rcv + FACE0 / 2, ufl);
    }
}

template <int B0, int B1, int B2, int B3>
__global__ void sub_bndry_blk_pm1(spinor_field *s, su3_field *ufl, weyl *rcv, const int ic) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int iy = blockIdx.y;
    constexpr int nb = FACE1 / B0 / B2 / B3 / 2;

    if (iy < nb) {
        sub_bndry_blk3<B0, B1, B2, B3>(ic, iy, ix, s, rcv);
    } else if (iy < 2 * nb) {
        sub_bndry_blk2<B0, B1, B2, B3>(ic, iy - nb, ix, s, rcv + FACE1 / 2, ufl);
    }
}

template <int B0, int B1, int B2, int B3>
__global__ void sub_bndry_blk_pm2(spinor_field *s, su3_field *ufl, weyl *rcv, const int ic) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int iy = blockIdx.y;
    constexpr int nb = FACE2 / B0 / B1 / B3 / 2;

    if (iy < nb) {
        sub_bndry_blk5<B0, B1, B2, B3>(ic, iy, ix, s, rcv);
    } else if (iy < 2 * nb) {
        sub_bndry_blk4<B0, B1, B2, B3>(ic, iy - nb, ix, s, rcv + FACE2 / 2, ufl);
    }
}

template <int B0, int B1, int B2, int B3>
__global__ void sub_bndry_blk_pm3(spinor_field *s, su3_field *ufl, weyl *rcv, const int ic) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int iy = blockIdx.y;
    constexpr int nb = FACE3 / B0 / B1 / B2 / 2;

    if (iy < nb) {
        sub_bndry_blk7<B0, B1, B2, B3>(ic, iy, ix, s, rcv);
    } else if (iy < 2 * nb) {
        sub_bndry_blk6<B0, B1, B2, B3>(ic, iy - nb, ix, s, rcv + FACE3 / 2, ufl);
    }
}

#if NPROC > 1

template <int B0, int B1, int B2, int B3> __host__ void Dw_send_blk(spinor_field *s, su3_field **u, const int ic) {
    if (NPROC0 > 1) {
        snd_buf = (weyl *)(mpi_HaloExc_sndbuffer_dir(EXCH_WEYL_HALF_FLT, 0));
        fill_bndry_blk_pm0<B0, B1, B2, B3><<<dim3(1, FACE0 / B1 / B2 / B3, 1), B1 * B2 * B3>>>(s, u[0], snd_buf, ic);
        cudaDeviceSynchronize();
        mpi_HaloExc_start_dir(EXCH_WEYL_HALF_FLT, 0);
        mpi_HaloExc_start_dir(EXCH_WEYL_HALF_FLT, 1);
    }

    if (NPROC1 > 1) {
        snd_buf = (weyl *)(mpi_HaloExc_sndbuffer_dir(EXCH_WEYL_HALF_FLT, 2 * 1));
        fill_bndry_blk_pm1<B0, B1, B2, B3><<<dim3(1, FACE1 / B0 / B2 / B3, 1), B0 * B2 * B3>>>(s, u[1], snd_buf, ic);
        cudaDeviceSynchronize();
        mpi_HaloExc_start_dir(EXCH_WEYL_HALF_FLT, 2);
        mpi_HaloExc_start_dir(EXCH_WEYL_HALF_FLT, 3);
    }

    if (NPROC2 > 1) {
        snd_buf = (weyl *)(mpi_HaloExc_sndbuffer_dir(EXCH_WEYL_HALF_FLT, 2 * 2));
        fill_bndry_blk_pm2<B0, B1, B2, B3><<<dim3(1, FACE2 / B0 / B1 / B3, 1), B0 * B1 * B3>>>(s, u[2], snd_buf, ic);
        cudaDeviceSynchronize();
        mpi_HaloExc_start_dir(EXCH_WEYL_HALF_FLT, 4);
        mpi_HaloExc_start_dir(EXCH_WEYL_HALF_FLT, 5);
    }

    if (NPROC3 > 1) {
        snd_buf = (weyl *)(mpi_HaloExc_sndbuffer_dir(EXCH_WEYL_HALF_FLT, 2 * 3));
        fill_bndry_blk_pm3<B0, B1, B2, B3><<<dim3(1, FACE3 / B0 / B1 / B2, 1), B0 * B1 * B2>>>(s, u[3], snd_buf, ic);
        cudaDeviceSynchronize();
        mpi_HaloExc_start_dir(EXCH_WEYL_HALF_FLT, 6);
        mpi_HaloExc_start_dir(EXCH_WEYL_HALF_FLT, 7);
    }
}

template <int B0, int B1, int B2, int B3> __host__ void Dw_rcv_blk(spinor_field *r, links_t lks, const int ic) {
    if (NPROC3 > 1) {
        rcv_buf = (weyl *)(mpi_HaloExc_rcvbuffer_dir(EXCH_WEYL_HALF_FLT, 2 * 3));
        mpi_HaloExc_wait_dir(EXCH_WEYL_HALF_FLT, 6);
        mpi_HaloExc_wait_dir(EXCH_WEYL_HALF_FLT, 7);
        cudaDeviceSynchronize();

        sub_bndry_blk_pm3<B0, B1, B2, B3><<<dim3(1, FACE3 / B0 / B1 / B2, 1), B0 * B1 * B2>>>(r, lks.u[3], rcv_buf, ic);
    }

    if (NPROC2 > 1) {
        rcv_buf = (weyl *)(mpi_HaloExc_rcvbuffer_dir(EXCH_WEYL_HALF_FLT, 2 * 2));
        mpi_HaloExc_wait_dir(EXCH_WEYL_HALF_FLT, 4);
        mpi_HaloExc_wait_dir(EXCH_WEYL_HALF_FLT, 5);
        cudaDeviceSynchronize();

        sub_bndry_blk_pm2<B0, B1, B2, B3><<<dim3(1, FACE2 / B0 / B1 / B3, 1), B0 * B1 * B3>>>(r, lks.u[2], rcv_buf, ic);
    }

    if (NPROC1 > 1) {
        rcv_buf = (weyl *)(mpi_HaloExc_rcvbuffer_dir(EXCH_WEYL_HALF_FLT, 2 * 1));
        mpi_HaloExc_wait_dir(EXCH_WEYL_HALF_FLT, 2);
        mpi_HaloExc_wait_dir(EXCH_WEYL_HALF_FLT, 3);
        cudaDeviceSynchronize();

        sub_bndry_blk_pm1<B0, B1, B2, B3><<<dim3(1, FACE1 / B0 / B2 / B3, 1), B0 * B2 * B3>>>(r, lks.u[1], rcv_buf, ic);
    }

    if (NPROC0 > 1) {
        rcv_buf = (weyl *)(mpi_HaloExc_rcvbuffer_dir(EXCH_WEYL_HALF_FLT, 0));
        mpi_HaloExc_wait_dir(EXCH_WEYL_HALF_FLT, 0);
        mpi_HaloExc_wait_dir(EXCH_WEYL_HALF_FLT, 1);
        cudaDeviceSynchronize();

        sub_bndry_blk_pm0<B0, B1, B2, B3><<<dim3(1, FACE0 / B1 / B2 / B3, 1), B1 * B2 * B3>>>(r, lks.u[0], rcv_buf, ic);
    }
}
#endif

void sap_com_gpu(int ic, spinor_field *psi, spinor_field *rho, links_t lks) {
    constexpr int vol = SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3;
    int bc = bc_type();

#if NPROC > 1
    Dw_send_blk<SAPBS0, SAPBS1, SAPBS2, SAPBS3>(psi, lks.u, ic);
#endif
    dwbnd<SAPBS0, SAPBS1, SAPBS2, SAPBS3><<<dim3(1, VOLUME / vol / 2), 32>>>(ic, lks, psi, rho, cpr[0] * L0 / SAPBS0, bc);

    nvtxRangePush("Dw_rcv_blk");
#if NPROC > 1
    Dw_rcv_blk<SAPBS0, SAPBS1, SAPBS2, SAPBS3>(rho, lks, ic);
#endif
    nvtxRangePop();
}
