
/*******************************************************************************
*
* File sw_term_gpu.cu
*
* Copyright (C) 2011-2018, 2021, 2023 Martin Luescher, Antonio Rago
                2022-2025 Antonio Rago, Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* GPU implementation of the Sheikholeslami-Wohlert (SW, clover) term for the
* improved Wilson Dirac operator in double precision. *
*
*
*   int sw_term_gpu(ptset_t pt)
*     High-level entry point on the GPU: construct the SW clover term from
*     the current double precision gauge field and field tensor, apply the
*     chosen standard or exponential form, handle boundary time-slices, and
*     optionally invert the SW blocks on the point set pt, returning a nonzero
*     value if any inversion or workspace setup failed.
*
*
* The traditional expression for the SW term is
*
*  c(x0)+csw*(i/4)*sigma_{mu nu}*Fhat_{mu nu}(x),
*
* where
*
*  c(x0) = 4+m0+cF[0]-1     if x0=1 (open, SF or open-SF bc),
*          4+m0+cF[1]-1     if x0=NPROCO*L0-2 (open bc),
*                           or x0=NPROC0*L0-1 (SF or open-SF bc),
*          4+m0             otherwise,
*
*  sigma_{mu nu}=(i/2)*[gamma_mu,gamma_nu],
*
* and Fhat_{mu nu} is the standard (clover) expression for the gauge field
* tensor as computed by the CPU program ftensor() [tcharge/ftensor.c].
*
* If the alternative "exponential" expression is chosen for the SW term, the
* expression above gets replaced by
*
*  c(x0)*exp{[csw/(4+m0)]*(i/4)*sigma_{mu nu}*Fhat_{mu nu}(x)}.
*
* The quark mass m0, the improvement coefficients csw and cF as well as the
* flag that selects the type of SW term are obtained from the parameter data
* base by calling sw_parms() [flags/lat_parms.c].
*
* Along the boundaries of the lattice at global time
*
*  x0=0                (open boundary conditions),
*
*  x0=NPROC0*L0-1      (open boundary conditions),
*
* the SW term is set to unity.
*
* The order N returned by sw_order() is the order used by sw_term() if the
* exponential variant of the SW term is chosen.
*
* The programs in this module are assumed to be called by the OpenMP master
* thread on all MPI processes simultaneously.
*
*   static void alloc_swexp_ws_gpu(int N)
*     Allocate and initialize GPU workspace for inverse factorial coefficients
*     used in the exponential SW polynomial approximation of order N and
*     transfer them to device constant memory.
*
*   static __device__ __inline__ void u3_alg2pauli1(u3_alg_dble *X,
*                                                   pauli_dble *m)
*     Map an su(3) algebra element X into selected entries of a Pauli block
*     m corresponding to one of the clover subblocks for the SW term.
*
*   static __device__ __inline__ void u3_alg2pauli2(u3_alg_dble *X,
*                                                   pauli_dble *m)
*     Accumulate contributions from an su(3) algebra element X into a Pauli
*     block m for a second pattern of clover subblock components.
*
*   static __device__ __inline__ void u3_alg2pauli3(u3_alg_dble *X,
*                                                   pauli_dble *m)
*     Fill the remaining Pauli block entries m from an su(3) algebra element
*     X so that the full 6 by 6 clover subblock is represented in m.
*
*   static __device__ void lc3_pauli_mat_gpu(double *c, pauli_dble *A1,
*                                            pauli_dble *A2, pauli_dble *B)
*     Form a linear combination of two Pauli blocks A1 and A2 with scalar
*     coefficients c and write the result into B, including the scalar
*     identity part in the first six diagonal components.
*
*   static void __global__ set_swd_gpu(ft_dble_t ft, double c1,
*                                      double c2, pauli_field_dble *p)
*     For each lattice site, build the standard SW clover Pauli blocks from
*     the double precision field tensor ft, using coefficients c1 and c2, and
*     store the result in the global double precision SW field p.
*
*   static void __device__ __inline__ add_pauli_mat_gpu(double *u, double *v, double *w)
*     Add two Pauli block arrays u and v elementwise and store the sum in w.
*
*   static void __device__ __inline__ square_pauli_mat_gpu(const double *w,double *u)
*     Compute the square of a Pauli block w, using the clover block structure,
*     and store the resulting Pauli block in u.
*
*   static void __device__ __inline__
*   prod_commuting_pauli_mat_gpu(const double *__restrict__ v, const double *__restrict__ w,
*                                double *__restrict__ u)
*     Multiply two commuting Pauli blocks v and w using the clover block
*     structure assumptions and write the product block into u.
*
*   static double __device__ __forceinline__ *   tr0_pauli_mat_gpu(const double *v)
*     Return the trace of the diagonal spinor components of a Pauli block v.
*
*   static double __device__
*   tr1_pauli_mat_gpu(const double *v, const double *w)
*     Return a scalar trace-like contraction between Pauli blocks v and w,
*     combining diagonal and off-diagonal components according to the clover
*     block structure.
*
*   static __device__ void sw_cpoly_gpu(const pauli_dble *A,pauli_dble *Aws,
*                                       double *psv)
*     Compute the scalar coefficients psv of the characteristic polynomial
*     of a Pauli block A using auxiliary Pauli blocks Aws for powers of A.
*
*   static __device__ void sw_cayley_gpu(int n,int s,double *psv, double *q)
*     Given the polynomial coefficients psv and the desired exponential order
*     n, build the Cayley transformed expansion coefficients q for the chosen
*     variant (selected by s) using the precomputed inverse factorial table.
*
*   static void __global__ set_exp_swd_gpu(int Norder, int pt_set,
*                                   ft_dble_t ft, double c1,double c2,
*                                   pauli_field_dble *p)
*     For each lattice site in the specified point set pt_set, constructs the
*     SW clover Pauli blocks from the double precision field tensor ft, applies
*     the exponential representation of order Norder with parameters c1 and
*     c2, and store the resulting blocks in the global double precision SW
*     field p.
*
*   static __global__ void add_swd_bndry(const int x0, const double cf,
*                                        pauli_field_dble *pli)
*     On the time-slice with global time coordinate x0, add the boundary
*     correction factor cf to the diagonal entries of the SW Pauli blocks
*     stored in the field pli.
*
*   static __global__ void set2unity(const int x0, pauli_field_dble *pli)
*     On the time-slice with global time coordinate x0, overwrite the SW
*     Pauli blocks in pli with the identity Pauli blocks at every spatial
*     site.
*
*   static void __global__ invert_sw(ptset_t pt, pauli_field_dble *pli,
*                                    int *rfail)
*     On the selected point set pt, invert the local SW Pauli blocks stored
*     in the field pli using the GPU Pauli inversion routine, update pli in
*     place, and record any local inversion failures in rfail.
*
*
*
*******************************************************************************/

extern "C" {
#include "flags_gpu.h"
#include "flags.h"
#include "sw_term.h"
#include "utils.h"
}
#include "data_gpu.h"
#include "gpu.h"
#include "su3.h"
#include "uflds.h"
#include "gpu_geometry.cuh"
#include "tcharge_gpu.h"
#include "access_gpu.cuh"
#include "sw_term_gpu.h"
#include "nthread_gpu.h"
#include "utils_gpu.h"
#include "cuda_runtime.h"
#include "sw_invert.cuh"
#include "global.h"

static int *ifail_pauli = nullptr;

static __device__ double *inv_fact;

static void alloc_swexp_ws_gpu(int N) {
    int n, k;
    double *p;
    cudaError_t err;

    error_gpu(N <= 0, 1, "alloc_swexp_ws_gpu()", "Exp order of approximation must be greater than 0");

    if (N >= 1) {
        if (N < 5) {
            n = 5;
        } else {
            n = N;
        }

        p = (double *)malloc((n + 2) * sizeof(double));
        error_gpu(p == nullptr, 1, "alloc_swexp_ws_gpu()", "Unable to allocate memoery for the inverse factorial");

        p[0] = 1.0;

        for (k = 1; k < (n + 2); k++) {
            p[k] = p[k - 1] / (double)(k);
        }
        double *d_data;
        err = cudaMalloc(&d_data, (n + 2) * sizeof(*p));
        error_check(err);
        err = cudaMemcpy(d_data, p, (n + 2) * sizeof(*p), cudaMemcpyHostToDevice);
        error_check(err);
        err = cudaMemcpyToSymbol(inv_fact, &d_data, sizeof(p));

        error_check(err);

        return;
    } else {
        return;
    }
}

static __device__ __inline__ void u3_alg2pauli1(u3_alg_dble *X, pauli_dble *m) {
    (*m).u[10] = -(*X).c1;

    (*m).u[12] = -(*X).c5;
    (*m).u[13] = (*X).c4;
    (*m).u[14] = -(*X).c7;
    (*m).u[15] = (*X).c6;

    (*m).u[18] = -(*X).c5;
    (*m).u[19] = -(*X).c4;
    (*m).u[20] = -(*X).c2;

    (*m).u[22] = -(*X).c9;
    (*m).u[23] = (*X).c8;
    (*m).u[24] = -(*X).c7;
    (*m).u[25] = -(*X).c6;
    (*m).u[26] = -(*X).c9;
    (*m).u[27] = -(*X).c8;
    (*m).u[28] = -(*X).c3;
}

static __device__ __inline__ void u3_alg2pauli2(u3_alg_dble *X, pauli_dble *m) {
    (*m).u[11] = (*X).c1;
    (*m).u[12] += (*X).c4;
    (*m).u[13] += (*X).c5;
    (*m).u[14] += (*X).c6;
    (*m).u[15] += (*X).c7;

    (*m).u[18] -= (*X).c4;
    (*m).u[19] += (*X).c5;

    (*m).u[21] = (*X).c2;
    (*m).u[22] += (*X).c8;
    (*m).u[23] += (*X).c9;
    (*m).u[24] -= (*X).c6;
    (*m).u[25] += (*X).c7;
    (*m).u[26] -= (*X).c8;
    (*m).u[27] += (*X).c9;

    (*m).u[29] = (*X).c3;
}

static __device__ __inline__ void u3_alg2pauli3(u3_alg_dble *X, pauli_dble *m) {
    (*m).u[0] = -(*X).c1;
    (*m).u[1] = -(*X).c2;
    (*m).u[2] = -(*X).c3;
    (*m).u[3] = (*X).c1;
    (*m).u[4] = (*X).c2;
    (*m).u[5] = (*X).c3;
    (*m).u[6] = -(*X).c5;
    (*m).u[7] = (*X).c4;
    (*m).u[8] = -(*X).c7;
    (*m).u[9] = (*X).c6;

    (*m).u[16] = -(*X).c9;
    (*m).u[17] = (*X).c8;

    (*m).u[30] = (*X).c5;
    (*m).u[31] = -(*X).c4;
    (*m).u[32] = (*X).c7;
    (*m).u[33] = -(*X).c6;
    (*m).u[34] = (*X).c9;
    (*m).u[35] = -(*X).c8;
}

static __device__ void lc3_pauli_mat_gpu(double *c, pauli_dble *A1, pauli_dble *A2, pauli_dble *B) {
    double *u, *v, *w, *um;

    u = A1[0].u;
    v = A2[0].u;
    w = B[0].u;
    um = u + 36;

    for (; u < um; u++) {
        w[0] = c[1] * u[0] + c[2] * v[0];
        v += 1;
        w += 1;
    }

    w = B[0].u;
    w[0] += c[0];
    w[1] += c[0];
    w[2] += c[0];
    w[3] += c[0];
    w[4] += c[0];
    w[5] += c[0];
}

static void __global__ set_swd_gpu(ft_dble_t ft, double c1, double c2, pauli_field_dble *p) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    u3_alg_dble X, Y1, Y2;
    pauli_dble m[2];

    if (ix >= VOLUME) { return; }

    load_u3_alg_gpu<VOLUME>(ix, ft.f[3], &Y1);
    load_u3_alg_gpu<VOLUME>(ix, ft.f[0], &Y2);

    _u3_alg_mul_sub(X, c2, Y1, Y2);
    u3_alg2pauli1(&X, m);

    _u3_alg_mul_add(X, c2, Y1, Y2);
    u3_alg2pauli1(&X, m + 1);

    load_u3_alg_gpu<VOLUME>(ix, ft.f[4], &Y1);
    load_u3_alg_gpu<VOLUME>(ix, ft.f[1], &Y2);

    _u3_alg_mul_sub(X, c2, Y1, Y2);
    u3_alg2pauli2(&X, m);

    _u3_alg_mul_add(X, c2, Y1, Y2);
    u3_alg2pauli2(&X, m + 1);

    load_u3_alg_gpu<VOLUME>(ix, ft.f[5], &Y1);
    load_u3_alg_gpu<VOLUME>(ix, ft.f[2], &Y2);

    _u3_alg_mul_sub(X, c2, Y1, Y2);
    u3_alg2pauli3(&X, m);

    _u3_alg_mul_add(X, c2, Y1, Y2);
    u3_alg2pauli3(&X, m + 1);

    for (int k = 0; k < 2; k++) {
        m[k].u[0] += c1;
        m[k].u[1] += c1;
        m[k].u[2] += c1;
        m[k].u[3] += c1;
        m[k].u[4] += c1;
        m[k].u[5] += c1;
    }

    setPauli2_dble(ix, p, m);
}

static void __device__ __inline__ add_pauli_mat_gpu(double *u, double *v, double *w) {
    double *um;

    um = u + 36;

    for (; u < um; u++) {
        w[0] = u[0] + v[0];
        v += 1;
        w += 1;
    }
}

static void __device__ __inline__ square_pauli_mat_gpu(const double *w, double *u) {
    u[0] = w[0] * w[0] + w[6] * w[6] + w[7] * w[7] + w[8] * w[8] + w[9] * w[9] + w[10] * w[10] + w[11] * w[11] + w[12] * w[12] +
           w[13] * w[13] + w[14] * w[14] + w[15] * w[15];
    u[1] = w[1] * w[1] + w[6] * w[6] + w[7] * w[7] + w[16] * w[16] + w[17] * w[17] + w[18] * w[18] + w[19] * w[19] +
           w[20] * w[20] + w[21] * w[21] + w[22] * w[22] + w[23] * w[23];
    u[2] = w[2] * w[2] + w[8] * w[8] + w[9] * w[9] + w[16] * w[16] + w[17] * w[17] + w[24] * w[24] + w[25] * w[25] +
           w[26] * w[26] + w[27] * w[27] + w[28] * w[28] + w[29] * w[29];
    u[3] = w[3] * w[3] + w[10] * w[10] + w[11] * w[11] + w[18] * w[18] + w[19] * w[19] + w[24] * w[24] + w[25] * w[25] +
           w[30] * w[30] + w[31] * w[31] + w[32] * w[32] + w[33] * w[33];
    u[4] = w[4] * w[4] + w[12] * w[12] + w[13] * w[13] + w[20] * w[20] + w[21] * w[21] + w[26] * w[26] + w[27] * w[27] +
           w[30] * w[30] + w[31] * w[31] + w[34] * w[34] + w[35] * w[35];
    u[5] = w[5] * w[5] + w[14] * w[14] + w[15] * w[15] + w[22] * w[22] + w[23] * w[23] + w[28] * w[28] + w[29] * w[29] +
           w[32] * w[32] + w[33] * w[33] + w[34] * w[34] + w[35] * w[35];
    u[6] = (w[0] + w[1]) * w[6] + w[8] * w[16] + w[9] * w[17] + w[10] * w[18] + w[11] * w[19] + w[12] * w[20] + w[13] * w[21] +
           w[14] * w[22] + w[15] * w[23];
    u[7] = (w[0] + w[1]) * w[7] + w[9] * w[16] - w[8] * w[17] + w[11] * w[18] - w[10] * w[19] + w[13] * w[20] - w[12] * w[21] +
           w[15] * w[22] - w[14] * w[23];
    u[8] = (w[0] + w[2]) * w[8] + w[6] * w[16] - w[7] * w[17] + w[10] * w[24] + w[11] * w[25] + w[12] * w[26] + w[13] * w[27] +
           w[14] * w[28] + w[15] * w[29];
    u[9] = (w[0] + w[2]) * w[9] + w[7] * w[16] + w[6] * w[17] + w[11] * w[24] - w[10] * w[25] + w[13] * w[26] - w[12] * w[27] +
           w[15] * w[28] - w[14] * w[29];
    u[10] = (w[0] + w[3]) * w[10] + w[6] * w[18] - w[7] * w[19] + w[8] * w[24] - w[9] * w[25] + w[12] * w[30] + w[13] * w[31] +
            w[14] * w[32] + w[15] * w[33];
    u[11] = (w[0] + w[3]) * w[11] + w[7] * w[18] + w[6] * w[19] + w[9] * w[24] + w[8] * w[25] + w[13] * w[30] - w[12] * w[31] +
            w[15] * w[32] - w[14] * w[33];
    u[12] = (w[0] + w[4]) * w[12] + w[6] * w[20] - w[7] * w[21] + w[8] * w[26] - w[9] * w[27] + w[10] * w[30] - w[11] * w[31] +
            w[14] * w[34] + w[15] * w[35];
    u[13] = (w[0] + w[4]) * w[13] + w[7] * w[20] + w[6] * w[21] + w[9] * w[26] + w[8] * w[27] + w[11] * w[30] + w[10] * w[31] +
            w[15] * w[34] - w[14] * w[35];
    u[14] = (w[0] + w[5]) * w[14] + w[6] * w[22] - w[7] * w[23] + w[8] * w[28] - w[9] * w[29] + w[10] * w[32] - w[11] * w[33] +
            w[12] * w[34] - w[13] * w[35];
    u[15] = (w[0] + w[5]) * w[15] + w[7] * w[22] + w[6] * w[23] + w[9] * w[28] + w[8] * w[29] + w[11] * w[32] + w[10] * w[33] +
            w[13] * w[34] + w[12] * w[35];
    u[16] = w[6] * w[8] + w[7] * w[9] + (w[1] + w[2]) * w[16] + w[18] * w[24] + w[19] * w[25] + w[20] * w[26] + w[21] * w[27] +
            w[22] * w[28] + w[23] * w[29];
    u[17] = -(w[7] * w[8]) + w[6] * w[9] + (w[1] + w[2]) * w[17] + w[19] * w[24] - w[18] * w[25] + w[21] * w[26] -
            w[20] * w[27] + w[23] * w[28] - w[22] * w[29];
    u[18] = w[6] * w[10] + w[7] * w[11] + (w[1] + w[3]) * w[18] + w[16] * w[24] - w[17] * w[25] + w[20] * w[30] +
            w[21] * w[31] + w[22] * w[32] + w[23] * w[33];
    u[19] = -(w[7] * w[10]) + w[6] * w[11] + (w[1] + w[3]) * w[19] + w[17] * w[24] + w[16] * w[25] + w[21] * w[30] -
            w[20] * w[31] + w[23] * w[32] - w[22] * w[33];
    u[20] = w[6] * w[12] + w[7] * w[13] + (w[1] + w[4]) * w[20] + w[16] * w[26] - w[17] * w[27] + w[18] * w[30] -
            w[19] * w[31] + w[22] * w[34] + w[23] * w[35];
    u[21] = -(w[7] * w[12]) + w[6] * w[13] + (w[1] + w[4]) * w[21] + w[17] * w[26] + w[16] * w[27] + w[19] * w[30] +
            w[18] * w[31] + w[23] * w[34] - w[22] * w[35];
    u[22] = w[6] * w[14] + w[7] * w[15] + (w[1] + w[5]) * w[22] + w[16] * w[28] - w[17] * w[29] + w[18] * w[32] -
            w[19] * w[33] + w[20] * w[34] - w[21] * w[35];
    u[23] = -(w[7] * w[14]) + w[6] * w[15] + (w[1] + w[5]) * w[23] + w[17] * w[28] + w[16] * w[29] + w[19] * w[32] +
            w[18] * w[33] + w[21] * w[34] + w[20] * w[35];
    u[24] = w[8] * w[10] + w[9] * w[11] + w[16] * w[18] + w[17] * w[19] + (w[2] + w[3]) * w[24] + w[26] * w[30] +
            w[27] * w[31] + w[28] * w[32] + w[29] * w[33];
    u[25] = -(w[9] * w[10]) + w[8] * w[11] - w[17] * w[18] + w[16] * w[19] + (w[2] + w[3]) * w[25] + w[27] * w[30] -
            w[26] * w[31] + w[29] * w[32] - w[28] * w[33];
    u[26] = w[8] * w[12] + w[9] * w[13] + w[16] * w[20] + w[17] * w[21] + (w[2] + w[4]) * w[26] + w[24] * w[30] -
            w[25] * w[31] + w[28] * w[34] + w[29] * w[35];
    u[27] = -(w[9] * w[12]) + w[8] * w[13] - w[17] * w[20] + w[16] * w[21] + (w[2] + w[4]) * w[27] + w[25] * w[30] +
            w[24] * w[31] + w[29] * w[34] - w[28] * w[35];
    u[28] = w[8] * w[14] + w[9] * w[15] + w[16] * w[22] + w[17] * w[23] + (w[2] + w[5]) * w[28] + w[24] * w[32] -
            w[25] * w[33] + w[26] * w[34] - w[27] * w[35];
    u[29] = -(w[9] * w[14]) + w[8] * w[15] - w[17] * w[22] + w[16] * w[23] + (w[2] + w[5]) * w[29] + w[25] * w[32] +
            w[24] * w[33] + w[27] * w[34] + w[26] * w[35];
    u[30] = w[10] * w[12] + w[11] * w[13] + w[18] * w[20] + w[19] * w[21] + w[24] * w[26] + w[25] * w[27] +
            (w[3] + w[4]) * w[30] + w[32] * w[34] + w[33] * w[35];
    u[31] = -(w[11] * w[12]) + w[10] * w[13] - w[19] * w[20] + w[18] * w[21] - w[25] * w[26] + w[24] * w[27] +
            (w[3] + w[4]) * w[31] + w[33] * w[34] - w[32] * w[35];
    u[32] = w[10] * w[14] + w[11] * w[15] + w[18] * w[22] + w[19] * w[23] + w[24] * w[28] + w[25] * w[29] +
            (w[3] + w[5]) * w[32] + w[30] * w[34] - w[31] * w[35];
    u[33] = -(w[11] * w[14]) + w[10] * w[15] - w[19] * w[22] + w[18] * w[23] - w[25] * w[28] + w[24] * w[29] +
            (w[3] + w[5]) * w[33] + w[31] * w[34] + w[30] * w[35];
    u[34] = w[12] * w[14] + w[13] * w[15] + w[20] * w[22] + w[21] * w[23] + w[26] * w[28] + w[27] * w[29] + w[30] * w[32] +
            w[31] * w[33] + (w[4] + w[5]) * w[34];
    u[35] = -(w[13] * w[14]) + w[12] * w[15] - w[21] * w[22] + w[20] * w[23] - w[27] * w[28] + w[26] * w[29] - w[31] * w[32] +
            w[30] * w[33] + (w[4] + w[5]) * w[35];
}

static void __device__ __inline__ prod_commuting_pauli_mat_gpu(const double *__restrict__ v, const double *__restrict__ w,
                                                               double *__restrict__ u) {
    u[0] = v[0] * w[0] + v[6] * w[6] + v[7] * w[7] + v[8] * w[8] + v[9] * w[9] + v[10] * w[10] + v[11] * w[11] + v[12] * w[12] +
           v[13] * w[13] + v[14] * w[14] + v[15] * w[15];
    u[1] = v[1] * w[1] + v[6] * w[6] + v[7] * w[7] + v[16] * w[16] + v[17] * w[17] + v[18] * w[18] + v[19] * w[19] +
           v[20] * w[20] + v[21] * w[21] + v[22] * w[22] + v[23] * w[23];
    u[2] = v[2] * w[2] + v[8] * w[8] + v[9] * w[9] + v[16] * w[16] + v[17] * w[17] + v[24] * w[24] + v[25] * w[25] +
           v[26] * w[26] + v[27] * w[27] + v[28] * w[28] + v[29] * w[29];
    u[3] = v[3] * w[3] + v[10] * w[10] + v[11] * w[11] + v[18] * w[18] + v[19] * w[19] + v[24] * w[24] + v[25] * w[25] +
           v[30] * w[30] + v[31] * w[31] + v[32] * w[32] + v[33] * w[33];
    u[4] = v[4] * w[4] + v[12] * w[12] + v[13] * w[13] + v[20] * w[20] + v[21] * w[21] + v[26] * w[26] + v[27] * w[27] +
           v[30] * w[30] + v[31] * w[31] + v[34] * w[34] + v[35] * w[35];
    u[5] = v[5] * w[5] + v[14] * w[14] + v[15] * w[15] + v[22] * w[22] + v[23] * w[23] + v[28] * w[28] + v[29] * w[29] +
           v[32] * w[32] + v[33] * w[33] + v[34] * w[34] + v[35] * w[35];
    u[6] = v[6] * w[1] + v[0] * w[6] + v[8] * w[16] + v[9] * w[17] + v[10] * w[18] + v[11] * w[19] + v[12] * w[20] +
           v[13] * w[21] + v[14] * w[22] + v[15] * w[23];
    u[7] = v[7] * w[1] + v[0] * w[7] + v[9] * w[16] - v[8] * w[17] + v[11] * w[18] - v[10] * w[19] + v[13] * w[20] -
           v[12] * w[21] + v[15] * w[22] - v[14] * w[23];
    u[8] = v[8] * w[2] + v[0] * w[8] + v[6] * w[16] - v[7] * w[17] + v[10] * w[24] + v[11] * w[25] + v[12] * w[26] +
           v[13] * w[27] + v[14] * w[28] + v[15] * w[29];
    u[9] = v[9] * w[2] + v[0] * w[9] + v[7] * w[16] + v[6] * w[17] + v[11] * w[24] - v[10] * w[25] + v[13] * w[26] -
           v[12] * w[27] + v[15] * w[28] - v[14] * w[29];
    u[10] = v[10] * w[3] + v[0] * w[10] + v[6] * w[18] - v[7] * w[19] + v[8] * w[24] - v[9] * w[25] + v[12] * w[30] +
            v[13] * w[31] + v[14] * w[32] + v[15] * w[33];
    u[11] = v[11] * w[3] + v[0] * w[11] + v[7] * w[18] + v[6] * w[19] + v[9] * w[24] + v[8] * w[25] + v[13] * w[30] -
            v[12] * w[31] + v[15] * w[32] - v[14] * w[33];
    u[12] = v[12] * w[4] + v[0] * w[12] + v[6] * w[20] - v[7] * w[21] + v[8] * w[26] - v[9] * w[27] + v[10] * w[30] -
            v[11] * w[31] + v[14] * w[34] + v[15] * w[35];
    u[13] = v[13] * w[4] + v[0] * w[13] + v[7] * w[20] + v[6] * w[21] + v[9] * w[26] + v[8] * w[27] + v[11] * w[30] +
            v[10] * w[31] + v[15] * w[34] - v[14] * w[35];
    u[14] = v[14] * w[5] + v[0] * w[14] + v[6] * w[22] - v[7] * w[23] + v[8] * w[28] - v[9] * w[29] + v[10] * w[32] -
            v[11] * w[33] + v[12] * w[34] - v[13] * w[35];
    u[15] = v[15] * w[5] + v[0] * w[15] + v[7] * w[22] + v[6] * w[23] + v[9] * w[28] + v[8] * w[29] + v[11] * w[32] +
            v[10] * w[33] + v[13] * w[34] + v[12] * w[35];
    u[16] = v[16] * w[2] + v[6] * w[8] + v[7] * w[9] + v[1] * w[16] + v[18] * w[24] + v[19] * w[25] + v[20] * w[26] +
            v[21] * w[27] + v[22] * w[28] + v[23] * w[29];
    u[17] = v[17] * w[2] - v[7] * w[8] + v[6] * w[9] + v[1] * w[17] + v[19] * w[24] - v[18] * w[25] + v[21] * w[26] -
            v[20] * w[27] + v[23] * w[28] - v[22] * w[29];
    u[18] = v[18] * w[3] + v[6] * w[10] + v[7] * w[11] + v[1] * w[18] + v[16] * w[24] - v[17] * w[25] + v[20] * w[30] +
            v[21] * w[31] + v[22] * w[32] + v[23] * w[33];
    u[19] = v[19] * w[3] - v[7] * w[10] + v[6] * w[11] + v[1] * w[19] + v[17] * w[24] + v[16] * w[25] + v[21] * w[30] -
            v[20] * w[31] + v[23] * w[32] - v[22] * w[33];
    u[20] = v[20] * w[4] + v[6] * w[12] + v[7] * w[13] + v[1] * w[20] + v[16] * w[26] - v[17] * w[27] + v[18] * w[30] -
            v[19] * w[31] + v[22] * w[34] + v[23] * w[35];
    u[21] = v[21] * w[4] - v[7] * w[12] + v[6] * w[13] + v[1] * w[21] + v[17] * w[26] + v[16] * w[27] + v[19] * w[30] +
            v[18] * w[31] + v[23] * w[34] - v[22] * w[35];
    u[22] = v[22] * w[5] + v[6] * w[14] + v[7] * w[15] + v[1] * w[22] + v[16] * w[28] - v[17] * w[29] + v[18] * w[32] -
            v[19] * w[33] + v[20] * w[34] - v[21] * w[35];
    u[23] = v[23] * w[5] - v[7] * w[14] + v[6] * w[15] + v[1] * w[23] + v[17] * w[28] + v[16] * w[29] + v[19] * w[32] +
            v[18] * w[33] + v[21] * w[34] + v[20] * w[35];
    u[24] = v[24] * w[3] + v[8] * w[10] + v[9] * w[11] + v[16] * w[18] + v[17] * w[19] + v[2] * w[24] + v[26] * w[30] +
            v[27] * w[31] + v[28] * w[32] + v[29] * w[33];
    u[25] = v[25] * w[3] - v[9] * w[10] + v[8] * w[11] - v[17] * w[18] + v[16] * w[19] + v[2] * w[25] + v[27] * w[30] -
            v[26] * w[31] + v[29] * w[32] - v[28] * w[33];
    u[26] = v[26] * w[4] + v[8] * w[12] + v[9] * w[13] + v[16] * w[20] + v[17] * w[21] + v[2] * w[26] + v[24] * w[30] -
            v[25] * w[31] + v[28] * w[34] + v[29] * w[35];
    u[27] = v[27] * w[4] - v[9] * w[12] + v[8] * w[13] - v[17] * w[20] + v[16] * w[21] + v[2] * w[27] + v[25] * w[30] +
            v[24] * w[31] + v[29] * w[34] - v[28] * w[35];
    u[28] = v[28] * w[5] + v[8] * w[14] + v[9] * w[15] + v[16] * w[22] + v[17] * w[23] + v[2] * w[28] + v[24] * w[32] -
            v[25] * w[33] + v[26] * w[34] - v[27] * w[35];
    u[29] = v[29] * w[5] - v[9] * w[14] + v[8] * w[15] - v[17] * w[22] + v[16] * w[23] + v[2] * w[29] + v[25] * w[32] +
            v[24] * w[33] + v[27] * w[34] + v[26] * w[35];
    u[30] = v[30] * w[4] + v[10] * w[12] + v[11] * w[13] + v[18] * w[20] + v[19] * w[21] + v[24] * w[26] + v[25] * w[27] +
            v[3] * w[30] + v[32] * w[34] + v[33] * w[35];
    u[31] = v[31] * w[4] - v[11] * w[12] + v[10] * w[13] - v[19] * w[20] + v[18] * w[21] - v[25] * w[26] + v[24] * w[27] +
            v[3] * w[31] + v[33] * w[34] - v[32] * w[35];
    u[32] = v[32] * w[5] + v[10] * w[14] + v[11] * w[15] + v[18] * w[22] + v[19] * w[23] + v[24] * w[28] + v[25] * w[29] +
            v[3] * w[32] + v[30] * w[34] - v[31] * w[35];
    u[33] = v[33] * w[5] - v[11] * w[14] + v[10] * w[15] - v[19] * w[22] + v[18] * w[23] - v[25] * w[28] + v[24] * w[29] +
            v[3] * w[33] + v[31] * w[34] + v[30] * w[35];
    u[34] = v[34] * w[5] + v[12] * w[14] + v[13] * w[15] + v[20] * w[22] + v[21] * w[23] + v[26] * w[28] + v[27] * w[29] +
            v[30] * w[32] + v[31] * w[33] + v[4] * w[34];
    u[35] = v[35] * w[5] - v[13] * w[14] + v[12] * w[15] - v[21] * w[22] + v[20] * w[23] - v[27] * w[28] + v[26] * w[29] -
            v[31] * w[32] + v[30] * w[33] + v[4] * w[35];
}

static double __device__ __forceinline__ tr0_pauli_mat_gpu(const double *v) {
    return v[0] + v[1] + v[2] + v[3] + v[4] + v[5];
}

static double __device__ tr1_pauli_mat_gpu(const double *v, const double *w) {
    return v[0] * w[0] + v[1] * w[1] + v[2] * w[2] + v[3] * w[3] + v[4] * w[4] + v[5] * w[5] +
           2 * (v[6] * w[6] + v[7] * w[7] + v[8] * w[8] + v[9] * w[9] + v[10] * w[10] + v[11] * w[11] + v[12] * w[12] +
                v[13] * w[13] + v[14] * w[14] + v[15] * w[15] + v[16] * w[16] + v[17] * w[17] + v[18] * w[18] + v[19] * w[19] +
                v[20] * w[20] + v[21] * w[21] + v[22] * w[22] + v[23] * w[23] + v[24] * w[24] + v[25] * w[25] + v[26] * w[26] +
                v[27] * w[27] + v[28] * w[28] + v[29] * w[29] + v[30] * w[30] + v[31] * w[31] + v[32] * w[32] + v[33] * w[33] +
                v[34] * w[34] + v[35] * w[35]);
}

static __device__ void sw_cpoly_gpu(const pauli_dble *A, pauli_dble *Aws, double *psv) {
    double tr[5];
    square_pauli_mat_gpu(A[0].u, Aws[0].u);
    prod_commuting_pauli_mat_gpu(A[0].u, Aws[0].u, Aws[1].u);

    tr[0] = tr0_pauli_mat_gpu(Aws[0].u);
    tr[1] = tr0_pauli_mat_gpu(Aws[1].u);
    tr[2] = tr1_pauli_mat_gpu(Aws[0].u, Aws[0].u);
    tr[3] = tr1_pauli_mat_gpu(Aws[0].u, Aws[1].u);
    tr[4] = tr1_pauli_mat_gpu(Aws[1].u, Aws[1].u);

    psv[0] = (1.0 / 144.0) * (8.0 * tr[1] * tr[1] - 24.0 * tr[4] + tr[0] * (18.0 * tr[2] - 3.0 * tr[0] * tr[0]));
    psv[1] = (1.0 / 30.0) * (5.0 * tr[0] * tr[1] - 6.0 * tr[3]);
    psv[2] = (1.0 / 8.0) * (tr[0] * tr[0] - 2.0 * tr[2]);
    psv[3] = (-1.0 / 3.0) * tr[1];
    psv[4] = -0.5 * tr[0];
}

static __device__ void sw_cayley_gpu(int n, int s, double *psv, double *q) {
    int k, ic;
    double q5;

    if (n > 5) {
        if (s == 0) {
            for (ic = 5; ic >= 0; ic--) {
                q[ic] = (2 * (ic & 1) - 1) * inv_fact[n - 5 + ic];
            }

            for (ic = n - 6; ic >= 0; ic--) {
                q5 = q[5];
                q[5] = q[4];
                q[4] = q[3] - q5 * psv[4];
                q[3] = q[2] - q5 * psv[3];
                q[2] = q[1] - q5 * psv[2];
                q[1] = q[0] - q5 * psv[1];
                q[0] = (1 - 2 * (ic & 1)) * inv_fact[ic] - q5 * psv[0];
            }
        } else {
            q[5] = inv_fact[n];
            q[4] = inv_fact[n - 1];
            q[3] = inv_fact[n - 2];
            q[2] = inv_fact[n - 3];
            q[1] = inv_fact[n - 4];
            q[0] = inv_fact[n - 5];

            for (ic = n - 6; ic >= 0; ic--) {
                q5 = q[5];
                q[5] = q[4];
                q[4] = q[3] - q5 * psv[4];
                q[3] = q[2] - q5 * psv[3];
                q[2] = q[1] - q5 * psv[2];
                q[1] = q[0] - q5 * psv[1];
                q[0] = inv_fact[ic] - q5 * psv[0];
            }
        }
    } else {
        for (k = 0; k <= 5; k++) {
            if (k <= n) {
                q[k] = inv_fact[k];
            } else {
                q[k] = 0.0;
            }
        }
    }
}

static void __global__ set_exp_swd_gpu(int Norder, int pt_set, ft_dble_t ft, double c1, double c2, pauli_field_dble *p) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    u3_alg_dble X, Y1, Y2;
    pauli_dble m[6];
    double psv[5], q[6], c, s;

    if (ix >= VOLUME) { return; }

    load_u3_alg_gpu<VOLUME>(ix, ft.f[3], &Y1);
    load_u3_alg_gpu<VOLUME>(ix, ft.f[0], &Y2);

    _u3_alg_mul_sub(X, c2, Y1, Y2);
    u3_alg2pauli1(&X, m);

    _u3_alg_mul_add(X, c2, Y1, Y2);
    u3_alg2pauli1(&X, m + 1);

    load_u3_alg_gpu<VOLUME>(ix, ft.f[4], &Y1);
    load_u3_alg_gpu<VOLUME>(ix, ft.f[1], &Y2);

    _u3_alg_mul_sub(X, c2, Y1, Y2);
    u3_alg2pauli2(&X, m);

    _u3_alg_mul_add(X, c2, Y1, Y2);
    u3_alg2pauli2(&X, m + 1);

    load_u3_alg_gpu<VOLUME>(ix, ft.f[5], &Y1);
    load_u3_alg_gpu<VOLUME>(ix, ft.f[2], &Y2);

    _u3_alg_mul_sub(X, c2, Y1, Y2);
    u3_alg2pauli3(&X, m);

    _u3_alg_mul_add(X, c2, Y1, Y2);
    u3_alg2pauli3(&X, m + 1);

    if (pt_set == ALL_PTS) {
        c = 1. / c1;
        s = 0;
    } else if ((pt_set == ODD_PTS) && (ix >= VOLUME / 2)) {
        c = 1. / c1;
        s = 0;
    } else {
        c = c1;
        s = 1;
    }
    for (int k = 0; k < 2; k++) {
        sw_cpoly_gpu(m + k, m + 2, psv);
        sw_cayley_gpu(Norder, s, psv, q);

        for (int j = 0; j < 6; j++) {
            q[j] *= c;
        }

        lc3_pauli_mat_gpu(q + 3, m + k, m + 2, m + 4);
        prod_commuting_pauli_mat_gpu(m[4].u, m[3].u, m[5].u);

        lc3_pauli_mat_gpu(q, m + k, m + 2, m + 4);
        add_pauli_mat_gpu(m[4].u, m[5].u, m[k].u);
    }
    setPauli2_dble(ix, p, m);
}

static __global__ void add_swd_bndry(const int x0, const double cf, pauli_field_dble *pli) {
    int x1, x2, x3;
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    pauli_dble m[2];

    if (ix >= L1 * L2 * L3) { return; }

    index_lex_to_3d<L2, L3>(ix, x1, x2, x3);
    ix = index_global(x0, x1, x2, x3);

    loadPauli2_dble(ix, pli, m);
    for (int i = 0; i < 6; i++) {
        m[0].u[i] += cf - 1;
    }
    for (int i = 0; i < 6; i++) {
        m[1].u[i] += cf - 1;
    }

    setPauli2_dble(ix, pli, m);
}

static __global__ void set2unity(const int x0, pauli_field_dble *pli) {
    int x1, x2, x3;
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    if (ix >= L1 * L2 * L3) { return; }

    index_lex_to_3d<L2, L3>(ix, x1, x2, x3);
    ix = index_global(x0, x1, x2, x3);

    pauli_dble m[2];
    loadPauli2_dble(ix, pli, m);
    for (int i = 0; i < 36; i++) {
        m[0].u[i] = (i < 6 ? 1 : 0);
    }
    for (int i = 0; i < 36; i++) {
        m[1].u[i] = (i < 6 ? 1 : 0);
    }

    setPauli2_dble(ix, pli, m);
}

static void __global__ invert_sw(ptset_t pt, pauli_field_dble *pli, int *rfail) {
    int ifail = 0, offset = 0;
    pauli_dble m[2];
    int vol = VOLUME / 2;
    if (pt == ALL_PTS) { vol = VOLUME; }
    if (pt == ODD_PTS) { offset = VOLUME / 2; }

    for (int ix = blockDim.x * blockIdx.x + threadIdx.x; ix < vol; ix += gridDim.x * blockDim.x) {
        loadPauli2_dble(ix + offset, pli, m);

        ifail |= inv_pauli_dble_gpu(0., m);
        ifail |= inv_pauli_dble_gpu(0., m + 1);
        if (ifail != 0) { atomicMax(rfail, ifail); }

        setPauli2_dble(ix + offset, pli, m);
    }
}

int sw_term_gpu(ptset_t pt) {
    ft_dble_t ftd;
    bc_parms_t bcp = bc_parms();
    int bc = bcp.type;
    int ifail = 0;
    cudaError_t err;
    sw_parms_t swp = sw_parms();
    int isw = swp.isw;
    error_gpu((isw != 1) && (isw != 0), 1, "sw_term_gpu()", "isw!= 0|1 Wrong isw value");

    pauli_field_dble *pli = swdfld_gpu();
    static int Nexp_order = -1;

    if (!query_flags_gpu(FTS_UP2DATE_GPU)) {
        ftd = ftensor_gpu();
    } else {
        ftd = get_ftensor_gpu();
    }

    double c1 = 4.0 + swp.m0;
    double c2 = -0.5 * swp.csw;

    if (isw == 0) {
        set_swd_gpu<<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ftd, c1, c2, pli);

        if ((cpr[0] == 0) && (bc != 3)) {
            add_swd_bndry<<<(L1 * L2 * L3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(1, bcp.cF[0], pli);
            set2unity<<<(L1 * L2 * L3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(0, pli);
        }

        if ((cpr[0] == NPROC0 - 1) && (bc == 0)) {
            add_swd_bndry<<<(L1 * L2 * L3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(L0 - 2, bcp.cF[1], pli);
            set2unity<<<(L1 * L2 * L3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(L0 - 1, pli);
        }

        if ((cpr[0] == NPROC0 - 1) && ((bc == 1) || (bc == 2))) {
            add_swd_bndry<<<(L1 * L2 * L3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(L0 - 1, bcp.cF[1], pli);
        }

        if (pt != NO_PTS) {
            if (ifail_pauli == nullptr) {
                err = cudaMalloc((void **)&ifail_pauli, sizeof(int));
                error_check(err);
            }
            err = cudaMemset(ifail_pauli, 0, sizeof(int));
            error_check(err);
            invert_sw<<<(VOLUME / 2 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(pt, pli, ifail_pauli);
            err = cudaMemcpy(&ifail, ifail_pauli, sizeof(int), cudaMemcpyDeviceToHost);
        }
    } else {
        if (Nexp_order == -1) {
            Nexp_order = sw_order();
            alloc_swexp_ws_gpu(Nexp_order);
        }

        set_exp_swd_gpu<<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(Nexp_order, pt, ftd, c1, c2 / c1, pli);

        if ((cpr[0] == 0) && (bc != 3)) {
            add_swd_bndry<<<(L1 * L2 * L3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(1, bcp.cF[0], pli);
            set2unity<<<(L1 * L2 * L3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(0, pli);
        }

        if ((cpr[0] == NPROC0 - 1) && (bc == 0)) {
            add_swd_bndry<<<(L1 * L2 * L3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(L0 - 2, bcp.cF[1], pli);
            set2unity<<<(L1 * L2 * L3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(L0 - 1, pli);
        }

        if ((cpr[0] == NPROC0 - 1) && ((bc == 1) || (bc == 2))) {
            add_swd_bndry<<<(L1 * L2 * L3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(L0 - 1, bcp.cF[1], pli);
        }
    }

    set_flags_gpu(COMPUTED_SWD_GPU);

    if (pt == ODD_PTS || pt == ALL_PTS) { set_flags_gpu(INVERTED_SWD_O_GPU); }

    if (pt == EVEN_PTS || pt == ALL_PTS) { set_flags_gpu(INVERTED_SWD_E_GPU); }

    return ifail;
}
