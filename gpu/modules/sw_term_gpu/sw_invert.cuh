/*******************************************************************************
*
* File sw_invert.cuh
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Inversion of the site-diagonal clover (Pauli) term of the improved Wilson
* Dirac operator on the GPU in double precision.
*
* The module provides device helper routines to assemble,
* factorize and invert the local Pauli matrix corresponding to the clover
* term, and to write back the inverse of M + i mu into a pauli_dble
* structure.
*
*   static __device__ __inline__ int fwd_house(double eps, complex_dble aa[],
*                                              complex_dble dd[],
*                                              double rr[])
*     Perform a forward Householder-type factorization of a 6x6 complex
*     matrix stored in aa, computing auxiliary data in dd and rr for later
*     reconstruction, and return a non-zero value if the matrix is detected to
*     be nearly singular with respect to the threshold eps.
*
*   static __device__ __inline__ void solv_sys(complex_dble aa[],
*                                              const complex_dble dd[])
*     Given the factorized 6x6 matrix in aa and the diagonal data dd,
*     complete the solution of the associated upper-triangular systems in
*     place,  aa holds the transformed inverse in the factorization
*     basis.
*
*   static __device__ __inline__ void bck_house(complex_dble aa[], complex_dble dd[],
*                                               const double rr[])
*     Use the stored Householder data dd and rr to undo the factorization and
*     reconstruct, in place, the full 6x6 inverse matrix in the
*     original basis in the array aa.
*
*   static __device__ __inline__ double set_aa(double mu, const pauli_dble *__restrict__ m,
*                                              complex_dble aa[])
*     Build the 6x6 complex Hermitian matrix corresponding to the
*     Pauli (clover) block M + i mu from the compact pauli_dble
*     representation m into aa, and return the squared Frobenius norm of this
*     matrix as a measure of its size.
*
*   static __device__ __inline__ int inv_pauli_dble_gpu(double mu,
*                                                       pauli_dble *__restrict__ m)
*     Invert the local Pauli (clover) matrix  M + i mu associated with
*     m by assembling it into aa, factorizing, solving and reconstructing the
*     inverse, then overwriting m with the parameters of the inverse, and
*     return a non-zero value if the inversion is judged numerically unsafe.
*
* The constant DELTA sets the relative tolerance factor used to derive the
* pivot threshold eps from the squared norm of  M + i mu.
*
*
*******************************************************************************/

#ifndef SW_INVERT_GPU
#define SW_INVERT_GPU
#include "su3.h"

#define DELTA 1.e-4

static __device__ __inline__ int fwd_house(double eps, complex_dble aa[], complex_dble dd[], double rr[]) {
    int i, j, k, ifail;
    double r1, r2, r3;
    complex_dble z;

    ifail = 0;

    for (k = 0; k < 5; k++) {
        r1 = aa[6 * k + k].re * aa[6 * k + k].re + aa[6 * k + k].im * aa[6 * k + k].im;
        r2 = sqrt(r1);

        for (j = (k + 1); j < 6; j++) {
            r1 += (aa[6 * j + k].re * aa[6 * j + k].re + aa[6 * j + k].im * aa[6 * j + k].im);
        }

        if (r1 >= eps) {
            r1 = sqrt(r1);
        } else {
            ifail = 1;
            r1 = 1.0;
        }

        if (r2 >= (DBL_EPSILON * r1)) {
            r3 = 1.0 / r2;
            z.re = r3 * aa[6 * k + k].re;
            z.im = r3 * aa[6 * k + k].im;
        } else {
            z.re = 1.0;
            z.im = 0.0;
        }

        aa[6 * k + k].re += r1 * z.re;
        aa[6 * k + k].im += r1 * z.im;

        r3 = 1.0 / (r1 * (r1 + r2));
        rr[k] = r3;
        dd[k].re = -(r1 + r2) * r3 * z.re;
        dd[k].im = (r1 + r2) * r3 * z.im;

        for (j = (k + 1); j < 6; j++) {
            z.re = 0.0;
            z.im = 0.0;

            for (i = k; i < 6; i++) {
                z.re += (aa[6 * i + k].re * aa[6 * i + j].re + aa[6 * i + k].im * aa[6 * i + j].im);
                z.im += (aa[6 * i + k].re * aa[6 * i + j].im - aa[6 * i + k].im * aa[6 * i + j].re);
            }

            z.re *= r3;
            z.im *= r3;

            for (i = k; i < 6; i++) {
                aa[6 * i + j].re -= (z.re * aa[6 * i + k].re - z.im * aa[6 * i + k].im);
                aa[6 * i + j].im -= (z.re * aa[6 * i + k].im + z.im * aa[6 * i + k].re);
            }
        }
    }

    r1 = aa[35].re * aa[35].re + aa[35].im * aa[35].im;

    if (r1 >= eps) {
        r1 = 1.0 / r1;
    } else {
        ifail = 1;
        r1 = 1.0;
    }

    dd[5].re = r1 * aa[35].re;
    dd[5].im = -r1 * aa[35].im;

    return ifail;
}

static __device__ __inline__ void solv_sys(complex_dble aa[], const complex_dble dd[]) {
    int i, j, k;
    complex_dble z;

    for (k = 5; k > 0; k--) {
        for (i = (k - 1); i >= 0; i--) {
            z.re = aa[6 * i + k].re * dd[k].re - aa[6 * i + k].im * dd[k].im;
            z.im = aa[6 * i + k].re * dd[k].im + aa[6 * i + k].im * dd[k].re;

            for (j = (k - 1); j > i; j--) {
                z.re += (aa[6 * i + j].re * aa[6 * j + k].re - aa[6 * i + j].im * aa[6 * j + k].im);
                z.im += (aa[6 * i + j].re * aa[6 * j + k].im + aa[6 * i + j].im * aa[6 * j + k].re);
            }

            aa[6 * i + k].re = -dd[i].re * z.re + dd[i].im * z.im;
            aa[6 * i + k].im = -dd[i].re * z.im - dd[i].im * z.re;
        }
    }
}

static __device__ __inline__ void bck_house(complex_dble aa[], complex_dble dd[], const double rr[]) {
    int i, j, k;
    complex_dble z;

    aa[35].re = dd[5].re;
    aa[35].im = dd[5].im;

    for (k = 4; k >= 0; k--) {
        z.re = dd[k].re;
        z.im = dd[k].im;
        dd[k].re = aa[6 * k + k].re;
        dd[k].im = aa[6 * k + k].im;
        aa[6 * k + k].re = z.re;
        aa[6 * k + k].im = z.im;

        for (j = (k + 1); j < 6; j++) {
            dd[j].re = aa[6 * j + k].re;
            dd[j].im = aa[6 * j + k].im;
            aa[6 * j + k].re = 0.0;
            aa[6 * j + k].im = 0.0;
        }

        for (i = 0; i < 6; i++) {
            z.re = 0.0;
            z.im = 0.0;

            for (j = k; j < 6; j++) {
                z.re += (aa[6 * i + j].re * dd[j].re - aa[6 * i + j].im * dd[j].im);
                z.im += (aa[6 * i + j].re * dd[j].im + aa[6 * i + j].im * dd[j].re);
            }

            z.re *= rr[k];
            z.im *= rr[k];

            for (j = k; j < 6; j++) {
                aa[6 * i + j].re -= (z.re * dd[j].re + z.im * dd[j].im);
                aa[6 * i + j].im += (z.re * dd[j].im - z.im * dd[j].re);
            }
        }
    }
}

static __device__ __inline__ double set_aa(double mu, const pauli_dble *__restrict__ m, complex_dble aa[]) {
    int i, j;
    double sm;
    const double *u = (*m).u;
    const double *v = (*m).u + 6;

    sm = 0.0;

    for (i = 0; i < 6; i++) {
        sm += u[0] * u[0] + mu * mu;
        aa[6 * i + i].re = u[0];
        aa[6 * i + i].im = mu;
        u += 1;

        for (j = i + 1; j < 6; j++) {
            sm += 2.0 * (v[0] * v[0] + v[1] * v[1]);
            aa[6 * i + j].re = v[0];
            aa[6 * i + j].im = v[1];
            aa[6 * j + i].re = v[0];
            aa[6 * j + i].im = -v[1];
            v += 2;
        }
    }

    return sm;
}

static __device__ __inline__ int inv_pauli_dble_gpu(double mu, pauli_dble *__restrict__ m) {
    int i, j, ifail;
    double eps, sm, *u, *v;
    complex_dble *z, *w;
    complex_dble __align__(32) aa[36], __align__(32) dd[6];
    double __align__(32) rr[5];

    eps = DELTA * set_aa(mu, m, aa);
    ifail = fwd_house(eps, aa, dd, rr);
    solv_sys(aa, dd);
    bck_house(aa, dd, rr);

    sm = 0.0;
    u = (*m).u;
    v = u + 6;

    for (i = 0; i < 6; i++) {
        z = aa + 6 * i + i;
        w = z;
        sm += (*z).re * (*z).re + (*z).im * (*z).im;
        u[0] = (*z).re;
        u += 1;

        for (j = i + 1; j < 6; j++) {
            z += 1;
            w += 6;
            sm += (*z).re * (*z).re + (*z).im * (*z).im;
            sm += (*w).re * (*w).re + (*w).im * (*w).im;
            v[0] = 0.5 * ((*z).re + (*w).re);
            v[1] = 0.5 * ((*z).im - (*w).im);
            v += 2;
        }
    }

    if ((eps * sm) > 1.0) { ifail = 1; }

    return ifail;
}

#endif
