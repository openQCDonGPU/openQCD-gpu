/*******************************************************************************
*
* File su3_func_gpu.cuh
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Device helper routines for double-precision SU(3) matrix and colour-vector
* algebra.
*
* Device functions (__device__):
*
*   static __device__ __forceinline__ void su3xsu3vec(const su3_dble *u, const su3_vector_dble *psi, su3_vector_dble *chi)
*     Computes the colour vector chi = u*psi.
*
*   static __device__ __forceinline__ void su3dagxsu3vec(const su3_dble *u, const su3_vector_dble *psi, su3_vector_dble *chi)
*     Computes the colour vector chi = u^dag*psi.
*
*   static __device__ __forceinline__ void su3dagxsu3dag(const su3_dble *u, const su3_dble *v, su3_dble *w)
*     Computes the matrix product w = u^dag*v^dag.
*
*   static __device__ __forceinline__ void su3xsu3(const su3_dble *u, const su3_dble *v, su3_dble *w)
*     Computes the matrix product w = u*v.
*
*   static __device__ __forceinline__ void cm3x3_retr(const su3_dble *u, const su3_dble *v, double *tr)
*     Returns in *tr the real part of the trace of u*v.
*
*   static void __device__ __forceinline__ prod2u3alg(const su3_dble *u, const su3_dble *v, u3_alg_dble *X)
*     Stores the traceless anti-Hermitian (u(3) algebra) part of u*v in X.
*
*   static void __device__ __forceinline__ su3xsu3dag(const su3_dble *u, su3_dble *v, su3_dble *w)
*     Computes the matrix product w = u*v^dag.
*
*   static __device__ __forceinline__ void su3dagxsu3(const su3_dble *u, su3_dble *v, su3_dble *w)
*     Computes the matrix product w = u^dag*v.
*
*
*******************************************************************************/

#include "su3.h"

static __device__ __forceinline__ void su3xsu3vec(const su3_dble *u, const su3_vector_dble *psi, su3_vector_dble *chi) {
    _su3_multiply(*chi, *u, *psi);
}

static __device__ __forceinline__ void su3dagxsu3vec(const su3_dble *u, const su3_vector_dble *psi, su3_vector_dble *chi) {
    _su3_inverse_multiply(*chi, *u, *psi);
}

static __device__ __forceinline__ void su3dagxsu3dag(const su3_dble *u, const su3_dble *v, su3_dble *w) {
    su3_vector_dble psi, chi;

    psi.c1.re = (*v).c11.re;
    psi.c1.im = -(*v).c11.im;
    psi.c2.re = (*v).c12.re;
    psi.c2.im = -(*v).c12.im;
    psi.c3.re = (*v).c13.re;
    psi.c3.im = -(*v).c13.im;
    su3dagxsu3vec(u, &psi, &chi);
    (*w).c11 = chi.c1;
    (*w).c21 = chi.c2;
    (*w).c31 = chi.c3;

    psi.c1.re = (*v).c21.re;
    psi.c1.im = -(*v).c21.im;
    psi.c2.re = (*v).c22.re;
    psi.c2.im = -(*v).c22.im;
    psi.c3.re = (*v).c23.re;
    psi.c3.im = -(*v).c23.im;
    su3dagxsu3vec(u, &psi, &chi);
    (*w).c12 = chi.c1;
    (*w).c22 = chi.c2;
    (*w).c32 = chi.c3;

    psi.c1.re = (*v).c31.re;
    psi.c1.im = -(*v).c31.im;
    psi.c2.re = (*v).c32.re;
    psi.c2.im = -(*v).c32.im;
    psi.c3.re = (*v).c33.re;
    psi.c3.im = -(*v).c33.im;
    su3dagxsu3vec(u, &psi, &chi);
    (*w).c13 = chi.c1;
    (*w).c23 = chi.c2;
    (*w).c33 = chi.c3;
}

static __device__ __forceinline__ void su3xsu3(const su3_dble *u, const su3_dble *v, su3_dble *w) {
    su3_vector_dble psi, chi;

    psi.c1 = (*v).c11;
    psi.c2 = (*v).c21;
    psi.c3 = (*v).c31;
    su3xsu3vec(u, &psi, &chi);
    (*w).c11 = chi.c1;
    (*w).c21 = chi.c2;
    (*w).c31 = chi.c3;

    psi.c1 = (*v).c12;
    psi.c2 = (*v).c22;
    psi.c3 = (*v).c32;
    su3xsu3vec(u, &psi, &chi);
    (*w).c12 = chi.c1;
    (*w).c22 = chi.c2;
    (*w).c32 = chi.c3;

    psi.c1 = (*v).c13;
    psi.c2 = (*v).c23;
    psi.c3 = (*v).c33;
    su3xsu3vec(u, &psi, &chi);
    (*w).c13 = chi.c1;
    (*w).c23 = chi.c2;
    (*w).c33 = chi.c3;
}

static __device__ __forceinline__ void cm3x3_retr(const su3_dble *u, const su3_dble *v, double *tr) {
    double r;

    r = (*u).c11.re * (*v).c11.re - (*u).c11.im * (*v).c11.im;
    r += (*u).c12.re * (*v).c21.re - (*u).c12.im * (*v).c21.im;
    r += (*u).c13.re * (*v).c31.re - (*u).c13.im * (*v).c31.im;

    r += (*u).c21.re * (*v).c12.re - (*u).c21.im * (*v).c12.im;
    r += (*u).c22.re * (*v).c22.re - (*u).c22.im * (*v).c22.im;
    r += (*u).c23.re * (*v).c32.re - (*u).c23.im * (*v).c32.im;

    r += (*u).c31.re * (*v).c13.re - (*u).c31.im * (*v).c13.im;
    r += (*u).c32.re * (*v).c23.re - (*u).c32.im * (*v).c23.im;
    r += (*u).c33.re * (*v).c33.re - (*u).c33.im * (*v).c33.im;

    (*tr) = r;
}

static void __device__ __forceinline__ prod2u3alg(const su3_dble *u, const su3_dble *v, u3_alg_dble *X) {
    su3_vector_dble psi, chi;

    psi.c1 = (*v).c11;
    psi.c2 = (*v).c21;
    psi.c3 = (*v).c31;
    su3xsu3vec(u, &psi, &chi);
    (*X).c1 = chi.c1.im + chi.c1.im;
    (*X).c4 = -chi.c2.re;
    (*X).c5 = chi.c2.im;
    (*X).c6 = -chi.c3.re;
    (*X).c7 = chi.c3.im;

    psi.c1 = (*v).c12;
    psi.c2 = (*v).c22;
    psi.c3 = (*v).c32;
    su3xsu3vec(u, &psi, &chi);
    (*X).c4 += chi.c1.re;
    (*X).c5 += chi.c1.im;
    (*X).c2 = chi.c2.im + chi.c2.im;
    (*X).c8 = -chi.c3.re;
    (*X).c9 = chi.c3.im;

    psi.c1 = (*v).c13;
    psi.c2 = (*v).c23;
    psi.c3 = (*v).c33;
    su3xsu3vec(u, &psi, &chi);
    (*X).c6 += chi.c1.re;
    (*X).c7 += chi.c1.im;
    (*X).c8 += chi.c2.re;
    (*X).c9 += chi.c2.im;
    (*X).c3 = chi.c3.im + chi.c3.im;
}

static void __device__ __forceinline__ su3xsu3dag(const su3_dble *u, su3_dble *v, su3_dble *w) {
    su3_vector_dble psi, chi;

    psi.c1.re = (*v).c11.re;
    psi.c1.im = -(*v).c11.im;
    psi.c2.re = (*v).c12.re;
    psi.c2.im = -(*v).c12.im;
    psi.c3.re = (*v).c13.re;
    psi.c3.im = -(*v).c13.im;
    su3xsu3vec(u, &psi, &chi);
    (*w).c11 = chi.c1;
    (*w).c21 = chi.c2;
    (*w).c31 = chi.c3;

    psi.c1.re = (*v).c21.re;
    psi.c1.im = -(*v).c21.im;
    psi.c2.re = (*v).c22.re;
    psi.c2.im = -(*v).c22.im;
    psi.c3.re = (*v).c23.re;
    psi.c3.im = -(*v).c23.im;
    su3xsu3vec(u, &psi, &chi);
    (*w).c12 = chi.c1;
    (*w).c22 = chi.c2;
    (*w).c32 = chi.c3;

    psi.c1.re = (*v).c31.re;
    psi.c1.im = -(*v).c31.im;
    psi.c2.re = (*v).c32.re;
    psi.c2.im = -(*v).c32.im;
    psi.c3.re = (*v).c33.re;
    psi.c3.im = -(*v).c33.im;
    su3xsu3vec(u, &psi, &chi);
    (*w).c13 = chi.c1;
    (*w).c23 = chi.c2;
    (*w).c33 = chi.c3;
}

static __device__ __forceinline__ void su3dagxsu3(const su3_dble *u, su3_dble *v, su3_dble *w) {
    su3_vector_dble psi, chi;

    psi.c1 = (*v).c11;
    psi.c2 = (*v).c21;
    psi.c3 = (*v).c31;
    su3dagxsu3vec(u, &psi, &chi);
    (*w).c11 = chi.c1;
    (*w).c21 = chi.c2;
    (*w).c31 = chi.c3;

    psi.c1 = (*v).c12;
    psi.c2 = (*v).c22;
    psi.c3 = (*v).c32;
    su3dagxsu3vec(u, &psi, &chi);
    (*w).c12 = chi.c1;
    (*w).c22 = chi.c2;
    (*w).c32 = chi.c3;

    psi.c1 = (*v).c13;
    psi.c2 = (*v).c23;
    psi.c3 = (*v).c33;
    su3dagxsu3vec(u, &psi, &chi);
    (*w).c13 = chi.c1;
    (*w).c23 = chi.c2;
    (*w).c33 = chi.c3;
}
