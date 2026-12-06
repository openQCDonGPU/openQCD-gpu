/*******************************************************************************
*
* File cmat_gpu.cuh
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Complex matrix algebra (this file contains both the templized and specialized versions complex/complex_dble).
*
*
* template <typename T1, int lvol, int N_elem> __device__ __forceinline__ static void load_cstruct_gpu(const int ix, const T1 *cm_array, T1 *cmout)
*                Coalesced load from a field cm_array for poisitions: shift + (ix,ix+lvol/2, ... ,ix+(N_elem - 1) * lvol/2)
*                into the cmout array, the shift is 0 for the first lvol/2 elements and N_elem - 1) * lvol / 2 for the remaining lvol/2
*
* template <typename T1, int lvol, int N_elem, int nthread> __device__ __forceinline__ static void load_cstruct_gpu_i(const int ix, const int ii, const T1 *cm_array, T1 *cmout)
*                Coalesced load from a field cm_array for poisitions: shift + (ix,ix+lvol/2, ... ,ix+(N_elem - 1) * lvol/2)
*                into the cmout array, the shift is 0 for the first lvol/2 elements and N_elem - 1) * lvol / 2 for the remaining lvol/2.
*                Staggered access for nthread  concurrent acces indentified by the ii index.
*
* template <typename T1, int lvol, int N_elem> __device__ __forceinline__ static void write_cstruct_gpu(const int ix, const T1 *cmin, T1 *cm_array)
*                Coalesced write from a field cm_array for poisitions: shift + (ix,ix+lvol/2, ... ,ix+(N_elem - 1) * lvol/2)
*                into the cmout array, the shift is 0 for the first lvol/2 elements and N_elem - 1) * lvol / 2 for the remaining lvol/2.
*
* template <typename T1, int lvol, int N_elem, int nthread> __device__ __forceinline__ static void write_cstruct_gpu_i(const int ix, const int ii, const T1 *cmin, T1 *cm_array)
*                Coalesced write from a field cm_array for poisitions: shift + (ix,ix+lvol/2, ... ,ix+(N_elem - 1) * lvol/2)
*                into the cmout array, the shift is 0 for the first lvol/2 elements and N_elem - 1) * lvol / 2 for the remaining lvol/2.
*                Staggered access for nthread  concurrent acces indentified by the ii index.
*
* template <typename T1, int lvol, int N_elem> __device__ __forceinline__ static void load_cmat_aos_gpu(const int ix, const T1 *cm_array, T1 *cmout)
*                Loads the N_elem contiguous array-of-structures entries at ix.
*
* template <typename T1, int lvol, int N_elem, int nthread> __device__ __forceinline__ static void load_cmat_aos_gpu_i(const int ix, const int ii, const T1 *cm_array, T1 *cmout)
*                Loads the strided subset assigned to CUDA thread ii.
*
* template <typename T1, int lvol, int N_elem> __device__ __forceinline__ static void write_cmat_aos_gpu(const int ix, const T1 *cmin, T1 *cm_array)
*                Stores N_elem contiguous array-of-structures entries at ix.
*
* template <typename T1, int N, int LDA, int nthread> __device__ __forceinline__ static void load_cmat_aos_lda_gpu_i(const int ix, const int ii, const T1 *cm_array, T1 *aws)
*                Loads matrix ix into the leading-dimension LDA workspace aws.
*
* template <typename cmplx, int LDA, int nthread> __device__ __inline__ void cmat_vec_add_assign_lda_gpu_i(const int n, const int ii, const cmplx *a, const cmplx *v, cmplx *w)
*                Adds the rows assigned to ii of the LDA-strided matrix-vector product a*v to w.
*
* template <typename cmplx, int LDA, int nthread> __device__ __inline__ void cmat_vec_sub_assign_lda_gpu_i(const int n, const int ii, const cmplx *a, const cmplx *v, cmplx *w)
*                Subtracts the rows assigned to ii of the LDA-strided matrix-vector product a*v from w.
*
* __device__ __host__ __inline__ void cmat_vec_dble_gpu(int n, complex_dble *a, complex_dble *v, complex_dble *w)
*                Computes w=a*v, where v and w are n-vectors and a an nxn matrix.
*
* template <typename cmplx> __device__ __host__ __inline__ void cmat_vec_add_assign_gpu(int n, cmplx *a, cmplx *v, cmplx *w)
*                Computes w+=a*v, where v and w are n-vectors and a an nxn matrix.
*
* template <typename cmplx, int nthread> __device__ __host__ __inline__ void cmat_vec_add_assign_gpu_i(const int n, const int ii, const cmplx *a, const cmplx *v, cmplx *w)
*                Computes w+=a*v, where v and w are n-vectors and a an nxn matrix.
*                Staggered access for nthread  concurrent acces indentified by the ii index.
*
* template <typename cmplx> __device__ __host__ __inline__ void cmat_vec_sub_assign_gpu(int n, cmplx *a, cmplx *v, cmplx *w)
*                Computes w-=a*v, where v and w are n-vectors and a an nxn matrix.
*
* template <typename cmplx, int nthread> __device__ __host__ __inline__ void cmat_vec_sub_assign_gpu_i(int n, int ii, cmplx *a, cmplx *v, cmplx *w)
*                Computes w-=a*v, where v and w are n-vectors and a an nxn matrix.
*                Staggered access for nthread  concurrent acces indentified by the ii index.
*
* __device__ __host__ __inline__ void cmat_add_dble_gpu(int n, complex_dble *a, complex_dble *b, complex_dble *c)
*                Computes the sum c=a+b of two nxn matrices a and b.
*
* __device__ __host__ __inline__ void cmat_sub_dble_gpu(int n, complex_dble *a, complex_dble *b, complex_dble *c)
*                Computes the sum c=a-b of two nxn matrices a and b.
*
* __device__ __host__ __inline__ static void cmat_transpose(int n, complex_dble *a)
*                Transposes the matrix a in place.
*
* __device__ __host__ __inline__ void cmat_mul_dble_gpu(int n, complex_dble *a, complex_dble *b, complex_dble *c)
*                Computes the product c=a*b of two nxn matrices a and b.
*
* __device__ __host__ __inline__ void cmat_dag_dble_gpu(int n, complex_dble *a, complex_dble *b)
*                Computes the dagger b=a^+ of a nxn matrix a.
*
* __device__ __inline__ static int fwd_house_dble_gpu(int n, complex_dble *a, complex_dble *dsv, double *rsv, complex_dble *b, double *fnsq)
*                Performs a complex-valued Householder QR decomposition step: constructs a sequence of Householder reflectors.
*                with a a input nxn matrix, dsv the diagonal scalars for Householder reflectors, rsv scalar factors of Householder reflectors and fnsq the frobenius norm
*
* __device__ __inline__ static void solv_sys_dble_gpu(int n, complex_dble *dsv, complex_dble *b)
*               Solve perform a backward substitution operation.
*               It works in-place on the complex nxn matrix b, and it applies transformation coefficients from dsv.
*
* __device__ __inline__ static void bck_house_dble_gpu(int n, complex_dble *dsv, double *rsv, complex_dble *b)
*               Applies the Householder reflectors from previously computed data in a Householder QR decomposition of a complex matrix.
*               b is anxn storing the compact Householder vectors, it will be overwritten, dsv reflector vectors, rsv scalar factors of Householder reflectors and fnsq the frobenius norm
*
*
* __device__ __inline__ int cmat_inv_dble_gpu(int n, complex_dble *a, complex_dble *dsv, double *rsv, complex_dble *b, double *k)
*               Computes the inverse b of the nxn matrix a, using Householder
*               reflections. The Frobenius condition number k of a is also computed.
*               A non-zero return value indicates that the program failed because
*               the matrix a was found be singular within rounding errors. It is up
*               to the user to ensure that the size (*cwsp).nmx of the workspace
*               is greater or equal to n.
* Complex nxn matrices with matrix elements A_{ij} are represented by linear
* arrays a of complex numbers such that
*
*   A_{ij} = a[i*n+j]
*
* where i,j=0,1,..,n-1. It is assumed that the complex arrays, on which
* the programs act, do not overlap in memory (the results are otherwise
* unpredictable).
*
* The inverse of a given matrix computed by cmat_inv_dble_gpu() may suffer
* from significance losses on the order of its condition number.
*
*
*******************************************************************************/
#ifndef CMATRIX_GPU_HU

#define CMATRIX_GPU_HU

#include "gpu.h"
#include "global.h"
#define NTHREADS_GPU 32
#define MAX_FROBENIUS 1.0e6

template <typename T1, int lvol, int N_elem>
__device__ __forceinline__ static void load_cstruct_gpu(const int ix, const T1 *cm_array, T1 *cmout) {
    int iy;
    if (ix < lvol / 2) {
        iy = ix;
    } else {
        iy = ix + (N_elem - 1) * lvol / 2;
    }

#pragma unroll
    for (int i = 0; i < N_elem; i++) {
        cmout[i] = cm_array[i * lvol / 2 + iy];
    }
}

template <typename T1, int lvol, int N_elem, int nthread>
__device__ __forceinline__ static void load_cstruct_gpu_i(const int ix, const int ii, const T1 *cm_array, T1 *cmout) {
    int iy;
    if (ix < lvol / 2) {
        iy = ix;
    } else {
        iy = ix + (N_elem - 1) * lvol / 2;
    }

#pragma unroll
    for (int i = ii; i < N_elem; i += nthread) {
        cmout[i] = cm_array[i * lvol / 2 + iy];
    }
}

template <typename T1, int lvol, int N_elem>
__device__ __forceinline__ static void write_cstruct_gpu(const int ix, const T1 *cmin, T1 *cm_array) {
    int iy;
    if (ix < lvol / 2) {
        iy = ix;
    } else {
        iy = ix + (N_elem - 1) * lvol / 2;
    }

#pragma unroll
    for (int i = 0; i < N_elem; i++) {
        cm_array[i * lvol / 2 + iy] = cmin[i];
    }
}

template <typename T1, int lvol, int N_elem, int nthread>
__device__ __forceinline__ static void write_cstruct_gpu_i(const int ix, const int ii, const T1 *cmin, T1 *cm_array) {
    int iy;
    if (ix < lvol / 2) {
        iy = ix;
    } else {
        iy = ix + (N_elem - 1) * lvol / 2;
    }

#pragma unroll
    for (int i = ii; i < N_elem; i += nthread) {
        cm_array[i * lvol / 2 + iy] = cmin[i];
    }
}

template <typename T1, int lvol, int N_elem>
__device__ __forceinline__ static void load_cmat_aos_gpu(const int ix, const T1 *cm_array, T1 *cmout) {
    const int base = ix * N_elem;
#pragma unroll
    for (int i = 0; i < N_elem; i++) {
        cmout[i] = cm_array[base + i];
    }
}

template <typename T1, int lvol, int N_elem, int nthread>
__device__ __forceinline__ static void load_cmat_aos_gpu_i(const int ix, const int ii, const T1 *cm_array, T1 *cmout) {
    const int base = ix * N_elem;
#pragma unroll
    for (int i = ii; i < N_elem; i += nthread) {
        cmout[i] = cm_array[base + i];
    }
}

template <typename T1, int lvol, int N_elem>
__device__ __forceinline__ static void write_cmat_aos_gpu(const int ix, const T1 *cmin, T1 *cm_array) {
    const int base = ix * N_elem;
#pragma unroll
    for (int i = 0; i < N_elem; i++) {
        cm_array[base + i] = cmin[i];
    }
}

template <typename T1, int N, int LDA, int nthread>
__device__ __forceinline__ static void load_cmat_aos_lda_gpu_i(const int ix, const int ii, const T1 *cm_array, T1 *aws) {
    const int base = ix * N * N;
    for (int col = ii; col < N; col += nthread) {
#pragma unroll
        for (int row = 0; row < N; row++) {
            aws[row * LDA + col] = cm_array[base + row * N + col];
        }
    }
}

template <typename cmplx, int LDA, int nthread>
__device__ __inline__ void cmat_vec_add_assign_lda_gpu_i(const int n, const int ii, const cmplx *a, const cmplx *v, cmplx *w) {
    for (int row = ii; row < n; row += nthread) {
        const cmplx *aa = a + row * LDA;
        cmplx *ww = w + row;
        for (int j = 0; j < n; j++) {
            ww->re += aa[j].re * v[j].re - aa[j].im * v[j].im;
            ww->im += aa[j].re * v[j].im + aa[j].im * v[j].re;
        }
    }
}

template <typename cmplx, int LDA, int nthread>
__device__ __inline__ void cmat_vec_sub_assign_lda_gpu_i(const int n, const int ii, const cmplx *a, const cmplx *v, cmplx *w) {
    for (int row = ii; row < n; row += nthread) {
        const cmplx *aa = a + row * LDA;
        cmplx *ww = w + row;
        for (int j = 0; j < n; j++) {
            ww->re -= aa[j].re * v[j].re - aa[j].im * v[j].im;
            ww->im -= aa[j].re * v[j].im + aa[j].im * v[j].re;
        }
    }
}

__device__ __host__ __inline__ void cmat_vec_dble_gpu(int n, complex_dble *a, complex_dble *v, complex_dble *w) {
    complex_dble *vv, *vm, *wm;

    vm = v + n;
    wm = w + n;

    for (; w < wm; w++) {
        (*w).re = 0.0;
        (*w).im = 0.0;

        for (vv = v; vv < vm; vv++) {
            (*w).re += ((*a).re * (*vv).re - (*a).im * (*vv).im);
            (*w).im += ((*a).re * (*vv).im + (*a).im * (*vv).re);
            a += 1;
        }
    }
}

template <typename cmplx> __device__ __host__ __inline__ void cmat_vec_add_assign_gpu(int n, cmplx *a, cmplx *v, cmplx *w) {
    cmplx *vv, *vm, *wm;

    vm = v + n;
    wm = w + n;

    for (; w < wm; w++) {
        for (vv = v; vv < vm; vv++) {
            (*w).re += ((*a).re * (*vv).re - (*a).im * (*vv).im);
            (*w).im += ((*a).re * (*vv).im + (*a).im * (*vv).re);
            a += 1;
        }
    }
}

template <typename cmplx, int nthread>
__device__ __host__ __inline__ void cmat_vec_add_assign_gpu_i(const int n, const int ii, const cmplx *__restrict__ a,
                                                              const cmplx *__restrict__ v, cmplx *__restrict__ w) {
    const cmplx *vv, *vm;
    cmplx *wm;

    vm = v + n;
    wm = w + n;
    w += ii;
    a += n * ii;

    for (; w < wm; w += nthread) {
        for (vv = v; vv < vm; ++vv) {
            w->re += (a->re * vv->re - a->im * vv->im);
            w->im += (a->re * vv->im + a->im * vv->re);
            ++a;
        }
    }
}

template <typename cmplx> __device__ __host__ __inline__ void cmat_vec_sub_assign_gpu(int n, cmplx *a, cmplx *v, cmplx *w) {
    cmplx *vv, *vm, *wm;

    vm = v + n;
    wm = w + n;

    for (; w < wm; w++) {
        for (vv = v; vv < vm; vv++) {
            (*w).re -= ((*a).re * (*vv).re - (*a).im * (*vv).im);
            (*w).im -= ((*a).re * (*vv).im + (*a).im * (*vv).re);
            a += 1;
        }
    }
}

template <typename cmplx, int nthread>
__device__ __host__ __inline__ void cmat_vec_sub_assign_gpu_i(int n, int ii, cmplx *a, cmplx *v, cmplx *w) {
    cmplx *vv, *vm, *wm;

    vm = v + n;
    wm = w + n;
    w += ii;
    a += n * ii;

    for (; w < wm; w += nthread) {
        for (vv = v; vv < vm; vv++) {
            (*w).re -= ((*a).re * (*vv).re - (*a).im * (*vv).im);
            (*w).im -= ((*a).re * (*vv).im + (*a).im * (*vv).re);
            a += 1;
        }
    }
}

__device__ __host__ __inline__ void cmat_add_dble_gpu(int n, complex_dble *a, complex_dble *b, complex_dble *c) {
    complex_dble *am;

    am = a + n * n;

    for (; a < am; a++) {
        (*c).re = (*a).re + (*b).re;
        (*c).im = (*a).im + (*b).im;
        b += 1;
        c += 1;
    }
}

__device__ __host__ __inline__ void cmat_sub_dble_gpu(int n, complex_dble *a, complex_dble *b, complex_dble *c) {
    complex_dble *am;

    am = a + n * n;

    for (; a < am; a++) {
        (*c).re = (*a).re - (*b).re;
        (*c).im = (*a).im - (*b).im;
        b += 1;
        c += 1;
    }
}

__device__ __host__ __inline__ static void cmat_transpose(int n, complex_dble *a) {
    int i, j;
    complex_dble z;

    for (i = 1; i < n; i++) {
        for (j = 0; j < i; j++) {
            z = a[n * i + j];
            a[n * i + j] = a[n * j + i];
            a[n * j + i] = z;
        }
    }
}

__device__ __host__ __inline__ void cmat_mul_dble_gpu(int n, complex_dble *a, complex_dble *b, complex_dble *c) {
    for (int i = 0; i < n; ++i) {
        const complex_dble *ai = a + i * n;
        complex_dble *ci = c + i * n;

        for (int j = 0; j < n; ++j) {
            double re = 0.0;
            double im = 0.0;

#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int k = 0; k < n; ++k) {
                const complex_dble aik = ai[k];
                const complex_dble bkj = b[k * n + j];

                re += (aik.re * bkj.re - aik.im * bkj.im);
                im += (aik.re * bkj.im + aik.im * bkj.re);
            }

            ci[j].re = re;
            ci[j].im = im;
        }
    }
}

__device__ __host__ __inline__ void cmat_dag_dble_gpu(int n, complex_dble *a, complex_dble *b) {
    complex_dble *bb, *am, *bbm;

    am = a + n * n;
    bbm = b + n * n;

    for (; a < am;) {
        for (bb = b; bb < bbm; bb += n) {
            (*bb).re = (*a).re;
            (*bb).im = -(*a).im;
            a += 1;
        }

        b += 1;
    }
}

__device__ __forceinline__ static int fwd_house_dble_gpu(int n, complex_dble *a, complex_dble *dsv, double *rsv,
                                                         complex_dble *b, double *fnsq) {
    int i, j, k;
    double eps, r1, r2, r3;
    complex_dble z, *bb, *bm, *bk, *bj;

    *fnsq = 0.0;
    bm = b + n * n;

    for (bb = b; bb < bm; bb++) {
        (*bb).re = (*a).re;
        (*bb).im = (*a).im;
        *fnsq += ((*a).re * (*a).re + (*a).im * (*a).im);
        a += 1;
    }

    eps = (double)(n)*DBL_EPSILON * (*fnsq);
    if (eps == 0.0) { return 2; }

    for (k = 0; k < (n - 1); k++) {
        r1 = b[n * k + k].re * b[n * k + k].re + b[n * k + k].im * b[n * k + k].im;
        r2 = sqrt(r1);

        for (j = (k + 1); j < n; j++) {
            r1 += (b[n * j + k].re * b[n * j + k].re + b[n * j + k].im * b[n * j + k].im);
        }

        if (r1 >= eps) {
            r1 = sqrt(r1);
        } else {
            return 3;
        }

        if (r2 >= (DBL_EPSILON * r1)) {
            r3 = 1.0 / r2;
            z.re = r3 * b[n * k + k].re;
            z.im = r3 * b[n * k + k].im;
        } else {
            z.re = 1.0;
            z.im = 0.0;
        }

        b[n * k + k].re += r1 * z.re;
        b[n * k + k].im += r1 * z.im;

        r3 = 1.0 / (r1 * (r1 + r2));
        rsv[k] = r3;
        dsv[k].re = -(r1 + r2) * r3 * z.re;
        dsv[k].im = (r1 + r2) * r3 * z.im;

        for (j = (k + 1); j < n; j++) {
            z.re = 0.0;
            z.im = 0.0;
            bk = b + n * k + k;
            bj = b + n * k + j;

            for (i = k; i < n; i++) {
                z.re += (*bk).re * (*bj).re + (*bk).im * (*bj).im;
                z.im += (*bk).re * (*bj).im - (*bk).im * (*bj).re;
                bk += n;
                bj += n;
            }

            z.re *= r3;
            z.im *= r3;
            bk = b + n * k + k;
            bj = b + n * k + j;

            for (i = k; i < n; i++) {
                (*bj).re -= (z.re * (*bk).re - z.im * (*bk).im);
                (*bj).im -= (z.re * (*bk).im + z.im * (*bk).re);
                bk += n;
                bj += n;
            }
        }
    }

    bb = bm - 1;
    r1 = (*bb).re * (*bb).re + (*bb).im * (*bb).im;

    if (r1 >= eps) {
        r1 = 1.0 / r1;
    } else {
        return 3;
    }

    dsv[n - 1].re = r1 * (*bb).re;
    dsv[n - 1].im = -r1 * (*bb).im;

    return 0;
}

__device__ __forceinline__ static void solv_sys_dble_gpu(int n, complex_dble *dsv, complex_dble *b) {
    int i, j, k;
    complex_dble *bi, *bk, z;

    for (k = (n - 1); k > 0; k--) {
        for (i = (k - 1); i >= 0; i--) {
            bi = b + n * i + k;
            bk = b + n * k - n + k;
            z.re = (*bi).re * dsv[k].re - (*bi).im * dsv[k].im;
            z.im = (*bi).re * dsv[k].im + (*bi).im * dsv[k].re;

            for (j = (k - 1); j > i; j--) {
                bi -= 1;
                z.re += ((*bi).re * (*bk).re - (*bi).im * (*bk).im);
                z.im += ((*bi).re * (*bk).im + (*bi).im * (*bk).re);
                bk -= n;
            }

            (*bk).re = -dsv[i].re * z.re + dsv[i].im * z.im;
            (*bk).im = -dsv[i].re * z.im - dsv[i].im * z.re;
        }
    }
}

__device__ __forceinline__ static void bck_house_dble_gpu(int n, complex_dble *dsv, double *rsv, complex_dble *b) {
    int i, j, k;
    complex_dble *bi, *dj, z;

    b[n * n - 1].re = dsv[n - 1].re;
    b[n * n - 1].im = dsv[n - 1].im;

    for (k = (n - 2); k >= 0; k--) {
        z.re = dsv[k].re;
        z.im = dsv[k].im;
        dsv[k].re = b[n * k + k].re;
        dsv[k].im = b[n * k + k].im;
        b[n * k + k].re = z.re;
        b[n * k + k].im = z.im;

        for (j = (k + 1); j < n; j++) {
            dsv[j].re = b[n * j + k].re;
            dsv[j].im = b[n * j + k].im;
            b[n * j + k].re = 0.0;
            b[n * j + k].im = 0.0;
        }

        for (i = 0; i < n; i++) {
            z.re = 0.0;
            z.im = 0.0;
            bi = b + n * i + k;
            dj = dsv + k;

            for (j = k; j < n; j++) {
                z.re += ((*bi).re * (*dj).re - (*bi).im * (*dj).im);
                z.im += ((*bi).re * (*dj).im + (*bi).im * (*dj).re);
                bi += 1;
                dj += 1;
            }

            z.re *= rsv[k];
            z.im *= rsv[k];
            bi = b + n * i + k;
            dj = dsv + k;

            for (j = k; j < n; j++) {
                (*bi).re -= (z.re * (*dj).re + z.im * (*dj).im);
                (*bi).im += (z.re * (*dj).im - z.im * (*dj).re);
                bi += 1;
                dj += 1;
            }
        }
    }
}

__device__ __inline__ int cmat_inv_dble_gpu(int n, complex_dble *a, complex_dble *dsv, double *rsv, complex_dble *b,
                                            double *k) {
    int ie;
    double fnsq, fnsqi;
    complex_dble *bb, *bm;

    ie = fwd_house_dble_gpu(n, a, dsv, rsv, b, &fnsq);

    if (ie != 0) { return ie; }

    solv_sys_dble_gpu(n, dsv, b);
    bck_house_dble_gpu(n, dsv, rsv, b);

    bb = b;
    bm = bb + n * n;
    fnsqi = 0.0;

    for (; bb < bm; bb++) {
        fnsqi += ((*bb).re * (*bb).re + (*bb).im * (*bb).im);
    }

    (*k) = sqrt(fnsq * fnsqi);

    return 0;
}
#endif
