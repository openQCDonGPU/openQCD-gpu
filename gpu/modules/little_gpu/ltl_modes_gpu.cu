
/*******************************************************************************
*
* File ltl_modes_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Computation of the little modes.
*
*   int set_ltl_modes_gpu(void)
*     Computes the little modes, the little-little Dirac operator and its
*     inverse, assuming the eo-preconditioned double-precision little Dirac
*     operator is up-to-date. The program returns 0 if the inversion was
*     safe and 1 if not.
*
*   void dfl_Lvd_gpu(complex_dble *vd)
*     Replaces vd by P_L*vd=vd-A*P0*M*P0*vd.
*
*   void dfl_LRvd_gpu(complex_dble *vd,complex_dble *wd)
*     Sets wd to P0*M*P0*vd and replaces vd by P_L*vd.
*
*   void dfl_RLvd_gpu(complex_dble *vd,complex_dble *wd)
*     Replaces vd by vd-P0*M*P0*wd and wd by P_L*wd.
*
*   void dfl_Lv_gpu(complex *v)
*     Replaces v by P_L*v.
*
* static void vprodN_gpu(int vol, int nvec, complex *r, complex *w, complex_dble *k)
*     Interface function, uses vprodN_kernel_l to evaluate nvec the scalar
*     products between r and w where w is assumed to be a contigous array of vectors.
*     The result is stored in the first nvec elements of k
*
* static void vprodN_dble_gpu(int vol, int nvec, complex_dble *r, complex_dble *, complex_dble *k) {
*     Interface function, uses vprodN_kernel_l to evaluate nvec the scalar
*     products between r and w where w is assumed to be a contigous array of vectors.
*     The result is stored in the first nvec elements of k
*
* static void sum_vdprod(int n, complex_dble *z, complex_dble *w)
*     MPI CPU sum reduction across the processes of the vector z of size n, the result is stored in the n vector w
*
* static void sum_vdprod_gpu(int n, complex_dble *s)
*     MPI GPU sum reduction across the processes of the vector s of size n, the result is stored inplace
*
* static void vs2vds_gpu(void)
*     Orthonormalize a set of complex vector fields stored in the array vs (from vflds_gpu()), and stores the result in vds (vdflds_gpu()).
*     It uses a modified Lanczos-type/Graham-Schimdt type orthogonalization.
*
* static void alloc_matrices(void)
*     Allocates the storage matricies needed for the little modes evaluation.
*
* static void vds2Avds_gpu(void)
*     Applies the operator Awhat_dble_gpu to each vector in the vds set, storing the results back into vds and into the auxiliary array vs.
*
* static int set_Ads(void)
*     Constructs the matrix representation of little operator in the orthonormal basis stored in vds[].
*     The matrix elements are stored in the global array B/B_gpu storage matrix, while the inverse is evaluated on the CPU and stored in Ads/Ads_gpu
*
* static void mulcN_gpu(int vol, int nvec, complex *r, complex *s, complex_dble *c)
*      Evaluates r -= c[i] * s[i] where r is a vector of size vol and s is assumed to be a contigous array of nvec vectors.
*
* static __global__ void Amul(complex_dble *a, complex_dble *b, complex_dble *c)
*      Kernel, evaluates the matrix (a) vector (b) multiplication and stores the result in c.
*
*
* For a description of the little Dirac operator and the associated data
* structures see README.Aw. As usual, Ns denotes the number of deflation
* modes in each block of the DFL_BLOCKS grid.
*
* In the description of the programs dfl_{Lvd,LRvd,RLvd,Lv}(), A denotes
* the eo-preconditioned little Dirac operator, P0 the orthogonal projector
* to the little modes and M the inverse of the little-little Dirac operator.
* All these programs only act on the field components associated with the
* even blocks.
*
* The inversion of a double-precision complex matrix is considered to be
* safe if and only if its Frobenius condition number is less than 10^6.
* The program set_ltl_modes() requires a workspace of 2 double-precision
* complex vector fields (see utils/wspace.c).
*
* The programs ltl_matrix() and dfl_{Lvd,LRvd,RLvd,Lv}() assume that the
* little modes are up-to-date.
*
* All programs in this module except for ltl_matrix() are assumed to be
* called by the OpenMP master thread on all MPI processes simultaneously.
*
* The program ltl_matrix() is thread-safe.
*
*
*******************************************************************************/

#define LTL_MODES_C_GPU

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
extern "C" {
#include "su3.h"
#include "flags.h"
#include "utils.h"
#include "vflds.h"
#include "linalg.h"
#include "little.h"
#include "global.h"
}
#include "vfields_gpu.h"
#include "valg_dble_gpu.cuh"
#include "dfl_gpu.h"
#include "gpu.h"
#include "sums_gpu.h"
#include "linalg_gpu.h"
#include "utils_gpu.h"
#include "Awhat_dble_gpu.h"
#include "nthread_gpu.h"

#define MAX_FROBENIUS 1.0e6

static complex_dble *Ads = nullptr, *B, *C, **vds;
static complex_dble *Ads_gpu = nullptr, *B_gpu, *C_gpu;
static complex **vs;

static cmat_wsp_t *cwsp;

static void vprodN_gpu(int vol, int nvec, complex *r, complex *w, complex_dble *k) {
    vprojN_gpu(vol, nvec, (long)DFLVOLUME * Ns_GPU, w, r, k);
}

static void vprodN_dble_gpu(int vol, int nvec, complex_dble *r, complex_dble *w, complex_dble *k) {
    if (vol < NTHREAD_GPU) {
        vprodN_kernel_l<complex_dble, DFLVOLUME, Ns_GPU><<<nvec, vol>>>(vol, nvec, r, w, k);
    } else {
        vprodN_kernel_l<complex_dble, DFLVOLUME, Ns_GPU><<<nvec, NTHREAD_GPU>>>(vol, nvec, r, w, k);
    }
}

static void alloc_matrices(void) {
    cudaError err;
    vs = vflds_gpu();
    vds = vdflds_gpu();
    Ads = (complex_dble *)amalloc(3 * Ns_GPU * Ns_GPU * sizeof(*Ads), 5);
    err = cudaMalloc(&Ads_gpu, 3 * Ns_GPU * Ns_GPU * sizeof(complex_dble));
    error_check(err);
    cwsp = alloc_cmat_wsp(Ns_GPU);

    error_gpu((Ads == nullptr) || (cwsp == nullptr), 1, "alloc_matrices [ltl_modes_gpu.c]", "Unable to allocate matrices");

    B = Ads + Ns_GPU * Ns_GPU;
    C = Ads + 2 * Ns_GPU * Ns_GPU;
    B_gpu = Ads_gpu + Ns_GPU * Ns_GPU;
    C_gpu = Ads_gpu + 2 * Ns_GPU * Ns_GPU;
}

static void sum_vdprod(int n, complex_dble *z, complex_dble *w) {
    int l;

    if (NPROC > 1) { global_dsum((double *)(z), 2 * n); }

    for (l = 0; l < n; l++) {
        w[l] = z[l];
    }
}

static void sum_vdprod_gpu(int n, complex_dble *s) {
    if (NPROC > 1) { global_dsum_gpu((double *)s, 2 * n); }
}

static void vs2vds_gpu(void) {
    int l, j, ifail;
    double r, s;

    ifail = 0;
    r = 0.0;
    cudaMemset(vds[0], 0, DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(**vds));

    assign_v2vd_gpu(DFLVOLUME * Ns_GPU / 2, dfl_eo_vec(vs, Ns_GPU, 0), dfl_eo_vec(vds, 0, 0));

    s = vnorm_square_dble_gpu(DFLVOLUME * Ns_GPU / 2, 1, dfl_eo_vec(vds, 0, 0));

    r = sqrt(s);

    if (r == 0.0) {
        ifail = 1;
    } else {
        r = 1.0 / r;
    }

    for (l = 1; l < Ns_GPU; l++) {
        assign_v2vd_gpu(DFLVOLUME * Ns_GPU / 2, dfl_eo_vec(vs, Ns_GPU + l, 0), dfl_eo_vec(vds, l, 0));

        vscale_dble_gpu(DFLVOLUME * Ns_GPU / 2, r, dfl_eo_vec(vds, l - 1, 0));

        vprodN_dble_gpu(DFLVOLUME * Ns_GPU / 2, l, dfl_eo_vec(vds, l, 0), dfl_eo_vec(vds, 0, 0), B_gpu);

        cudaMemcpy(B, B_gpu, l * sizeof(complex_dble), cudaMemcpyDeviceToHost);

        for (j = 0; j < l; j++) {
            B[j].re *= -1.0;
            B[j].im *= -1.0;
        }

        sum_vdprod(l, B, C);

        r = 0.0;

        for (j = 0; j < l; j++) {
            mulc_vadd_dble_gpu(DFLVOLUME * Ns_GPU / 2, dfl_eo_vec(vds, l, 0), dfl_eo_vec(vds, j, 0), C[j]);
        }

        s = vnorm_square_dble_gpu(DFLVOLUME * Ns_GPU / 2, 1, dfl_eo_vec(vds, l, 0));

        r = sqrt(s);
        if (r == 0.0) {
            ifail = 2;
        } else {
            r = 1.0 / r;
        }
    }

    vscale_dble_gpu(DFLVOLUME * Ns_GPU / 2, r, dfl_eo_vec(vds, Ns_GPU - 1, 0));

    error_root(ifail, 1, "vs2vs_gpu [ltl_modes_gpu.c]", "Degenerate basis vector fields %d", ifail);
}

static void vds2Avds_gpu(void) {
    int l;
    complex_dble **wvd;

    wvd = reserve_wvd_gpu(2);
    assign_vd2vd_gpu(DFLVOLUME * Ns_GPU / 2, dfl_eo_vec(vds, 0, 0), dfl_eo_vec(wvd, 0, 0));

    for (l = 0; l < Ns_GPU; l++) {
        Awhat_dble_gpu(wvd[0], wvd[1]);

        if (l > 0) { assign_vd2v_gpu(DFLVOLUME * Ns_GPU, vds[l - 1], vs[l - 1]); }

        assign_vd2vd_gpu(DFLVOLUME * Ns_GPU / 2, dfl_eo_vec(wvd, 1, 0), dfl_eo_vec(vds, l, 1));

        if (l < (Ns_GPU - 1)) { assign_vd2vd_gpu(DFLVOLUME * Ns_GPU / 2, dfl_eo_vec(vds, l + 1, 0), dfl_eo_vec(wvd, 0, 0)); }
    }

    assign_vd2v_gpu(DFLVOLUME * Ns_GPU, vds[Ns_GPU - 1], vs[Ns_GPU - 1]);

    release_wvd_gpu();
}

static int set_Ads(void) {
    int l, j;
    int ifail;
    double cn;

    set_vd2zero(Ns_GPU * Ns_GPU, 0, B);

    for (l = 0; l < Ns_GPU; l++) {
        vprodN_dble_gpu(DFLVOLUME * Ns_GPU / 2, Ns_GPU, dfl_eo_vec(vds, l, 0), dfl_eo_vec(vds, 0, 1), B_gpu + Ns_GPU * l);
    }

    cudaMemcpy(B, B_gpu, Ns_GPU * Ns_GPU * sizeof(complex_dble), cudaMemcpyDeviceToHost);

    for (l = 0; l < Ns_GPU; l++) {
        for (j = 0; j < Ns_GPU; j++) {
            B[Ns_GPU * l + j].im = -B[Ns_GPU * l + j].im;
        }
    }

    sum_vdprod(Ns_GPU * Ns_GPU, B, C);
    ifail = cmat_inv_dble(Ns_GPU, C, cwsp, Ads, &cn);
    cudaMemcpy(Ads_gpu, Ads, Ns_GPU * Ns_GPU * sizeof(complex_dble), cudaMemcpyHostToDevice);
    ifail |= (cn > MAX_FROBENIUS);

    return ifail;
}

int set_ltl_modes_gpu(void) {
    int ifail = 0;
    if (Ads == nullptr) { alloc_matrices(); }
    vs2vds_gpu();

    vds2Avds_gpu();

    ifail = set_Ads();

    return ifail;
}

complex_dble *ltl_matrix_gpu(void) {
    return Ads;
}

void dfl_Lvd_gpu(complex_dble *vd) {
    int l;

    if (Ads == nullptr) { alloc_matrices(); }

    vprodN_dble_gpu(DFLVOLUME * Ns_GPU / 2, Ns_GPU, vd, dfl_eo_vec(vds, 0, 0), B_gpu);

    cudaMemcpy(B, B_gpu, Ns_GPU * sizeof(complex_dble), cudaMemcpyDeviceToHost);

    for (l = 0; l < Ns_GPU; l++) {
        B[l].re = -B[l].re;
        B[l].im = -B[l].im;
    }

    sum_vdprod(Ns_GPU, B, C);
    cmat_vec_dble(Ns_GPU, Ads, C, B);

    for (l = 0; l < Ns_GPU; l++) {
        mulc_vadd_dble_gpu(DFLVOLUME * Ns_GPU / 2, vd, dfl_eo_vec(vds, l, 1), B[l]);
    }
}

void dfl_LRvd_gpu(complex_dble *vd, complex_dble *wd) {
    int l;
    complex_dble z;

    if (Ads == nullptr) { alloc_matrices(); }

    vprodN_dble_gpu(DFLVOLUME * Ns_GPU / 2, Ns_GPU, vd, dfl_eo_vec(vds, 0, 0), B_gpu);

    cudaMemcpy(B, B_gpu, Ns_GPU * sizeof(complex_dble), cudaMemcpyDeviceToHost);

    sum_vdprod(Ns_GPU, B, C);
    cmat_vec_dble(Ns_GPU, Ads, C, B);

    set_vd2zero_gpu(DFLVOLUME * Ns_GPU / 2, wd);

    for (l = 0; l < Ns_GPU; l++) {
        z.re = B[l].re;
        z.im = B[l].im;
        mulc_vadd_dble_gpu(DFLVOLUME * Ns_GPU / 2, wd, dfl_eo_vec(vds, l, 0), z);

        z.re = -z.re;
        z.im = -z.im;
        mulc_vadd_dble_gpu(DFLVOLUME * Ns_GPU / 2, vd, dfl_eo_vec(vds, l, 1), z);
    }
}

void dfl_RLvd_gpu(complex_dble *vd, complex_dble *wd) {
    int l;

    if (Ads == nullptr) { alloc_matrices(); }

    vprodN_dble_gpu(DFLVOLUME * Ns_GPU / 2, Ns_GPU, wd, vds[0], B_gpu);

    cudaMemcpy(B, B_gpu, Ns_GPU * sizeof(complex_dble), cudaMemcpyDeviceToHost);

    for (l = 0; l < Ns_GPU; l++) {
        B[l].re = -B[l].re;
        B[l].im = -B[l].im;
    }

    sum_vdprod(Ns_GPU, B, C);
    cmat_vec_dble(Ns_GPU, Ads, C, B);

    for (l = 0; l < Ns_GPU; l++) {
        mulc_vadd_dble_gpu(DFLVOLUME * Ns_GPU / 2, wd, dfl_eo_vec(vds, l, 1), B[l]);
        mulc_vadd_dble_gpu(DFLVOLUME * Ns_GPU / 2, vd, dfl_eo_vec(vds, l, 0), B[l]);
    }
}

static void mulcN_gpu(int vol, int nvec, complex *r, complex *s, complex_dble *coeff) {
    mulcN_kernel_gpu_minus<DFLVOLUME, Ns_GPU><<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, nvec, r, s, coeff);
}

static __global__ void Amul(complex_dble *a, complex_dble *b, complex_dble *c) {
    complex_dble w = { 0.0, 0.0 };
    int k = threadIdx.x;
    a += k * Ns_GPU;
    for (int l = 0; l < Ns_GPU; l++) {
        (w).re += ((*a).re * (*b).re - (*a).im * (*b).im);
        (w).im += ((*a).re * (*b).im + (*a).im * (*b).re);
        a++;
        b++;
    }
    c[k] = w;
}

void dfl_Lv_gpu(complex *v) {
    vprodN_gpu(DFLVOLUME * Ns_GPU / 2, Ns_GPU, v, dfl_eo_vec(vs, 0, 0), B_gpu);

    sum_vdprod_gpu(Ns_GPU, B_gpu);

    Amul<<<1, Ns_GPU>>>(Ads_gpu, B_gpu, C_gpu);

    mulcN_gpu(DFLVOLUME * Ns_GPU / 2, Ns_GPU, v, dfl_eo_vec(vs, 0, 1), C_gpu);
}
