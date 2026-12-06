/*******************************************************************************
*
* File fgcr4vd_gpu.cu
*
* Copyright (C) 2007-2013, 2018, 2020, 2021 Martin Luescher
                2023-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Generic flexible GCR solver program for the double-precision little Dirac
* equation.
*
*   double fgcr4vd_gpu(int vol,void (*Dop)(complex_dble *v,complex_dble *w),
*                  void (*Mop)(complex_dble *v,complex_dble *w,complex_dble *z),
*                  complex_dble **wvd,int nkv,int nmx,double res,
*                  complex_dble *eta,complex_dble *psi,int *status)
*     Obtains an approximate solution psi of the equation Dop*psi=eta
*     for given source eta using the FGCR algorithm with an arbitrary
*     preconditioner Mop.
*
* The programs Dop() and Mop() are assumed to have the following properties:
*
*   void Dop(complex_dble *v,complex_dble *w)
*     Implementation of a (global) linear operator Dop: v->w acting on
*     double-precision complex fields. On exit v is unchanged.
*
*   void Mop(complex_dble *v,complex_dble *w,complex_dble *z)
*     Computation of an approximate inverse w~Dop^(-1)*v and of the product
*     z=Dop*w. On exit v is unchanged.
*
* Mop() is not required to be a linear operator and may involve an iterative
* procedure with a dynamical stopping criterion, for example. The computed
* field w merely defines the next search direction and can in principle be
* chosen arbitrarily.
*
* The other parameters of the program fgcr4vd_gpu() are:
*
*   vol     Length of the complex fields on which Dop() and Mop() act.
*
*   wvd     Workspace of at least 2*nkv+1 complex fields of the type on
*           which Dop() can act.
*
*   nkv     Maximal number of Krylov vectors generated before the GCR
*           algorithm is restarted (nkv>=2).
*
*   nmx     Maximal total number of Krylov vectors that may be generated.
*
*   res     Desired maximal relative residue |eta-Dop*psi|/|eta| of the
*           calculated solution.
*
*   eta     Source field (unchanged on exit).
*
*   psi     Calculated approximate solution.
*
*   status  If the program terminates normally, status reports the total
*           number of Krylov vectors that were required for the solution
*           of the Dirac equation. Otherwise status is set to -1.
*
* Independently of whether the program succeeds in solving the equation to
* the desired accuracy, the program assigns the last calculated approximate
* solution to psi and returns the norm of the residue of that field.
*
* The fields eta and psi are assumed to be such that the operators Dop()
* and Mop() can act on them.
*
* Some debugging output is printed to stdout on process 0 if the macro
* FGCR4VD_DBG is defined at compilation time.
*
* The program fgcr4vd_gpu() is assumed to be called
* on all MPI processes simultaneously.
*
*
*
*******************************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <float.h>
extern "C" {
#include "utils.h"
}
#include "linalg_gpu.h"
#include "vfields_gpu.h"
#include "linsolv_gpu.h"
#include "global.h"
#include "gpu.h"
#include "utils_gpu.h"
#include "nthread_gpu.h"
#include "valg_dble_gpu.cuh"
#include <nvtx3/nvToolsExt.h>

#define PRECISION_LIMIT (100.0 * DBL_EPSILON)

static int nkm = 0;
static double rn;
static double *rdsm0, *rdsm1, *b;
static complex_dble *rho, **phi, **chi;
static complex_dble *cdsm0, *cdsm1, *a, *c;
static complex_dble *cdsm_dev = nullptr;
#ifdef INNER_DEV_SCALARS
static double *rdsm_dev = nullptr; /* device scratch for the per-step scalar reductions */
#endif

static void alloc_arrays(int nkv) {
    cudaError_t err;

    if (nkm > 0) {
        free(a);
        free(b);
        free(cdsm0);
        cudaFree(cdsm_dev);
#ifdef INNER_DEV_SCALARS
        cudaFree(rdsm_dev);
#endif
    }

    a = (complex_dble *)malloc(nkv * (nkv + 1) * sizeof(*a));
    b = (double *)malloc(nkv * sizeof(*b));
    cdsm0 = (complex_dble *)malloc(2 * nkv * sizeof(*cdsm0));

    error_gpu((a == nullptr) || (b == nullptr) || (cdsm0 == nullptr), 1, "Alloc_arrays [fgcr4vd_gpu.cu]",
              "Unable to allocate auxiliary arrays");

    err = cudaMalloc(&cdsm_dev, nkv * sizeof(complex_dble));
    error_check(err);

#ifdef INNER_DEV_SCALARS
    err = cudaMalloc(&rdsm_dev, 3 * sizeof(double));
    error_check(err);
#endif

    c = a + nkv * nkv;
    cdsm1 = cdsm0 + nkv;
    rdsm0 = (double *)(cdsm0);
    rdsm1 = (double *)(cdsm1);
    nkm = nkv;
}

static void gcr_init(int vol, int nkv, complex_dble **wvd, complex_dble *eta, complex_dble *psi) {
    rho = wvd[0];
    phi = wvd + 1;
    chi = wvd + nkv + 1;
    rn = 0.0;

    set_vd2zero_gpu(vol, psi);
    assign_vd2vd_gpu(vol, eta, rho);
    rn = vnorm_square_dble_gpu(vol, 0, eta);

    rdsm0[0] = rn;
    global_dsum(rdsm0, 1);
    rn = sqrt(rdsm0[0]);
}

static int gcr_step(int vol, int m, int nkv, void (*Mop)(complex_dble *v, complex_dble *w, complex_dble *z)) {
    int l;
    double r;
    complex_dble z;
#ifndef INNER_DEV_SCALARS
    complex_dble w;
#endif

    nvtxRangePush("f4vd:Mop");
    (*Mop)(rho, phi[m], chi[m]);
    nvtxRangePop();

    nvtxRangePush("f4vd:ortho"); /* dots + axpys + the per-step global_dsum reductions */
    if (m > 0) {
        vprodN_kernel_l<complex_dble, DFLVOLUME, Ns_GPU><<<m, NTHREAD_GPU>>>(vol, m, chi[m], chi[0], cdsm_dev);

        cudaMemcpy(cdsm0, cdsm_dev, m * sizeof(complex_dble), cudaMemcpyDeviceToHost);

        if (NPROC > 1) {
            global_dsum((double *)(cdsm0), 2 * m);
            cudaMemcpy(cdsm_dev, cdsm0, m * sizeof(complex_dble), cudaMemcpyHostToDevice);
        }

        for (l = 0; l < m; l++) {
            a[nkv * l + m].re = cdsm0[l].re;
            a[nkv * l + m].im = cdsm0[l].im;
        }
        mulcN_kernel_gpu_minus_dble<DFLVOLUME, Ns_GPU>
            <<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, m, chi[m], chi[0], cdsm_dev);
    }

#ifdef INNER_DEV_SCALARS
    vprod_dble_gpu_dev(vol, chi[m], rho, rdsm_dev);
    vnorm_dble_gpu_dev(vol, chi[m], rdsm_dev + 2);
    cudaMemcpy(cdsm1, rdsm_dev, 3 * sizeof(double), cudaMemcpyDeviceToHost);
    cdsm1[1].re = cdsm1[1].re * cdsm1[1].re;
#else
    w = vprod_dble_gpu(vol, 0, chi[m], rho);
    cdsm1[0].re = w.re;
    cdsm1[0].im = w.im;

    w.re = vnorm_square_dble_gpu(vol, 0, chi[m]);
    cdsm1[1].re = w.re;
#endif

    global_dsum((double *)(cdsm1), 3);

    b[m] = sqrt(cdsm1[1].re);

    if (b[m] != 0.0) {
        r = 1.0 / b[m];
        c[m].re = r * cdsm1[0].re;
        c[m].im = r * cdsm1[0].im;
        rn = 0.0;

        vscale_dble_gpu(vol, r, chi[m]);

        z.re = -c[m].re;
        z.im = -c[m].im;
        mulc_vadd_dble_gpu(vol, rho, chi[m], z);

#ifdef INNER_DEV_SCALARS
        vnorm_dble_gpu_dev(vol, rho, rdsm_dev);
        cudaMemcpy(rdsm1, rdsm_dev, sizeof(double), cudaMemcpyDeviceToHost);
        rdsm1[0] = rdsm1[0] * rdsm1[0];
#else
        w.re = vnorm_square_dble_gpu(vol, 0, rho);
        rn = w.re;
        rdsm1[0] = rn;
#endif
        global_dsum(rdsm1, 1);
        rn = sqrt(rdsm1[0]);

        nvtxRangePop();
        return 0;
    } else {
        nvtxRangePop();
        return 1;
    }
}

static void update_psi(int vol, int m, int nkv, int irho, void (*Dop)(complex_dble *v, complex_dble *w), complex_dble *eta,
                       complex_dble *psi) {
    int l, j;
    double r;
    complex_dble z;

    if (b[m] == 0.0) { m -= 1; }

    for (l = m; l >= 0; l--) {
        z.re = c[l].re;
        z.im = c[l].im;

        for (j = (l + 1); j <= m; j++) {
            z.re -= (a[l * nkv + j].re * c[j].re - a[l * nkv + j].im * c[j].im);
            z.im -= (a[l * nkv + j].re * c[j].im + a[l * nkv + j].im * c[j].re);
        }

        r = 1.0 / b[l];
        c[l].re = z.re * r;
        c[l].im = z.im * r;
    }

    for (l = m; l >= 0; l--) {
        mulc_vadd_dble_gpu(vol, psi, phi[l], c[l]);
    }

    if (irho) {
        nvtxRangePush("f4vd:Dop");
        Dop(psi, rho);
        nvtxRangePop();
        rn = 0.0;

        diff_vd2vd_gpu(vol, eta, rho);
        rn = vnorm_square_dble_gpu(vol, 0, rho);

        rdsm0[0] = rn;
        global_dsum(rdsm0, 1);
        rn = sqrt(rdsm0[0]);
    }
}

double fgcr4vd_gpu(int vol, void (*Dop)(complex_dble *v, complex_dble *w),
                   void (*Mop)(complex_dble *v, complex_dble *w, complex_dble *z), complex_dble **wvd, int nkv, int nmx,
                   double res, complex_dble *eta, complex_dble *psi, int *status) {
    int n, m, is, iprms[3];
    double rn_old, tol, dprms[1];

    error_root((vol <= 0) || (nkv < 2) || (nmx < 1) || (res <= DBL_EPSILON), 1, "fgcr4vd_gpu [fgcr4vd_gpu.cu]",
               "Improper choice of vol,nkv,nmx or res");

    if (NPROC > 1) {
        iprms[0] = vol;
        iprms[1] = nkv;
        iprms[2] = nmx;
        dprms[0] = res;
        bcast_int(iprms, 3);
        bcast(dprms, 1);

        error_gpu((iprms[0] != vol) || (iprms[1] != nkv) || (iprms[2] != nmx) || (dprms[0] != res), 1,
                  "fgcr4vd_gpu [fgcr4vd_gpu.cu]", "Parameters are not global %d %d |%d  %d | %d %d  | %e %e", vol, iprms[0],
                  nkv, iprms[1], nmx, iprms[2], res, dprms[0] - res);
    }

    if (nkv > nkm) { alloc_arrays(nkv); }

    gcr_init(vol, nkv, wvd, eta, psi);

    tol = res * rn;
    n = 0;

    if (rn != 0.0) {
        while (n < nmx) {
            rn_old = rn;
            m = 0;
            is = 0;

#ifdef FGCR4VD_DBG
            message("[fgcr4vd_gpu]: New cycle, ||rho|| = %.2e\n", rn_old);
#endif

            while ((m < nkv) && (n < nmx)) {
                is = gcr_step(vol, m, nkv, Mop);
                m += 1;
                n += 1;

#ifdef FGCR4VD_DBG
                message("[fgcr4vd_gpu]: Status = %3d, k = %3d, ||rho|| = %.2e\n", n, m, rn);
                if (is == 1) { message("[fgcr4vd_gpu]: Awhat is singular\n"); }
#endif

                if ((rn <= tol) || (rn <= (PRECISION_LIMIT * rn_old)) || (is == 1)) { break; }
            }

            update_psi(vol, m - 1, nkv, (rn > tol) && (n < nmx) && (is == 0), Dop, eta, psi);

            if ((rn <= tol) || (is == 1)) { break; }
        }
    }

    if (rn <= tol) {
        status[0] = n;
    } else {
        status[0] = -1;
    }

#ifdef FGCR4VD_DBG
    message("[fgcr4vd_gpu]: All done (status = %d)\n\n", status[0]);
#endif

    return rn;
}
