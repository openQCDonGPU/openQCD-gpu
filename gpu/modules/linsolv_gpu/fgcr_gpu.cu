#define GPU
/*******************************************************************************
*
* File fgcr_gpu.cu
*
* Copyright (C) 2005, 2011, 2013, 2018 Martin Luescher
                2022-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Generic flexible GCR solver program for the lattice Dirac equation.
*
*   double fgcr_gpu(int vol,int icom,
*               void (*Dop)(spinor_field_dble *s,spinor_field_dble *r),
*               void (*Mop)(int k,spinor_field *rho,spinor_field *phi,spinor_field *chi),
*               spinor_field **ws,spinor_field_dble **wsd,int nkv,int nmx,int istop,
*               double res,spinor_field_dble *eta,spinor_field_dble *psi,int *status)
*     Solution of the Dirac equation D*psi=eta for given source eta, using
*     the preconditioned GCR algorithm.
*
* This program uses single-precision arithmetic to reduce the execution
* time, but obtains the solution with double-precision accuracy.
*
* The programs Dop() and Mop() for the operator D and the preconditioner M
* are assumed to have the following properties:
*
*   void Dop(spinor_field_dble *s,spinor_field_dble *r)
*     Application of the operator D to the Dirac field s and assignment of
*     the result to r. On exit the source field s is unchanged.
*
*   void Mop(int k,spinor_field *rho,spinor_field *phi,spinor_field *chi)
*     Approximate solution of the equation D*phi=rho in the k'th step of
*     the GCR algorithm. On exit rho is unchanged and chi=D*phi.
*
* Mop() is not required to be a linear operator and may involve an iterative
* procedure with a dynamical stopping criterion, for example. The field phi
* merely defines the next search direction and can in principle be chosen
* arbitrarily.
*
* The other parameters of the program fgcr() are:
*
*   vol     Number of spinors in the Dirac fields.
*
*   icom    Indicates whether the equation to be solved is a local
*           equation (icom=0) or a global one (icom=1). Scalar products
*           are summed over all MPI processes if icom=1, while no
*           communications are performed if icom=0.
*
*   nkv     Maximal number of Krylov vectors generated before the GCR
*           algorithm is restarted.
*
*   nmx     Maximal total number of Krylov vectors that may be generated.
*
*   istop   Stopping criterion (0: L_2 norm based, 1: uniform norm based).
*
*   res     Desired maximal relative residue of the calculated solution.
*
*   ws      Array of at least 2*nkv+1 single-precision spinor fields
*           (used as work space).
*
*   wsd     Array of at least 1 double-precision spinor field (used
*           as work space).
*
*   eta     Source field (unchanged on exit).
*
*   psi     Calculated approximate solution of the Dirac equation
*           D*psi=eta.
*
*   status  If the program terminates normally, status reports the total
*           number of Krylov vectors that were required for the solution
*           of the Dirac equation. Otherwise status is set to -1.
*
* All spinor fields must have vol elements and possibly further elements,
* as required for the programs Dop() and Mop() to work correctly when
* applied to these fields.
*
* Independently of whether the program succeeds in solving the Dirac equation
* to the desired accuracy, the program returns the norm of the residue of
* the field psi.
*
* Some debugging output is printed to stdout on process 0 if the macro
* FGCR_DBG is defined.
*
*******************************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <float.h>
#include "su3.h"
extern "C" {
#include "linsolv.h"
#include "utils.h"
}
#include "data_gpu.h"
#include "global.h"
#include "gpu.h"
#include "utils_gpu.h"
#include <nvtx3/nvToolsExt.h>

#include "linalg_gpu.h"
#define PRECISION_LIMIT ((double)(100.0f * FLT_EPSILON))
#define mulc_spinor_add mulc_spinor_add_gpu
#define spinor_prod spinor_prod_gpu
#define norm_square norm_square_gpu
#define unorm unorm_gpu
#define unorm_dble unorm_dble_gpu
#define set_sd2zero set_sd2zero_gpu
#define assign_sd2s assign_sd2s_gpu
#define normalize normalize_gpu
#define set_s2zero set_s2zero_gpu
#define set_sd2zero set_sd2zero_gpu
#define spinor_dble spinor_field_dble
#define diff_sd2s diff_sd2s_gpu
#define add_s2sd add_s2sd_gpu
#define spinor spinor_field

static int nkm = 0;
static float *b;
static complex *a, *c;
static spinor **phi, **chi, *rho;
static spinor_dble *wrk;

static int alloc_arrays(int nkv) {
    if (nkm > 0) {
        free(a);
        free(b);
    }

    a = (complex *)malloc(nkv * (nkv + 1) * sizeof(*a));
    b = (float *)malloc(nkv * sizeof(*b));

    if ((a == nullptr) || (b == nullptr)) { return 1; }

    c = a + nkv * nkv;
    nkm = nkv;

    return 0;
}

static double get_res(int vol, int icom, int istop) {
    double rn;

    if (istop) {
        rn = (double)(unorm(vol, icom, rho));
    } else {
        rn = (double)(norm_square(vol, icom, rho));
        rn = sqrt(rn);
    }

    return rn;
}

static void gcr_init(int vol, int icom, int nkv, spinor **ws, spinor_dble **wsd, spinor_dble *eta, spinor_dble *psi) {
    phi = ws;
    rho = ws[nkv];
    chi = ws + nkv + 1;
    wrk = wsd[0];

    set_sd2zero(vol, psi);
    assign_sd2s(vol, eta, rho);
}

static void gcr_step(int vol, int icom, int k, int nkv, void (*Mop)(int k, spinor *rho, spinor *phi, spinor *chi)) {
    int l;
    complex z;
    nvtxRangePush("Mop");
    (*Mop)(k, rho, phi[k], chi[k]);
    nvtxRangePop();
    for (l = 0; l < k; l++) {
        a[nkv * l + k] = spinor_prod(vol, icom, chi[l], chi[k]);
        z.re = -a[nkv * l + k].re;
        z.im = -a[nkv * l + k].im;
        mulc_spinor_add(vol, chi[k], chi[l], z);
    }

    b[k] = normalize(vol, icom, chi[k]);
    c[k] = spinor_prod(vol, icom, chi[k], rho);
    z.re = -c[k].re;
    z.im = -c[k].im;
    mulc_spinor_add(vol, rho, chi[k], z);
}

static void update_psi(int vol, int icom, int k, int nkv, spinor_dble *eta, spinor_dble *psi,
                       void (*Dop)(spinor_dble *s, spinor_dble *r)) {
    int l, i;
    float r;
    complex z;

    for (l = k; l >= 0; l--) {
        z.re = c[l].re;
        z.im = c[l].im;

        for (i = (l + 1); i <= k; i++) {
            z.re -= (a[l * nkv + i].re * c[i].re - a[l * nkv + i].im * c[i].im);
            z.im -= (a[l * nkv + i].re * c[i].im + a[l * nkv + i].im * c[i].re);
        }

        r = 1.0f / b[l];
        c[l].re = z.re * r;
        c[l].im = z.im * r;
    }

    set_s2zero(vol, rho);

    for (l = k; l >= 0; l--) {
        mulc_spinor_add(vol, rho, phi[l], c[l]);
    }

    add_s2sd(vol, rho, psi);
    (*Dop)(psi, wrk);
    diff_sd2s(vol, eta, wrk, rho);
}

double fgcr_gpu(int vol, int icom, void (*Dop)(spinor_field_dble *s, spinor_field_dble *r),
                void (*Mop)(int k, spinor_field *eta, spinor_field *psi, spinor_field *chi), spinor_field **ws,
                spinor_field_dble **wsd, int nkv, int nmx, int istop, double res, spinor_field_dble *eta,
                spinor_field_dble *psi, int *status) {
    int ie, k, iprms[4];
    double rn, rn_old, tol, dprms[1];
    static int init = 0;
#ifdef FGCR_DBG
    double xn;
#endif

    if ((NPROC > 1) && (icom == 1) && (init == 0)) {
        init = 1;
        iprms[0] = vol;
        iprms[1] = nkv;
        iprms[2] = nmx;
        iprms[3] = istop;
        dprms[0] = res;

        bcast_int(iprms, 4);
        bcast(dprms, 1);

        error_gpu((iprms[0] != vol) || (iprms[1] != nkv) || (iprms[2] != nmx) || (iprms[3] != istop) || (dprms[0] != res), 1,
                  "fgcr [fgcr.c]", "Parameters are not global");
    }

    error_loc((vol <= 0) || (nkv < 1) || (nmx < 1) || (res <= DBL_EPSILON) || (istop < 0) || (istop > 1), 1, "fgcr [fgcr.c]",
              "Parameters are out of range");

    if (nkv > nkm) {
        ie = alloc_arrays(nkv);
        error_loc(ie, 1, "fgcr [fgcr.c]", "Unable to allocate auxiliary arrays");
    }

    gcr_init(vol, icom, nkv, ws, wsd, eta, psi);
    rn = get_res(vol, icom, istop);
    tol = res * rn;
    status[0] = 0;

    while (rn > tol) {
        nvtxRangePush("fgcr iter");
        rn_old = rn;

        for (k = 0;; k++) {
            nvtxRangePush("gcr step");
            gcr_step(vol, icom, k, nkv, Mop);
            rn = get_res(vol, icom, istop);
            status[0] += 1;

#ifdef FGCR_DBG
            message("[fgcr]: k = %d, status = %d, rn = %3.2e\n", k, status[0], rn);
            fflush(stdout);
#endif
            nvtxRangePop();

            if ((rn <= tol) || (rn < (PRECISION_LIMIT * rn_old)) || (k == (nkv - 1)) || (status[0] >= nmx)) { break; }
        }
        nvtxRangePush("update_psi");

        update_psi(vol, icom, k, nkv, eta, psi, Dop);
        nvtxRangePop();

        rn = get_res(vol, icom, istop);

#ifdef FGCR_DBG
        if (istop) {
            xn = unorm_dble(vol, icom, psi);
        } else {
            assign_sd2s(vol, psi, chi[0]);
            xn = (double)(norm_square(vol, icom, chi[0]));
            xn = sqrt(xn);
        }

        message("[fgcr]: status = %d, ||psi|| = %15.10e, ||rho|| = %15.10e\n", status[0], xn, rn);
#endif
        nvtxRangePop();

        if ((status[0] >= nmx) && (rn > tol)) {
            status[0] = -1;
            return rn;
        }
    }

    return rn;
}
