
/*******************************************************************************
*
* File cgne_gpu.cu
*
* Copyright (C) 2005-2011, 2018, 2021 Martin Luescher
                2021-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Generic CG solver program for the lattice Dirac equation.
*
*   double cgne_gpu(int vol,void (*Dop)(spinor_field *s,spinor_field *r),
*               void (*Dop_dble)(spinor_field_dble *s,spinor_field_field_dble *r),
*               spinor **ws,spinor_field_dble **wsd,int nmx,int istop,double res,
*               spinor_field_dble *eta,spinor_field_dble *psi,int *status)
*     Solution of the (normal) Dirac equation D^dag*D*psi=eta for given
*     source eta, using the CG algorithm. See the notes for the explanation
*     of the parameters of the program.
*
* This program uses single-precision arithmetic to reduce the execution
* time but obtains the solution with double-precision accuracy.
*
* The programs for the single- and double-precision implementations of the
* Dirac operator are assumed to have the following properties:
*
*   void Dop(spinor *s,spinor *r)
*     Application the (global) operator D or its Hermitian conjugate D^dag
*     to the single-precision Dirac field s and assignment of the result
*     to r. D and D^dag are applied alternatingly, i.e. the first call of
*     the program applies D, the next call D^dag, then D again and so on.
*     In all cases the source field s is unchanged.
*
*   void Dop_dble(spinor_dble *s,spinor_dble *r)
*     Double-precision version of Dop().
*
* The other parameters of the program cgne() are:
*
*   vol     Number of elements of the spinor fields on which Dop() and Dop_dble() act.
*
*   nmx     Maximal total number of CG iterations that may be applied.
*
*   istop   Stopping criterion (0: L_2 norm based, 1: uniform norm based).
*
*   res     Desired maximal relative residue |eta-D^dag*D*psi|/|eta| of
*           the calculated solution.
*
*   ws      Array of at least 5 single-precision spinor fields (used
*           as work space).
*
*   wsd     Array of at least 2 double-precision spinor fields (used
*           as work space).
*
*   eta     Source field (unchanged on exit).
*
*   psi     Calculated approximate solution of the normal Dirac equation
*           D^dag*D*psi=eta.
*
*   status  If the program terminates normally, status reports the total
*           number of CG iterations that were required for the solution of
*           the Dirac equation. Otherwise status is set to -1.
*
* Independently of whether the program succeeds in solving the equation to
* the desired accuracy, the program assigns the last calculated approximate
* solution to psi and returns the norm of the residue of that field.
*
* The fields eta and psi as well as the fields in the workspaces are assumed
* to be such that the Dirac operators can act on them.
*
* Some debugging output is printed to stdout on process 0 if the macro
* CGNE_DBG is defined.
*
* The program cgne() is assumed to be called on all MPI processes simultaneously.
*
*******************************************************************************/

#define CGNE_C

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <float.h>
//#include <omp.h>
extern "C" {
#include "utils.h"
#include "sflds.h"
#include "linalg.h"
#include "linsolv.h"
#include "global.h"
}
#include "gpu.h"
#include "access_gpu.cuh"
#include "linalg_gpu.h"
#include "nthread_gpu.h"
#include "utils_gpu.h"

#define PRECISION_LIMIT ((double)(512.0f * FLT_EPSILON))

#define mulc_spinor_add mulc_spinor_add_gpu
#define spinor_prod spinor_prod_gpu
#define norm_square norm_square_gpu
#define unorm unorm_gpu
#define unorm_dble unorm_dble_gpu
#define set_sd2zero set_sd2zero_gpu
#define assign_sd2s assign_sd2s_gpu
#define assign_s2s assign_s2s_gpu
#define normalize normalize_gpu
#define set_s2zero set_s2zero_gpu
#define set_sd2zero set_sd2zero_gpu
#define spinor_dble spinor_field_dble
#define diff_sd2s diff_sd2s_gpu
#define add_s2sd add_s2sd_gpu

static float rsq, rsq_old, ai, bi;
static spinor_field *psx, *psr, *psp, *psap, *psw;
static spinor_field_dble *pdb, *pdx, *pdw, *pdv;

__global__ static void loc_update_g(int vol, spinor_field *psr, spinor_field *psap, double ai) {
    float c;
    spinor r, s;
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    if (ix >= vol) { return; }

    c = -ai;
    loadSpinor(ix, psr, &r);
    loadSpinor(ix, psap, &s);

    _vector_mulr_assign(r.c1, c, s.c1);
    _vector_mulr_assign(r.c2, c, s.c2);
    _vector_mulr_assign(r.c3, c, s.c3);
    _vector_mulr_assign(r.c4, c, s.c4);

    setSpinor(ix, psr, &r);
}

__global__ static void loc_update_xp(int vol, spinor_field *psr, spinor_field *psp, spinor_field *psx, double bi, double ai) {
    spinor r, s, t;
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    if (ix >= vol) { return; }

    loadSpinor(ix, psr, &r);
    loadSpinor(ix, psp, &s);
    loadSpinor(ix, psx, &t);

    _vector_mulr_assign(t.c1, ai, s.c1);
    _vector_mulr_assign(t.c2, ai, s.c2);
    _vector_mulr_assign(t.c3, ai, s.c3);
    _vector_mulr_assign(t.c4, ai, s.c4);

    _vector_mulr_add(s.c1, bi, r.c1);
    _vector_mulr_add(s.c2, bi, r.c2);
    _vector_mulr_add(s.c3, bi, r.c3);
    _vector_mulr_add(s.c4, bi, r.c4);

    setSpinor(ix, psx, &t);
    setSpinor(ix, psp, &s);
}

static void update_g(int vol) {
    loc_update_g<<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, psr, psap, ai);
}

static void update_xp(int vol) {
    loc_update_xp<<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, psr, psp, psx, bi, ai);
}

static void cg_init(int vol, spinor_field **ws, spinor_field_dble **wsd, spinor_field_dble *eta, spinor_field_dble *psi) {
    psx = ws[0];
    psr = ws[1];
    psp = ws[2];
    psap = ws[3];
    psw = ws[4];

    pdb = eta;
    pdx = psi;
    pdw = wsd[0];
    pdv = wsd[1];

    set_s2zero(vol, psx);
    assign_sd2s(vol, pdb, psr);
    assign_s2s(vol, psr, psp);
    set_sd2zero(vol, pdx);

    rsq = norm_square(vol, 1, psr);
}

static void cg_step(int vol, void (*Dop)(spinor_field *s, spinor_field *r)) {
    (*Dop)(psp, psw);
    (*Dop)(psw, psap);

    ai = rsq / norm_square(vol, 1, psw);
    update_g(vol);

    rsq_old = rsq;
    rsq = norm_square(vol, 1, psr);
    bi = rsq / rsq_old;
    update_xp(vol);
}

static void cg_reset(int vol, void (*Dop)(spinor_field *s, spinor_field *r),
                     void (*Dop_dble)(spinor_field_dble *s, spinor_field_dble *r)) {
    float r;
    complex z;

    (*Dop_dble)(pdx, pdw);
    (*Dop_dble)(pdw, pdv);

    diff_sd2s(vol, pdb, pdv, psr);
    rsq = norm_square(vol, 1, psr);

    assign_s2s(vol, psp, psw);
    assign_s2s(vol, psr, psp);

    z = spinor_prod(vol, 1, psr, psw);
    z.re = -z.re / rsq;
    z.im = -z.im / rsq;
    mulc_spinor_add(vol, psw, psr, z);

    (*Dop)(psw, psx);
    (*Dop)(psx, psap);

    r = norm_square(vol, 1, psx);
    z = spinor_prod(vol, 1, psap, psr);

    if ((z.re * z.re + z.im * z.im) < (2.0f * r * r)) {
        z.re = -z.re / r;
        z.im = -z.im / r;
        mulc_spinor_add(vol, psp, psw, z);
    }

    set_s2zero(vol, psx);
}

double cgne_gpu(int vol, void (*Dop)(spinor_field *s, spinor_field *r),
                void (*Dop_dble)(spinor_field_dble *s, spinor_field_dble *r), spinor_field **ws, spinor_field_dble **wsd,
                int nmx, int istop, double res, spinor_field_dble *eta, spinor_field_dble *psi, int *status) {
    int ncg, iprms[3];
    double xn, rn, tol, dprms[1];

    error_loc((vol <= 0) || (nmx < 1) || (res <= DBL_EPSILON) || (istop < 0) || (istop > 1), 1, "cgne [cgne.c]",
              "Parameters are out of range");

    if (NPROC > 1) {
        iprms[0] = vol;
        iprms[1] = nmx;
        iprms[2] = istop;
        dprms[0] = res;

        bcast_int(iprms, 3);
        bcast(dprms, 1);

        error_gpu((iprms[0] != vol) || (iprms[1] != nmx) || (iprms[2] != istop) || (dprms[0] != res), 1, "cgne [cgne.c]",
                  "Parameters are not global");
    }

    cg_init(vol, ws, wsd, eta, psi);
    xn = 0.0;

    if (istop) {
        rn = (double)(unorm(vol, 1, psr));
    } else {
        rn = sqrt((double)(rsq));
    }

    tol = res * rn;
    status[0] = 0;

#ifdef CGNE_DBG
    message("\n");
    message("[cgne]: New call, res = %.1e, tol = %.1e, ||eta|| = %.1e\n", res, tol, rn);
#endif

    while (rn > tol) {
        ncg = 0;

        while (1) {
            cg_step(vol, Dop);
            ncg += 1;
            status[0] += 1;

            if (istop) {
                xn = (double)(unorm(vol, 1, psx));
                rn = (double)(unorm(vol, 1, psr));
            } else {
                xn = (double)(norm_square(vol, 1, psx));
                xn = sqrt(xn);
                rn = sqrt((double)(rsq));
            }

#ifdef CGNE_DBG
            message("[cgne]: ncg = %d, status = %d, rn = %.1e\n", ncg, status[0], rn);
            fflush(stdout);
#endif

            if ((rn <= tol) || (rn <= (PRECISION_LIMIT * xn)) || (ncg >= 100) || (status[0] >= nmx)) { break; }
        }

        add_s2sd(vol, psx, pdx);
        cg_reset(vol, Dop, Dop_dble);

        if (istop) {
            rn = (double)(unorm(vol, 1, psr));
        } else {
            rn = sqrt((double)(rsq));
        }

#ifdef CGNE_DBG
        if (istop) {
            xn = unorm_dble(vol, 1, pdx);
        } else {
            assign_sd2s(vol, pdx, psx);
            xn = (double)(norm_square(vol, 1, psx));
            xn = sqrt(xn);
            set_s2zero(vol, psx);
            rn = sqrt((double)(rsq));
        }

        message("[cgne]: status = %d, ||psi|| = %.1e, ||rho|| = %.1e\n", status[0], xn, rn);
#endif

        if ((status[0] >= nmx) && (rn > tol)) {
            status[0] = -1;
            return rn;
        }
    }

    return rn;
}
