
/*******************************************************************************
*
* File sap_gcr_gpu.cu
*
* Copyright (C) 2005-2013, 2018, 2021 Martin Luescher
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* SAP+GCR solver for the Wilson-Dirac equation.
*
*   double sap_gcr(int nkv,int nmx,int istop,double res,double mu,
*                  spinor_dble *eta,spinor_dble *psi,int *ifail,int *status)
*     Obtains an approximate solution psi of the Wilson-Dirac equation for
*     given source eta using the SAP-preconditioned GCR algorithm.
*
* Depending on whether the twisted-mass flag is set or not, the program
* solves the equation
*
*   (Dw+i*mu*gamma_5*1e)*psi=eta  or  (Dw+i*mu*gamma_5)*psi=eta,
*
* respectively, where 1e is 1 on the even and 0 on the odd lattice sites.
* The twisted-mass flag is retrieved from the parameter data base (see
* flags/lat_parms.c).
*
* The program is based on the flexible GCR algorithm (see linsolv/fgcr.c).
* Before the solver is launched, the following parameter-setting programs
* must have been called:
*
*  set_lat_parms()        SW improvement coefficient.
*
*  set_bc_parms()         Boundary conditions and associated improvement
*                         coefficients.
*
*  set_sw_parms()         Bare quark mass.
*
*  set_sap_parms()        Parameters of the SAP preconditioner.
*
* See doc/parms.pdf and the relevant files in the modules/flags directory
* for further explanations.
*
* All other parameters are passed through the argument list:
*
*  nkv       Maximal number of Krylov vectors generated before the GCR
*            algorithm is restarted.
*
*  nmx       Maximal total number of Krylov vectors that may be generated.
*
*  istop     Stopping criterion (0: L_2 norm based, 1: uniform norm based).
*
*  res       Desired maximal relative residue of the calculated solution.
*
*  mu        Value of the twisted mass in the Dirac equation.
*
*  eta       Source field. eta is unchanged on exit unless psi=eta (which
*            is permissible).
*
*  psi       Calculated approximate solution of the Dirac equation.
*
* On exit
*
*  ifail[0]=0     The program completed successfully.
*
*  ifail[0]=-1    The solver did not converge.
*
*  ifail[0]=-3    The inversion of the SW term on the odd sites
*                 of the lattice was not safe.
*
*  status[0]      Total number of Krylov vectors that were generated
*                 by the algorithm.
*
* The program returns the norm of the residue of the calculated approximate
* solution if ifail[0]>=-1. Otherwise the program returns the norm of the
* source eta (which is unchanged) and sets psi to zero if psi!=eta.
*
* The fields eta and psi must be such that the Dirac operator can act on
* them (see main/README.global). Moreover, the source eta is assumed to
* respect the chosen boundary conditions (see doc/dirac.pdf).
*
* The SAP_BLOCKS blocks grid is automatically allocated and the SW term is
* recalculated when needed. The gauge and SW fields are then copied to the
* block grid if they are not in the proper condition.
*
* The required workspaces are
*
*  spinor              2*nkv+1
*  spinor_dble         2
*
* (see utils/wspace.c).
*
* The program sap_gcr() is assumed to be called by the OpenMP master thread
* on all MPI processes simultaneously.
*
* If SSE (AVX) instructions are used, the Dirac spinors must be aligned to
* a 16 (32) byte boundary.
*
*   static void Dop(spinor_field_dble *s, spinor_field_dble *r)
*     Applies the double-precision Wilson-Dirac operator with the current
*     twisted mass for the flexible GCR iteration.
*
*   static void Mop(int k, spinor_field *rho, spinor_field *phi, spinor_field *chi)
*     Applies the configured SAP cycles as the single-precision flexible GCR
*     preconditioner, returning phi and chi while preserving rho.
*
*   double sap_gcr_gpu(int nkv, int nmx, int istop, double res, double mu, spinor_field_dble *eta, spinor_field_dble *psi,
*                      int *ifail, int *status)
*     Solves the documented SAP-preconditioned Wilson-Dirac equation using the
*     current GPU field representations.
*
*
*******************************************************************************/

#define SAP_GCR_C

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include "linalg_gpu.h"
#include "linsolv_gpu.h"
extern "C" {
#include "flags_gpu.h"
}
#include "data_gpu.h"
#include "gpu.h"
#include "dirac_gpu.h"
#include "utils_gpu.h"
#include "global.h"
#include "gpu_geometry.cuh"
#include "access_gpu.cuh"
#include "sap_gpu.h"
#include "sw_term_gpu.h"
#include "linflds_gpu.h"

static double mud;
static sap_parms_t spr;

static void Dop(spinor_field_dble *s, spinor_field_dble *r) {
    Dw_dble_gpu(mud, s, r);
}

static void Mop(int k, spinor_field *rho, spinor_field *phi, spinor_field *chi) {
    int n;
    sap_parms_t sp = sap_parms();
    spinor_field *phid = *reserve_ws_gpu(1);
    spinor_field *chid = *reserve_ws_gpu(1);

    set_s2zero_gpu(VOLUME, phid);
    assign_sd2sap(rho, chid);

    for (n = 0; n < sp.ncy; n++) {
        sap_gpu((float)(mud), sp.isolv, sp.nmr, phid, chid);
    }

    assign_sap2sd(phid, phi);
    assign_sap2sd(chid, chi);

    diff_s2s_gpu(VOLUME, rho, chi);

    release_ws_gpu();
    release_ws_gpu();
}

double sap_gcr_gpu(int nkv, int nmx, int istop, double res, double mu, spinor_field_dble *eta, spinor_field_dble *psi,
                   int *ifail, int *status) {
    double rho0, rho;
    qflt qnrm;
    spinor_field **ws;
    spinor_field_dble **wsd, *rsd;
    ptset_t pt;

    spr = sap_parms();
    error_root(spr.ncy == 0, 1, "sap_gcr [sap_gcr.c]", "SAP parameters are not set");
    ifail[0] = 0;
    if (spr.isolv == 0) {
        pt = NO_PTS;
    } else {
        pt = ODD_PTS;
    }

    if (!query_flags_gpu(UDBUF_UP2DATE_GPU)) { ucom_gpu(); }

    if (!query_flags_gpu(SWD_UP2DATE_GPU)) { sw_term_gpu(NO_PTS); }

    assign_swd2sw_gpu(NO_PTS);

    ifail[0] = set_sap_fields(pt);

    if (!query_flags_gpu(U_MATCH_UD_GPU)) { assign_ud2u_gpu(); }

    status[0] = 0;
    rho = 0.0;

    if (ifail[0]) {
        ifail[0] = -3;
    } else {
        rho0 = unorm_dble_gpu(VOLUME, 3, eta);

        if (rho0 != 0.0) {
            ws = reserve_ws_gpu(2 * nkv + 1);
            wsd = reserve_wsd_gpu(2);
            rsd = wsd[1];

            mud = mu;
            assign_sd2sd_gpu(VOLUME, eta, rsd);
            scale_dble_gpu(VOLUME, 1.0 / rho0, rsd);

            rho = fgcr_gpu(VOLUME, 1, Dop, Mop, ws, wsd, nkv, nmx, istop, res, rsd, psi, status);

            scale_dble_gpu(VOLUME, rho0, psi);
            rho *= rho0;

            if (status[0] < 0) {
                ifail[0] = -1;
                status[0] = nmx;
            }

            release_wsd_gpu();
            release_ws_gpu();
        } else {
            set_sd2zero_gpu(VOLUME, psi);
        }
    }

    if (ifail[0] <= -2) {
        if (psi != eta) { set_sd2zero_gpu(VOLUME, psi); }

        if (istop) {
            rho = unorm_dble_gpu(VOLUME, 1, eta);
        } else {
            qnrm.q[0] = norm_square_dble_gpu(VOLUME, 1, eta);
            rho = sqrt(qnrm.q[0]);
        }
    }

    return rho;
}
