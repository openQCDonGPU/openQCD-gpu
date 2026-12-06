
/*******************************************************************************
*
* File dfl_sap_gcr_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* This file implements the GPU version of the SAP+GCR solver with multilevel
* deflation. The solver combines a flexible GCR algorithm with a Schwarz
* alternating preconditioner (SAP) and a deflation subspace obtained via
* inverse iteration.
* The code supports twisted-mass fermions, automatically updates required field
* components, and interfaces with the little Dirac solver (ltl_gcr_gpu) for
* subspace correction. It is designed for fully parallel execution across all
* MPI ranks, ensuring consistency of the global deflation data structures.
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
*
* double dfl_sap_gcr_gpu(int nkv, int nmx, int istop, double res, double mu,  spinor_field_dble *eta, spinor_field_dble *psi, int *ifail, int *status)
*  User-facing entry point for the GPU version of the deflated SAP+GCR solver.
*  Initializes the solver environment on first use, resets status counters,
*  copies the source eta to a temporary GPU buffer, and calls dfl_sap_gcr0 to perform the iterative solve.
*  If the solver fails with ifail[0] <= -2, the output field psi is reset to zero (unless psi == eta).
*  Returns the final residual norm.
*
* static void init_once(void)
*  Initializes the solver environment by checking consistency between SAP and deflation parameters on the CPU and GPU. Retrieves the SAP preconditioner
*  parameters (spr) and the deflation projection parameters (dpr), issuing an error if they are not set. This routine is called once before the first solver invocation.
*
* static void Dop(spinor_field_dble *sd, spinor_field_dble *rd)
*  Defines the Dirac operator action used by the GCR solver.
*  It applies the double-precision Wilson-Dirac operator Dw_dble_gpu with the current twisted mass value mud to input field sd, storing the result in rd.
*
* static void Mop(int k, spinor_field *rho, spinor_field *phi, spinor_field *chi)
*  Defines the multilevel preconditioner used within the flexible GCR solver. It performs a deflated SAP preconditioning step as follows:
*  1) Projects the field rho into the deflation subspace via dfl_s2vd_gpu().
*  2) Solves the little Dirac system using ltl_gcr_gpu().
*  3) Maps the solution back to full lattice space with dfl_vd2s_gpu().
*  4) Applies the Wilson-Dirac operator and a SAP smoothing cycle to compute phi and chi.
*  This routine updates the solver statistics array ltl_status() with iteration counts from the little Dirac solver.
*
* static double dfl_sap_gcr0(int nkv, int nmx, int istop, double res, double mu, spinor_field_dble *eta, spinor_field_dble *psi, int *ifail, int *status)
*  Implements the main deflated SAP-preconditioned flexible GCR solver.
*  Sets up all fields and preconditioners, ensures that the SW and SAP components are up to date, and computes the solution of twisted Dw equation.
*  The solver restarts every nkv Krylov vectors and stops after nmx total iterations or when the residual norm is below res.
*  If ifail[0] is:
*  -1, the solver did not converge;
*  -2 indicates unsafe inversion of the little Dirac diagonal;
*  -3 indicates a problem with the SW term.
*  On success, returns the final residual norm and populates status[0-2] with iteration statistics for the main and inner solvers.
*
*
* The program dfl_sap_gcr() is based on the flexible GCR algorithm (see
* linsolv/fgcr.c). Before the solver is launched, the following parameter-
* setting programs must have been called:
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
*  set_dfl_parms()        Parameters of the deflation subspace.
*
*  set_dfl_pro_parms()    Parameters used for the deflation projection.
*
*  set_dfl_gen_parms()    Subspace generation parameters.
*
* See doc/parms.pdf and the relevant files in the modules/flags directory
* for further explanations. The deflation subspace must have been properly
* initialized by the program dfl_subspace().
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
*
* Some debugging output is printed to stdout on process 0 if FGCR_DBG is
* defined at compilation time.
*
* The programs in this module assumed to be called by the OpenMP master thread
* on all MPI processes simultaneously.
*
*******************************************************************************/

#define DFL_SAP_GCR_GPU

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
extern "C" {
#include "utils.h"
#include "flags_gpu.h"
}
#include "gpu.h"
#include "utils_gpu.h"
#include "vfields_gpu.h"
#include "dfl_gpu.h"
#include "gpu_geometry.cuh"
#include <cuda_runtime.h>
#include "linalg_gpu.h"
#include "utils_gpu.h"
#include "linalg_gpu.h"
#include "linsolv_gpu.h"
#include "little_gpu.h"
#include "sw_term_gpu.h"
#include "dirac_gpu.h"
#include "sap_gpu.h"
#include "linflds_gpu.h"
#include "global.h"
#include <nvtx3/nvToolsExt.h>

static int *ltl_status, init = 0;
static float mus;
static double mud;
static sap_parms_t spr;
static dfl_pro_parms_t dpr;

static void init_once(void) {
    check_sap_dfl_parms_cpu_gpu();

    spr = sap_parms();
    error_root(spr.ncy == 0, 1, "init_once [dfl_sap_gcr.c]", "SAP parameters are not set");

    dpr = dfl_pro_parms();
    error_root(dpr.nkv == 0, 1, "init_once [dfl_sap_gcr.c]", "Deflation projection parameters are not set");

    init = 1;
}

static void Dop(spinor_field_dble *sd, spinor_field_dble *rd) {
    Dw_dble_gpu(mud, sd, rd);
}

static void Mop(int k, spinor_field *rho, spinor_field *phi, spinor_field *chi) {
    int n, ifail, status[2];
    complex_dble **wvd;
    spinor_field **ws;
    spinor_field *phid, *chid;

    wvd = reserve_wvd_gpu(1);
    ws = reserve_ws_gpu(3);
    phid = ws[1];
    chid = ws[2];

    dfl_s2vd_gpu(rho, wvd[0]);
    nvtxRangePush("enter ltl_gcr_gpu");
    ltl_gcr_gpu(mud, wvd[0], wvd[0], &ifail, status);
    nvtxRangePop();

    dfl_vd2s_gpu(wvd[0], ws[0]);

    Dw_gpu(mus, ws[0], chi);

    diff_s2s_gpu(VOLUME, rho, chi);

    set_s2zero_gpu(VOLUME, phid);
    assign_sd2sap(chi, chid);

    nvtxRangePush("enter sap");
    for (n = 0; n < spr.ncy; n++) {
        sap_gpu(mus, spr.isolv, spr.nmr, phid, chid);
    }
    nvtxRangePop();

    assign_sap2sd(phid, phi);
    assign_sap2sd(chid, chi);

    diff_s2s_gpu(VOLUME, rho, chi);
    add_s2s_gpu(VOLUME, ws[0], phi);

    ltl_status[0] += status[0];
    ltl_status[1] += status[1];

    release_wvd_gpu();
    release_ws_gpu();
}

static double dfl_sap_gcr0(int nkv, int nmx, int istop, double res, double mu, spinor_field_dble *eta, spinor_field_dble *psi,
                           int *ifail, int *status) {
    double rho, rho0;
    qflt qnrm;
    spinor_field **ws;
    spinor_field_dble **wsd;
    nvtxRangePush("enter dfl_sap_gcr0");

    spr = sap_parms();
    error_root(spr.ncy == 0, 1, "sap_gcr [sap_gcr.c]", "SAP parameters are not set");
    /* Double precision operator*/
    if ((!query_flags_gpu(SWD_UP2DATE_GPU)) || query_flags_gpu(SWD_E_INVERTED_GPU) || query_flags_gpu(SWD_O_INVERTED_GPU)) {
        nvtxRangePush("sw_term_gpu");
        sw_term_gpu(NO_PTS);
        nvtxRangePop();
    }

    /* Single precision operator*/
    if (!query_flags_gpu(U_MATCH_UD_GPU)) { assign_ud2u_gpu(); }

    if ((!query_flags_gpu(SW_UP2DATE_GPU)) || query_flags_gpu(SW_E_INVERTED_GPU) || query_flags_gpu(SW_O_INVERTED_GPU)) {
        assign_swd2sw_gpu(NO_PTS);
    }
    if (spr.isolv == 0) {
        ifail[0] = set_sap_fields(NO_PTS);
    } else {
        ifail[0] = set_sap_fields(ODD_PTS);
    }

    if (istop) {
        rho = unorm_dble_gpu(VOLUME, 1, eta);
    } else {
        qnrm.q[0] = norm_square_dble_gpu(VOLUME, 1, eta);
        rho = sqrt(qnrm.q[0]);
    }
    if (ifail[0]) {
        ifail[0] = -3;
    } else {
        nvtxRangePush("set_Awhat_gpu");
        int sAw = set_Awhat_gpu(mu);
        nvtxRangePop();

        if (sAw) {
            ifail[0] = -2;
        } else if (rho != 0.0) {
            ws = reserve_ws_gpu(2 * nkv + 1);
            wsd = reserve_wsd_gpu(1);

            ltl_status = status + 1;
            mus = (float)(mu);
            mud = mu;
            rho0 = rho;
            scale_dble_gpu(VOLUME, 1.0 / rho0, eta);

            nvtxRangePush("fgcr_gpu");

            rho = fgcr_gpu(VOLUME, 1, Dop, Mop, ws, wsd, nkv, nmx, istop, res, eta, psi, status);
            nvtxRangePop();

            scale_dble_gpu(VOLUME, rho0, psi);
            rho *= rho0;

            if (status[0] < 0) {
                ifail[0] = -1;
                status[0] = nmx;
                scale_dble_gpu(VOLUME, rho0, eta);
            }

            if (status[0] > 0) {
                status[1] = (status[1] + (status[0] / 2)) / status[0];
                status[2] = (status[2] + (status[0] / 2)) / status[0];
            }

            release_wsd_gpu();
            release_ws_gpu();
        } else {
            set_sd2zero_gpu(VOLUME, psi);
        }
    }
    nvtxRangePop();

    return rho;
}

double dfl_sap_gcr_gpu(int nkv, int nmx, int istop, double res, double mu, spinor_field_dble *eta, spinor_field_dble *psi,
                       int *ifail, int *status) {
    int l;
    double rho;
    spinor_field_dble *rsd;
    nvtxRangePush("enter dfl_sap_gcr_gpu");

    if (init == 0) { init_once(); }

    ifail[0] = 0;

    for (l = 0; l < 3; l++) {
        status[l] = 0;
    }

    rsd = *reserve_wsd_gpu(1);
    assign_sd2sd_gpu(VOLUME, eta, rsd);

    rho = dfl_sap_gcr0(nkv, nmx, istop, res, mu, rsd, psi, ifail, status);

    if ((psi != eta) && (ifail[0] <= -2)) { set_sd2zero_gpu(VOLUME, psi); }

    release_wsd_gpu();
    nvtxRangePop();

    return rho;
}
