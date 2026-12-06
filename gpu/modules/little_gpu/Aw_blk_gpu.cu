
/*******************************************************************************
*
* File Aw_blk_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*
* Computation of the diagonal terms of the little Dirac operator.
*
*   void set_Awblk_gpu(double mu)
*     Computes the diagonal terms of the double-precision little Dirac
*     operator. Apart from the twisted mass mu, the parameters of the
*     little Dirac operator are set to the values returned by sw_parms()
*     (see flags/lat_parms.c).
*
*   int update_Awblk_gpu(double mu)
*     Updates the diagonal terms of the double-precision little Dirac
*     operator after a change of the twisted mass or the other parameters
*     at fixed gauge field. The program returns 0 if the diagonal terms
*     did not need to be updated and 1 otherwise.
*
*   static void alloc_P_S_mat_gpu()
*     Initialize allocation of P and S matrices
*
*   complex_dble *get_P_S_mat_gpu()
*     getter for the P and S matrix address
*
* For a description of the little Dirac operator and the associated data
* structures see README.Aw.
*
* The programs in this module are called by the programs in Aw_ops_gpu.cu and are
* not intended to be called from anywhere else (the prototypes in little_gpu.h
* are masked accordingly). They are assumed to be called on all MPI processes simultaneously.
*
*
*******************************************************************************/

#define AW_BLK_GPU_C

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <omp.h>
extern "C" {
#include "flags.h"
#include "flags_gpu.h"
#include "utils.h"
#include "sflds.h"
#include "linalg.h"
#include "sw_term.h"
#include "dirac.h"
#include "block.h"
#include "dfl.h"
#include "little.h"
#include "global.h"
}
#include "little_gpu.h"
#include "gpu.h"
#include "dirac_gpu.h"
#include "dfl_gpu.h"
#include "utils_gpu.h"
#include "Aw_blk_gpu.cuh"
#include "vfields_gpu.h"
#include "linalg_gpu.h"
#include "sw_term_gpu.h"

#define MAX_UPDATE 128

static int old_eo, nupd = 0;
static double old_m0, old_mu;
static complex_dble *Smat, *Pmat = nullptr;

complex_dble *get_P_S_mat_gpu() {
    return Pmat;
}

static void alloc_P_S_mat_gpu() {
    int isw;
    lat_parms_t lat;
    cudaError_t err;

    lat = lat_parms();
    isw = lat.isw;

    if (Pmat == nullptr) {
        if (isw == 1) {
            Smat = nullptr;

            err = cudaMalloc((void **)&Pmat, DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(*Pmat));
            error_check(err);
        } else {
            err = cudaMalloc((void **)&Pmat, 2 * DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(*Pmat));
            Smat = Pmat + DFLVOLUME * Ns_GPU * Ns_GPU;
            error_check(err);
        }
    }
}

static void set_Awblk_SP_gpu(int isp, double mu) {
    int l, j;
    complex_dble *Ablk;
#ifdef DOUBLE_AW
    spinor_field_dble **sd;
#else
    spinor_field **sd;
#endif

    spinor_field **mds;

    bool evalS = false;

    Aw_dble_t Aw;
    tm_parms_t tm;
    sw_parms_t swp;

    Aw = Awop_dble_gpu();
    Ablk = Aw.Ablk[0];

    if ((query_flags_gpu(SWD_UP2DATE_GPU) != 1) || (query_flags_gpu(SWD_E_INVERTED_GPU) == 1) ||
        (query_flags_gpu(SWD_O_INVERTED_GPU) == 1)) {
        sw_term_gpu(NO_PTS);
    }
#ifdef DOUBLE_AW
    sd = reserve_wsd_gpu(2);
#else
    sd = reserve_ws_gpu(2);
#endif

    mds = get_dfl_subspace_spinor_gpu();

    if (Pmat == nullptr) { alloc_P_S_mat_gpu(); }

    if (Smat != nullptr) { evalS = true; }

    for (l = 0; l < Ns_GPU; l++) {
#ifdef DOUBLE_AW
        assign_s2sd_gpu(VOLUME, mds[l], sd[1]);

        Dw_blk_dble_gpu(mu, sd[1], sd[0]);
        cudaDeviceSynchronize();
        blk_spinor_prod_dble_gpu<DFLBS0, DFLBS1, DFLBS2, DFLBS3>
            <<<dim3(1, DFLVOLUME, 1), NTHREAD_GPU>>>(Ns_GPU * Ns_GPU, Ablk + DFLVOLUME / 2 * l * (1 + Ns_GPU), sd[1], sd[0]);

        for (j = 0; j < Ns_GPU; j++) {
            if (j != l) {
                assign_s2sd_gpu(VOLUME, mds[j], sd[1]);
                blk_spinor_prod_dble_gpu<DFLBS0, DFLBS1, DFLBS2, DFLBS3><<<dim3(1, DFLVOLUME, 1), NTHREAD_GPU>>>(
                    Ns_GPU * Ns_GPU, Ablk + DFLVOLUME / 2 * (Ns_GPU * j + l), sd[1], sd[0]);
            }
        }
#else
        Dw_blk_gpu(mu, mds[l], sd[0]);

        for (j = 0; j < Ns_GPU; j++) {
            blk_spinor_prod_gpu<DFLBS0, DFLBS1, DFLBS2, DFLBS3><<<dim3(1, DFLVOLUME, 1), NTHREAD_GPU>>>(
                Ns_GPU * Ns_GPU, Ablk + DFLVOLUME / 2 * (Ns_GPU * j + l), mds[j], sd[0]);
        }
#endif

        if (isp) {
            complex_dble *Sdiag = (evalS ? Smat + l * (Ns_GPU + 1) * DFLVOLUME / 2 : nullptr);

            blk_set_P_S_diag<DFLBS0, DFLBS1, DFLBS2, DFLBS3>
                <<<dim3(1, DFLVOLUME, 1), NTHREAD_GPU>>>(Pmat + l * (Ns_GPU + 1) * DFLVOLUME / 2, evalS, Sdiag, mds[l]);

            for (j = 0; j < l; j++) {
                int off_ij = DFLVOLUME / 2 * (Ns_GPU * l + j);
                int off_ji = DFLVOLUME / 2 * (Ns_GPU * j + l);
                complex_dble *Sij = (evalS ? Smat + off_ij : nullptr);
                complex_dble *Sji = (evalS ? Smat + off_ji : nullptr);
                blk_set_P_S_offdiag<DFLBS0, DFLBS1, DFLBS2, DFLBS3>
                    <<<dim3(1, DFLVOLUME, 1), NTHREAD_GPU>>>(Pmat + off_ij, Pmat + off_ji, evalS, Sij, Sji, mds[l], mds[j]);
            }
        }
    }

    tm = tm_parms();

    swp = sw_parms();

    nupd = 0;
    old_eo = tm.eoflg;
    old_m0 = swp.m0;
    old_mu = mu;
#ifdef DOUBLE_AW
    release_wsd_gpu();
#else
    release_ws_gpu();
#endif
}

void set_Awblk_gpu(double mu) {
    set_Awblk_SP_gpu(1, mu);
}

int update_Awblk_gpu(double mu) {
    int eo;
    double m0, dm0, dme, dmo;
    complex_dble *Ablk;
    sw_parms_t swp;
    tm_parms_t tm;
    Aw_dble_t Aw;

    tm = tm_parms();
    swp = sw_parms();
    eo = tm.eoflg;
    m0 = swp.m0;

    if ((eo == old_eo) && (m0 == old_m0) && (mu == old_mu)) { return 0; }

    dm0 = m0 - old_m0;
    dme = mu - old_mu;

    if (eo == 1) {
        if (old_eo == 1) {
            dmo = 0.0;
        } else {
            dmo = -old_mu;
        }
    } else {
        if (old_eo == 1) {
            dmo = mu;
        } else {
            dmo = dme;
        }
    }

    if ((nupd < MAX_UPDATE) && (fabs(dm0) < 1.0) && (fabs(dme) < 1.0) && (fabs(dmo) < 1.0) &&
        ((swp.isw == 0) || (dm0 == 0.0))) {
        Aw = Awop_dble_gpu();
        Ablk = Aw.Ablk[0];

        if (dm0 != 0.0) { blk_set_Aw_dm0<<<dim3(1, Ns_GPU * Ns_GPU, 1), NTHREAD_GPU>>>(dm0, Ablk, Smat); }

        if (dme != 0.0) { blk_set_Aw_dme<<<dim3(1, Ns_GPU * Ns_GPU, 1), NTHREAD_GPU>>>(dme, Ablk, Pmat); }

        if (dmo != 0.0) { blk_set_Aw_dmo<<<dim3(1, Ns_GPU * Ns_GPU, 1), NTHREAD_GPU>>>(dmo, Ablk, Pmat); }

        nupd += 1;
        old_eo = eo;
        old_m0 = m0;
        old_mu = mu;
    } else {
        set_Awblk_SP_gpu(0, mu);
    }

    return 1;
}
