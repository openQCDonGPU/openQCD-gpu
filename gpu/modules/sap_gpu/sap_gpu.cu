/*******************************************************************************
*
* File sap_gpu.cu
*
* Copyright (C) 2005, 2011, 2012, 2013 Martin Luescher
                2022-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Multiplicative alternating Schwarz procedure for the solution of the
* Wilson-Dirac equation
*
* The externally accessible functions are
*
*   void sap_gpu(float mu,int isolv,int nmr,spinor *psi,spinor *rho)
*     Application of one cycle of the multiplicative Schwarz procedure to
*     the approximate solution psi of the Wilson-Dirac equation, assuming
*     the associated residue is stored in the field rho (see the notes). The
*     block Dirac equation is solved using nmr iterations of the ordinary
*     (isolv=0) or the even-odd preconditioned (isolv=1) minimal residual
*     algorithm. On exit, the new approximate solution and its residue are
*     returned in the fields psi and rho.
*
*   int set_sap_fields(ptset_t pt)
*      Sets the copy of the gauge fields as well as the SW fields
*      in the SAP block layout. Return value >0  indicates problem with
*      inversion of SW term on the points indicated by pt.
*
*
* Notes:
*
* Depending on whether the twisted-mass flag is set or not, the program
* solves the equation
*
*   (Dw+i*mu*gamma_5*1e)*psi=eta  or  (Dw+i*mu*gamma_5)*psi=eta,
*
* the residues of the calculated solution being
*
*   rho=eta-(Dw+i*mu*gamma5*1e)*psi or rho=eta-(Dw+i*mu*gamma5)*psi
*
* respectively. The twisted-mass flag is retrieved from the parameter data
* base (see flags/lat_parms.c).
*
* The program acts on the SAP_BLOCKS block grid. It is taken for granted
* that the grid is allocated and that the single-precision gauge and SW
* field on the grid are in the proper condition when sap() is called. In
* particular, the SW term must not be inverted if isolv=0, but should be
* inverted on the odd sites if isolv=1.
*
*   static void vshift(int sign, links_t *lks, pauli_field **p, spinor_field **s1, spinor_field **s2, spinor_field **s3)
*     Shifts SAP views between the two block colours by adjusting their local
*     half-volume pointers; it does not move field data.
*
*******************************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <float.h>
extern "C" {
#include "flags.h"
#include "flags_gpu.h"

#include "utils.h"
}
#include "su3.h"
#include "dirac_gpu.h"
#include "sap_gpu.h"
#include "data_gpu.h"
#include "sw_term_gpu.h"
#include "utils_gpu.h"
#include "blk_slv.hu"
#include "nthread_gpu.h"
#include "global.h"

int set_sap_fields(ptset_t pt) {
    int ie, io;
    ptset_t pt2;
    bool update = false;
    int ifail = 0;

    /* gauge field */
    if (!query_flags_gpu(USAP_MATCH_UD_GPU)) { copy_uflds2sap(); }

    /* pauli term : underlying gauge field*/

    if (!query_flags_gpu(SWSAP_UP2DATE_GPU)) { update = true; }

    /* pauli term : correct part inverted?*/

    ie = query_flags_gpu(SWSAP_E_INVERTED_GPU);
    io = query_flags_gpu(SWSAP_O_INVERTED_GPU);

    if (io && ie) {
        pt2 = ALL_PTS;
    } else if (io && !ie) {
        pt2 = ODD_PTS;
    } else if (ie && !io) {
        pt2 = EVEN_PTS;
    } else {
        pt2 = NO_PTS;
    }

    if (pt != pt2) { update = true; }
    if (update) {
        if (!query_flags_gpu(SWD_UP2DATE_GPU)) { sw_term_gpu(NO_PTS); }

        ifail = assign_swd2sap_gpu(pt);
        if (pt != NO_PTS) { error_loc(ifail != 0, 1, "set_sap_fields() [sap_gpu.cu]", "Inversion of SW term not safe."); }
    }
    return ifail;
}

static void vshift(int sign, links_t *lks, pauli_field **p, spinor_field **s1, spinor_field **s2, spinor_field **s3) {
    constexpr int v = VOLUME / 2;
    *p += sign * v;
    *s1 += sign * v;
    *s2 += sign * v;
    *s3 += sign * v;
    for (int k = 0; k < 8; k++) {
        (*lks).u[k] += sign * v / 2;
    }
}

void sap_gpu(float mu, int isolv, int nmr, spinor_field *psi, spinor_field *rho) {
    int eoflg;
    int ic;
    links_t links = get_links_device();
    links_t links2 = get_links_device2();
    tm_parms_t tm;
    spinor_field *s0 = *reserve_ws_gpu(1);
#if (SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3 > 256)
    spinor_field *s2;
    if (isolv == 0 || SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3 > 512) { s2 = *reserve_ws_gpu(1); }
#endif

    tm = tm_parms();
    eoflg = tm.eoflg;
    pauli_field *m;
    m = swfld_sap_gpu();

    if (isolv) {
        for (ic = 0; ic < 2; ic++) {
            vshift(ic, &links2, &m, &s0, &rho, &psi);
#if (SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3 <= 512)
            if (eoflg == 0) {
                blk_mres_eo_gpu_pp<SAPBS0, SAPBS1, SAPBS2, SAPBS3, 0>
                    <<<dim3(1, NSAP0 * NSAP1 * NSAP2 * NSAP3 / 2, 1), NTHREAD_SAP>>>(mu, nmr, links2, m, s0, rho, psi);
            } else {
                blk_mres_eo_gpu_pp<SAPBS0, SAPBS1, SAPBS2, SAPBS3, 1>
                    <<<dim3(1, NSAP0 * NSAP1 * NSAP2 * NSAP3 / 2, 1), NTHREAD_SAP>>>(mu, nmr, links2, m, s0, rho, psi);
            }
#else
            if (eoflg == 0) {
                blk_mres_eo_gpu<SAPBS0, SAPBS1, SAPBS2, SAPBS3, 0>
                    <<<dim3(1, NSAP0 * NSAP1 * NSAP2 * NSAP3 / 2, 1), NTHREAD_SAP>>>(mu, nmr, links2, m, s0, rho, s2, psi);
            } else {
                blk_mres_eo_gpu<SAPBS0, SAPBS1, SAPBS2, SAPBS3, 1>
                    <<<dim3(1, NSAP0 * NSAP1 * NSAP2 * NSAP3 / 2, 1), NTHREAD_SAP>>>(mu, nmr, links2, m, s0, rho, s2, psi);
            }
#endif
            vshift(-ic, &links2, &m, &s0, &rho, &psi);
            sap_com_gpu(ic, s0, rho, links);
        }
    } else {
        for (ic = 0; ic < 2; ic++) {
            vshift(ic, &links2, &m, &s0, &rho, &psi);
#if (SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3 <= 256)
            if (eoflg == 0) {
                blk_mres_gpu_pp<SAPBS0, SAPBS1, SAPBS2, SAPBS3, 0>
                    <<<dim3(1, NSAP0 * NSAP1 * NSAP2 * NSAP3 / 2, 1), NTHREAD_SAP>>>(mu, nmr, links2, m, s0, rho, psi);
            } else {
                blk_mres_gpu_pp<SAPBS0, SAPBS1, SAPBS2, SAPBS3, 1>
                    <<<dim3(1, NSAP0 * NSAP1 * NSAP2 * NSAP3 / 2, 1), NTHREAD_SAP>>>(mu, nmr, links2, m, s0, rho, psi);
            }
#else
            if (eoflg == 0) {
                blk_mres_gpu<SAPBS0, SAPBS1, SAPBS2, SAPBS3, 0>
                    <<<dim3(1, NSAP0 * NSAP1 * NSAP2 * NSAP3 / 2, 1), NTHREAD_SAP>>>(mu, nmr, links2, m, s0, rho, s2, psi);
            } else {
                blk_mres_gpu<SAPBS0, SAPBS1, SAPBS2, SAPBS3, 1>
                    <<<dim3(1, NSAP0 * NSAP1 * NSAP2 * NSAP3 / 2, 1), NTHREAD_SAP>>>(mu, nmr, links2, m, s0, rho, s2, psi);
            }
#endif
            vshift(-ic, &links2, &m, &s0, &rho, &psi);
            sap_com_gpu(ic, s0, rho, links);
        }
    }

    release_ws_gpu();

#if (SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3 > 256)
    if (isolv == 0 || SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3 > 512) { release_ws_gpu(); }
#endif
}
