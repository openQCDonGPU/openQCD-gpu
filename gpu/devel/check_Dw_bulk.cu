
/*******************************************************************************
*
* File check_Dw_bulk.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* CPU/GPU regression check for the Wilson-Dirac operator on TEST_BLOCKS in
* single and double precision. The test compares GPU block results with the
* CPU block path for both twisted-mass settings and checks that input fields
* are not overwritten.
*
*******************************************************************************/
#define MAIN_PROGRAM

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <libgen.h>

extern "C" {
#include "su3.h"
#include "random.h"
#include "su3fcts.h"
#include "flags.h"
#include "utils.h"
#include "lattice.h"
#include "uflds.h"
#include "sflds.h"
#include "linalg.h"
#include "sw_term.h"
#include "dirac.h"
}
#include "gpu.h"
#include "sw_term_gpu.h"
#include "data_gpu.h"
#include "dirac_gpu.h"
#include "utils_gpu.h"
#include "linalg_gpu.h"
#include "linflds_gpu.h"
#include <cuda_runtime.h>
#include "global.h"
#include "banner.h"

static void read_test_infile(int argc, char *argv[]) {
    int ifile;

    FILE *fin = nullptr;
    if (my_rank_gpu == 0) {
        ifile = find_opt(argc, argv, "-i");
        error_root((ifile == 0), 1, "read_test_infile", "Syntax: -i <filename> ");

        fin = freopen(argv[ifile + 1], "r", stdin);
        error_root(fin == nullptr, 1, "read_test_infile", "Unable to open input file");
    }
    print_lattice_sizes();

    read_lat_parms("Lattice parameters", 0x2);
    print_lat_parms(0x2);

    read_bc_parms("Boundary conditions", 0x3);
    print_bc_parms(2);

    if (my_rank_gpu == 0) { fclose(fin); }
}

int main(int argc, char *argv[]) {
    block_t *b;
    int nb = 0, isw, vol, itm, ie, n;
    float mu, d, dmax;
    double dmu, dd, ddmax;
    spinor **ps;
    spinor_dble **psd;

    FILE *flog = nullptr;
    spinor_field **psg;
    spinor_field_dble **psgd;
    int nerr = 0;
    int bs[4];

    mpi_init_gpu(argc, argv);

    if (my_rank_gpu == 0) {
        char log_file[NAME_SIZE + 4];
        snprintf(log_file, sizeof(log_file), "%s.log", basename(argv[0]));
        flog = freopen(log_file, "w", stdout);
    }
    openqcd_print_startup_banner();
    check_machine();

    message("\n");
    message("Compare CPU and GPU version of Dw_blk operator\n");
    message("----------------------------------------\n\n");

    read_test_infile(argc, argv);

    start_ranlux(0, 1235);

    geometry_gpu();

    bs[0] = DFLBS0;
    bs[1] = DFLBS1;
    bs[2] = DFLBS2;
    bs[3] = DFLBS3;
    set_dfl_parms(bs, Ns_GPU);
    print_dfl_parms(0x0);

    alloc_bgr(TEST_BLOCKS);

    bs[0] = SAPBS0;
    bs[1] = SAPBS1;
    bs[2] = SAPBS2;
    bs[3] = SAPBS3;
    set_sap_parms(bs, 0, 1, 1);
    alloc_bgr(SAP_BLOCKS);
    print_sap_parms(0x3);

    alloc_ws(4);
    alloc_wsd(4);
    alloc_ws_gpu(2);
    alloc_wsd_gpu(2);

    ps = reserve_ws(4);
    psd = reserve_wsd(4);
    psg = reserve_ws_gpu(2);
    psgd = reserve_wsd_gpu(2);

    set_sw_parms(0.05);
    mu = 0.123f;
    dmu = 0.123;

    random_ud();
    set_ud_phase();
    sw_term(NO_PTS);

    assign_ud2u();
    assign_swd2sw();
    assign_ud2ubgr(SAP_BLOCKS);
    assign_swd2swbgr(SAP_BLOCKS, NO_PTS);

    copy_udflds2device();

    ucom_gpu();
    sw_term_gpu(NO_PTS);
    assign_swd2sw_gpu(NO_PTS);
    assign_ud2u_gpu();

    message("\n\nTest results\n\n");
    assign_ud2ubgr(TEST_BLOCKS);
    assign_swd2swbgr(TEST_BLOCKS, NO_PTS);

    b = blk_list(TEST_BLOCKS, &nb, &isw);
    vol = (*b).vol;

    for (itm = 0; itm < 2; itm++) {
        ie = 0;
        dmax = 0.0f;
        set_tm_parms(itm);

        message("Twisted-mass flag = %d\n", itm);

        int nrep = 10;
        for (; nrep > 0; nrep--) {
            random_s(VOLUME_TRD, 2, ps[0], 1.0f);
            random_s(VOLUME_TRD, 2, ps[2], 1.0f);
            bnd_s2zero(ALL_PTS, ps[0]);
            bnd_s2zero(ALL_PTS, ps[2]);

            copy_spinor2device(ps[0], psg[0]);
            Dw_blk_gpu(mu, psg[0], psg[1]);
            copy_spinor2host(psg[1], ps[1]);

            for (n = 0; n < nb; n++) {
                random_s(vol, 0, b[n].s[1], 1.0f);
                assign_s2sblk(TEST_BLOCKS, n, ALL_PTS, ps[0], 0);
                Dw_blk(TEST_BLOCKS, n, mu, 0, 1);
                assign_sblk2s(TEST_BLOCKS, n, ALL_PTS, 0, ps[2]);
                assign_sblk2s(TEST_BLOCKS, n, ALL_PTS, 1, ps[3]);
            }

            mulr_spinor_add(VOLUME_TRD, 2, ps[0], ps[2], -1.0f);
            mulr_spinor_add(VOLUME_TRD, 2, ps[1], ps[3], -1.0f);
            if (unorm(VOLUME_TRD, 3, ps[0]) != 0.0f) {
                ie = 1;
                printf("UUU %e\n", unorm(VOLUME_TRD, 3, ps[0]));
            }

            d = unorm(VOLUME_TRD, 3, ps[1]) / unorm(VOLUME_TRD, 3, ps[3]);

            if (d > dmax) { dmax = d; }
        }

        error_gpu(ie, 1, "main [check_Dw_bulk.c]", "Dw_blk() changes the fields where it should not");

        message("The maximal relative deviations are:\n\n");
        message("Dw_blk_gpu():               %.10e\n\n", dmax);

        error_root(dmax > 1.e-6, 1, "main [check_Dw_bulk_gpu.cu]", " Relative deviation to big.");
    }

    for (itm = 0; itm < 2; itm++) {
        ie = 0;
        ddmax = 0.0;
        set_tm_parms(itm);

        message("Twisted-mass flag = %d\n", itm);

        int nrep = 10;
        for (; nrep > 0; nrep--) {
            random_sd(VOLUME_TRD, 1, psd[0], 1.0);
            random_sd(VOLUME_TRD, 1, psd[2], 1.0);
            bnd_sd2zero(ALL_PTS, psd[0]);
            bnd_sd2zero(ALL_PTS, psd[2]);

            assign_sd2s(VOLUME_TRD, 1, psd[0], ps[0]);
            assign_sd2s(VOLUME_TRD, 1, psd[2], ps[2]);

            copy_spinor2device_dble(psd[0], psgd[0]);
            Dw_blk_dble_gpu(dmu, psgd[0], psgd[1]);
            copy_spinor2host_dble(psgd[1], psd[1]);

            copy_spinor2device(ps[0], psg[0]);
            Dw_blk_gpu(mu, psg[0], psg[1]);
            copy_spinor2host(psg[1], ps[1]);

            for (n = 0; n < nb; n++) {
                random_sd(vol, 0, b[n].sd[1], 1.0);
                assign_sd2sdblk(TEST_BLOCKS, n, ALL_PTS, psd[0], 0);
                assign_swd2swdblk(TEST_BLOCKS, n);
                assign_ud2udblk(TEST_BLOCKS, n);

                Dw_blk_dble(TEST_BLOCKS, n, dmu, 0, 1);
                assign_sdblk2sd(TEST_BLOCKS, n, ALL_PTS, 0, psd[2]);
                assign_sdblk2sd(TEST_BLOCKS, n, ALL_PTS, 1, psd[3]);
            }

            mulr_spinor_add_dble(VOLUME_TRD, 2, psd[0], psd[2], -1.0);
            mulr_spinor_add_dble(VOLUME_TRD, 2, psd[1], psd[3], -1.0);
            if (unorm_dble(VOLUME_TRD, 3, psd[0]) != 0.0) { ie = 1; }

            dd = unorm_dble(VOLUME_TRD, 3, psd[1]) / (unorm_dble(VOLUME_TRD, 3, psd[3]));
            if (dd > ddmax) { ddmax = dd; }
        }

        error_gpu(ie, 1, "main [check_Dw_bulk.c]", "Dw_blk_dble_gpu() changes the fields where it should not");

        message("The maximal relative deviations are:\n\n");
        message("Dw_blk_dble_gpu():               %1.10e\n\n", ddmax);
        error_root(ddmax > 1.e-14, 1, "main [check_Dw_bulk_gpu.cu]", " Relative deviation to big.");
    }

    message("\nTest successfully completed.\n");
    message("End of test\n");
    message("------------------\n\n");

    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    return nerr;
}
