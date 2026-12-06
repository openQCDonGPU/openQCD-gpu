
/*******************************************************************************
*
* File check_Dw.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* CPU/GPU regression check for the full-lattice Wilson-Dirac operator in
* single and double precision. The test uses random boundary-zero spinors,
* tests both twisted-mass parity settings.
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
#include "data_gpu.h"
#include "linflds_gpu.h"
#include "sw_term_gpu.h"
#include "dirac_gpu.h"
#include "utils_gpu.h"
#include <cuda_runtime.h>
#include "global.h"
#include "gpu.h"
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
    float mu;

    double d, dn;
    spinor **ps;
    spinor_dble **psd;
    FILE *flog = nullptr;
    spinor_field **psg;
    spinor_field_dble **psgd;
    int nerr = 0;

    mpi_init_gpu(argc, argv);

    if (my_rank_gpu == 0) {
        char log_file[NAME_SIZE + 4];
        snprintf(log_file, sizeof(log_file), "%s.log", basename(argv[0]));
        flog = freopen(log_file, "w", stdout);
    }
    openqcd_print_startup_banner();
    check_machine();

    message("Compare CPU and GPU version of Dirac operator\n");
    message("----------------------------------------\n\n");

    read_test_infile(argc, argv);

    start_ranlux(0, 1235);

    geometry_gpu();

    alloc_wsd(3);
    alloc_ws(3);
    alloc_wsd_gpu(2);
    alloc_ws_gpu(2);

    ps = reserve_ws(3);
    psd = reserve_wsd(3);
    psg = reserve_ws_gpu(2);
    psgd = reserve_wsd_gpu(2);

    set_sw_parms(-0.0123);

    random_ud();
    set_ud_phase();
    sw_term(NO_PTS);
    assign_ud2u();
    assign_swd2sw();
    copy_udflds2device();
    ucom_gpu();
    sw_term_gpu(NO_PTS);
    assign_ud2u_gpu();
    assign_swd2sw_gpu(NO_PTS);

    message("\n\nTest results\n\n");

    int nrep = 1;
    mu = 0.21;

    for (int eoflg = 0; eoflg < 2; eoflg++) {
        double dmax = 0, dnorm = 0;
        for (int irep = 0; irep < nrep; irep++) {
            set_tm_parms(eoflg);

            random_sd(VOLUME, 1, psd[0], 1.0);
            bnd_sd2zero(ALL_PTS, psd[0]);

            assign_sd2s(VOLUME, 0, psd[0], ps[0]);
            Dw(mu, ps[0], ps[1]);
            copy_spinor2device(ps[0], psg[0]);

            Dw_gpu(mu, psg[0], psg[1]);
            cudaDeviceSynchronize();

            copy_spinor2host(psg[1], ps[2]);

            mulr_spinor_add(VOLUME, 1, ps[2], ps[1], -1.0f);
            dn = unorm(VOLUME, 1, ps[1]);
            d = unorm(VOLUME, 1, ps[2]) / dn;
            if (d > dmax) {
                dmax = d;
                dnorm = dn;
            }
        }

        message("Single precision \n Max relative difference [ eoflag = %d ]  = %.2e [ nrep = %d] [norm=%.2e]\n", eoflg, dmax,
                nrep, dnorm);

        if (my_rank_gpu == 0) {
            if (dmax > 1.e-6) { nerr++; }
        }
    }

    message("\n(should be less than 1*10^(-6) or so)\n\n");

    for (int eoflg = 0; eoflg < 2; eoflg++) {
        set_tm_parms(eoflg);
        double dmax = 0, dnorm = 0;

        for (int irep = 0; irep < nrep; irep++) {
            Dw_dble(mu, psd[0], psd[1]);

            copy_spinor2device_dble(psd[0], psgd[0]);

            Dw_dble_gpu(mu, psgd[0], psgd[1]);

            copy_spinor2host_dble(psgd[1], psd[2]);

            mulr_spinor_add_dble(VOLUME, 3, psd[2], psd[1], -1.0f);
            dn = unorm_dble(VOLUME, 3, psd[1]);
            d = unorm_dble(VOLUME, 3, psd[2]) / dn;
            if (d > dmax) {
                dmax = d;
                dnorm = dn;
            }
        }
        if (my_rank_gpu == 0) {
            if (dmax > 1.e-13) { nerr++; }
        }

        message("Double precision \n Max relative difference [ eoflag = %d ]  = %.2e [ nrep = %d] [maxnorm=%.2e]\n", eoflg,
                dmax, nrep, dnorm);
    }

    message("\n(should be less than 1*10^(-14) or so)\n\n");

    if (nerr == 0) {
        message("\nTest successfully completed.\n\n");
    } else {
        message("\nTest failed.\n\n");
    }
    message("End of test\n");
    message("------------------\n\n");

    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    return nerr;
}
