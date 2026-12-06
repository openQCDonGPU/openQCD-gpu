/*******************************************************************************
*
* File time_Dops.cu
*
* Copyright (C) 2005, 2011-2013, 2016, 2018 Martin Luescher
*               2020 Antonio Rago, Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
 * Timing program for the GPU single- and double-precision Wilson-Dirac
 * applications.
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
#include <nvtx3/nvToolsExt.h>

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

    spinor **ps;
    spinor_dble **psd;
    FILE *flog = nullptr;
    spinor_field **psg;
    spinor_field_dble **psgd;
    double w2, w1;
    sw_parms_t swp;

    mpi_init_gpu(argc, argv);

    if (my_rank_gpu == 0) {
        char log_file[NAME_SIZE + 4];
        snprintf(log_file, sizeof(log_file), "%s.log", basename(argv[0]));
        flog = freopen(log_file, "w", stdout);
    }
    openqcd_print_startup_banner();
    check_machine();

    message("Timing of the GPU version of all the Dirac operators\n");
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

    swp = set_sw_parms(-0.0123);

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
    fflush(stdout);
    message("\n\nTest results\n\n");

    mu = 0.21;

    message("m0 = %.4e, csw = %.4e, cF = %.4e, cF' = %.4e\n\n", swp.m0, swp.csw, swp.cF[0], swp.cF[1]);

    random_sd(VOLUME, 1, psd[0], 1.0);
    bnd_sd2zero(ALL_PTS, psd[0]);

    assign_sd2s(VOLUME, 1, psd[0], ps[0]);

    double wt = 0.;

    int n;

    for (int eoflg = 0; eoflg < 2; eoflg++) {
        set_tm_parms(eoflg);

        copy_spinor2device_dble(psd[0], psgd[0]);

        n = 20;
        for (int j = 0; j < n; ++j) {
            Dw_dble_gpu(mu, psgd[0], psgd[1]);
        }

        n = 20;
        wt = 0.;
        while (wt < 5.0) {
            n *= 2;
            nvtxRangePushA("Dw double measure");

            w1 = MPI_Wtime();

            for (int j = 0; j < n; ++j) {
                Dw_dble_gpu(mu, psgd[0], psgd[1]);
                Dw_dble_gpu(mu, psgd[1], psgd[0]);
            }
            cudaDeviceSynchronize();

            w2 = MPI_Wtime();
            nvtxRangePop();

            wt = w2 - w1;
            MPI_Allreduce(MPI_IN_PLACE, &wt, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        }
        wt = (w2 - w1) / (2.0 * n);

        message("Timing double Dw (eoflag %d ) %.8e sec per site  %.8e sec %d Gflops (done over nint %d) \n", eoflg, wt,
                wt / VOLUME, (int)(1920.0 * VOLUME / (wt * 1.e9)), n);

        copy_spinor2device(ps[0], psg[0]);

        n = 20;
        for (int j = 0; j < n; ++j) {
            Dw_gpu(mu, psg[0], psg[1]);
        }

        n = 20;
        wt = 0.;
        while (wt < 5.0) {
            n *= 2;
            nvtxRangePushA("Dw measure");

            w1 = MPI_Wtime();
            for (int j = 0; j < n; ++j) {
                Dw_gpu(mu, psg[0], psg[1]);
                Dw_gpu(mu, psg[1], psg[0]);
            }

            cudaDeviceSynchronize();

            w2 = MPI_Wtime();
            nvtxRangePop();

            wt = w2 - w1;

            MPI_Allreduce(MPI_IN_PLACE, &wt, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        }

        wt = (w2 - w1) / (2.0 * n);

        message("Timing single Dw (eoflag %d ) %.8e sec per site  %.8e sec %d Gflops per MPI proc (done over nint %d) \n",
                eoflg, wt, wt / VOLUME, (int)(1920.0 * VOLUME / (wt * 1.e9)), n);
    }
    message("End of test\n");
    message("------------------\n\n");
    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    return 0;
}
