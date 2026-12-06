
/*******************************************************************************
*
* File check1.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* CPU/GPU regression check for the plaquette, field-strength tensor and
* clover Pauli matrices. Device fields are copied to pinned host storage and
* compared in their matching global-site layout.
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
#include "linalg.h"
#include "sw_term.h"
#include "tcharge.h"
}
#include "data_gpu.h"
#include "sw_term_gpu.h"
#include "dirac_gpu.h"
#include "forces_gpu.h"
#include "utils_gpu.h"
#include "gpu_geometry.cuh"
#include <cuda_runtime.h>
#include "gpu.h"
#include "global.h"
#include "tcharge_gpu.h"
#include "banner.h"

static pauli_field_dble *pli_host = nullptr;
static pauli_field_dble *pli = nullptr;
static int init_host = 0;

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

static void alloc_pauli_host() {
    cudaError_t err;

    if (init_host != 0) { exit(21); }
    init_host = 1;

    err = cudaMallocHost((void **)&pli_host, 2 * VOLUME * sizeof(pauli_dble));
    error_check(err);
}

static void check_dpauli_on_host(void) {
    int ix1, ix0, k, x[4];
    pauli_dble *sw, ms_up, ms_dn;
    cudaError_t err;

    sw = swdfld();

    alloc_pauli_host();

    err = cudaMemcpy(pli_host, pli, 2 * VOLUME * sizeof(pauli_dble), cudaMemcpyDeviceToHost);
    error_check(err);
    message(" \nComparing the Pauli matrices\n");

    double dev = 0, norm = 0;
    for (x[0] = 0; x[0] < L0; x[0]++) {
        for (x[1] = 0; x[1] < L1; x[1]++) {
            for (x[2] = 0; x[2] < L2; x[2]++) {
                for (x[3] = 0; x[3] < L3; x[3]++) {
                    ix0 = ipt[x[3] + L3 * x[2] + L2 * L3 * x[1] + L1 * L2 * L3 * x[0]];
                    ix1 = index_global(x[0], x[1], x[2], x[3]);

                    ms_up = sw[2 * ix0];
                    ms_dn = sw[2 * ix0 + 1];

                    for (k = 0; k < 36; k++) {
                        dev += pow(pli_host[k * VOLUME + ix1] - ms_up.u[k], 2);
                    }

                    for (k = 0; k < 36; k++) {
                        norm += pow(ms_up.u[k], 2);
                    }

                    for (k = 0; k < 36; k++) {
                        dev += pow(pli_host[(k + 36) * VOLUME + ix1] - ms_dn.u[k], 2);
                    }

                    for (k = 0; k < 36; k++) {
                        norm += pow(ms_dn.u[k], 2);
                    }
                }
            }
        }
    }

    global_dsum(&dev, 1);
    global_dsum(&norm, 1);
    message("Relative deviation %e\n", sqrt(dev / norm));
    message("(should be less than 1*10^(-12) or so)\n\n");

    error_root(sqrt(dev / norm) > 1.e-10, 1, "check_sw_on_host() [pauli-dble_gpu.cu]", "Deviation in SW too large");
}

int main(int argc, char *argv[]) {
    FILE *flog = nullptr;

    mpi_init_gpu(argc, argv);

    if (my_rank_gpu == 0) {
        char log_file[NAME_SIZE + 4];
        snprintf(log_file, sizeof(log_file), "%s.log", basename(argv[0]));
        flog = freopen(log_file, "w", stdout);
    }
    openqcd_print_startup_banner();
    check_machine();

    message("\n");
    message("Compare CPU and GPU version of the F tensor and Pauli matrices\n");
    message("----------------------------------------\n\n");

    read_test_infile(argc, argv);

    geometry_gpu();

    start_ranlux(0, 12345);

    alloc_wsd(3);
    alloc_ws(3);
    alloc_wsd_gpu(2);
    alloc_ws_gpu(2);

    set_sw_parms(-0.0123);

    random_ud();
    su3_dble *u = udfld();
    int ii[4];
    plaq_uidx(0, ipt[(L0 - 1) * L1 * L2 * L3], ii);

    set_ud_phase();

    assign_ud2u();

    copy_udflds2device();

    ucom_gpu();
    double plaq = plaq_sum_dble(1);
    double plaq_g = plaq_sum_dble_gpu(1);

    message("\nComparing plaq CPU vs GPU %e ", (plaq - plaq_g) / plaq);
    message("\n(should be less than 1*10^(-12) or so)\n\n");
    error_gpu(fabs(plaq - plaq_g) > 1.e-10, 1, "check_f0", "Plaquettes do not match %e %e", plaq, plaq_g);

    u3_alg_dble **fh;
    double *ff;
    ft_dble_t fd;

    fd = ftensor_gpu();
    cudaMallocHost(&ff, 9 * sizeof(double) * VOLUME);
    fh = ftensor();
    message(" \nComparing the Ftensor\n");

    for (int n = 0; n < 6; n++) {
        cudaMemcpy(ff, fd.f[n], 9 * sizeof(double) * VOLUME, cudaMemcpyDeviceToHost);
        int x0, x1, x2, x3;
        double dev = 0, d, nn, norm = 0;
        for (x0 = 0; x0 < L0; x0++) {
            for (x1 = 0; x1 < L1; x1++) {
                for (x2 = 0; x2 < L2; x2++) {
                    for (x3 = 0; x3 < L3; x3++) {
                        int i = ipt[x0 * L1 * L2 * L3 + x1 * L2 * L3 + x2 * L3 + x3];
                        int j = index_global(x0, x1, x2, x3);
                        double *f1 = &(fh[n][i].c1);
                        double *f2 = ff + j;
                        for (int k = 0; k < 9; k++) {
                            d = f1[k] - f2[k * VOLUME];
                            dev += d * d;
                            norm += f2[k * VOLUME] * f2[k * VOLUME];
                        }
                    }
                }
            }
        }
        d = dev;
        nn = norm;
        global_dsum(&d, 1);
        global_dsum(&nn, 1);

        message("Relative deviation on dir %d %e\n", n, sqrt(d / nn));
        error_gpu(sqrt(fabs(d / nn)) > 1.e-10, 1, "check_F0", "Ftensor mismatch");
    }
    message("(should be less than 1*10^(-12) or so)\n\n");

    sw_term(NO_PTS);
    sw_term_gpu(NO_PTS);
    pli = swdfld_gpu();
    check_dpauli_on_host();

    message("End of test\n");
    message("------------------\n\n");
    if (my_rank_gpu == 0) { fclose(flog); }
    mpi_finalize_gpu();
    return 0;
}
