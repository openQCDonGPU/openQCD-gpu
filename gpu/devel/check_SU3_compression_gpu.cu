
/*******************************************************************************
*
* File check_SU3_compression_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Regression check for the mapping from the CPU plaquette-indexed gauge field
* to the GPU double-precision link layout. It compares every local link
* component after the CPU-to-device transfer and globally reduces the largest
* component-wise deviation.
*
*******************************************************************************/
#define MAIN_PROGRAM

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <libgen.h>
#include <bits/stdc++.h>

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
#include "access_gpu.cuh"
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

static double max_su3_dble_difference(su3_dble *u1, su3_dble *u2) {
    return std::max({ std::abs(u1->c12.re - u2->c12.re), std::abs(u1->c12.im - u2->c12.im), std::abs(u1->c13.re - u2->c13.re),
                      std::abs(u1->c13.im - u2->c13.im), std::abs(u1->c21.re - u2->c21.re), std::abs(u1->c21.im - u2->c21.im),
                      std::abs(u1->c22.re - u2->c22.re), std::abs(u1->c22.im - u2->c22.im), std::abs(u1->c23.re - u2->c23.re),
                      std::abs(u1->c23.im - u2->c23.im), std::abs(u1->c31.re - u2->c31.re), std::abs(u1->c31.im - u2->c31.im),
                      std::abs(u1->c32.re - u2->c32.re), std::abs(u1->c32.im - u2->c32.im), std::abs(u1->c33.re - u2->c33.re),
                      std::abs(u1->c33.im - u2->c33.im) });
}

int main(int argc, char *argv[]) {
    FILE *flog = nullptr;
    int nerr = 0;
    int x[4], ix0, ix1, ip[4];

    mpi_init_gpu(argc, argv);

    if (my_rank_gpu == 0) {
        char log_file[NAME_SIZE + 4];
        snprintf(log_file, sizeof(log_file), "%s.log", basename(argv[0]));
        flog = freopen(log_file, "w", stdout);
    }
    openqcd_print_startup_banner();
    check_machine();

    message("Comparing circular transformation of the gauge field against the compression\n");
    message("----------------------------------------\n\n");

    read_test_infile(argc, argv);

    start_ranlux(0, 1235);

    geometry_gpu();

    set_sw_parms(-0.0123);

    random_ud();
    set_ud_phase();
    sw_term(NO_PTS);
    assign_ud2u();
    assign_swd2sw();
    copy_udflds2device();
    ucom_gpu();
    assign_ud2u_gpu();

    links_dble_t lt = get_links_dble_host();

    su3_dble u, *ud = udfld(), uu;
    double maxn = 0.;

    for (x[0] = 0; x[0] < L0; x[0]++) {
        for (x[1] = 0; x[1] < L1; x[1]++) {
            for (x[2] = 0; x[2] < L2; x[2]++) {
                for (x[3] = 0; x[3] < L3; x[3]++) {
                    ix0 = ipt[x[3] + L3 * x[2] + L2 * L3 * x[1] + L1 * L2 * L3 * x[0]];
                    ix1 = index_global(x[0], x[1], x[2], x[3]);

                    plaq_uidx(0, ix0, ip);
                    uu = ud[ip[0]];
                    loadSU3T<su3_field_dble, su3_dble, VOLUME>(ix1, lt.u[0], &u);
                    maxn = std::max({ maxn, max_su3_dble_difference(&uu, &u) });

                    uu = ud[ip[2]];
                    loadSU3T<su3_field_dble, su3_dble, VOLUME>(ix1, lt.u[1], &u);
                    maxn = std::max({ maxn, max_su3_dble_difference(&uu, &u) });

                    plaq_uidx(1, ix0, ip);
                    uu = ud[ip[2]];
                    loadSU3T<su3_field_dble, su3_dble, VOLUME>(ix1, lt.u[2], &u);
                    maxn = std::max({ maxn, max_su3_dble_difference(&uu, &u) });

                    plaq_uidx(2, ix0, ip);
                    uu = ud[ip[2]];
                    loadSU3T<su3_field_dble, su3_dble, VOLUME>(ix1, lt.u[3], &u);
                    maxn = std::max({ maxn, max_su3_dble_difference(&uu, &u) });
                }
            }
        }
    }

    global_dsum(&maxn, 1);
    message("\n\nTest results\n\n");
    message("Max deviation %.12e \nShould be 1e-14 or so\n", maxn);

    if (maxn < 1.e-12) {
        message("\nTest successfully completed.\n\n");
    } else {
        message("\nTest failed.\n\n");
        nerr++;
    }
    message("End of test\n");
    message("------------------\n\n");

    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    return nerr;
}
