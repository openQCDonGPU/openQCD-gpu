
/*******************************************************************************
*
* File check_frc0.cu
*
 * based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
 * Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
 *
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* CPU/GPU regression check for the gauge action and gauge-force generation.
* The device force is copied to pinned host storage and compared with the CPU
* odd-site force representation in the matching global-site ordering.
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
#include "tcharge.h"
#include "forces.h"
#include "dirac.h"
#include "mdflds.h"
}
#include "uflds_gpu.h"
#include "gpu_geometry.cuh"

#include "data_gpu.h"
#include "forces_gpu.h"
#include "dirac_gpu.h"
#include "utils_gpu.h"
#include <cuda_runtime.h>
#include "global.h"
#include "gpu.h"
#include "uflds_gpu.h"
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
    FILE *flog = nullptr;
    int nerr = 0;
    mpi_init_gpu(argc, argv);

    if (my_rank_gpu == 0) {
        char log_file[NAME_SIZE + 4];
        snprintf(log_file, sizeof(log_file), "%s.log", basename(argv[0]));
        flog = freopen(log_file, "w", stdout);
    }
    openqcd_print_startup_banner();
    check_machine();

    message("\n");
    message("Compare CPU and GPU version of the gauge force\n");
    message("----------------------------------------\n\n");

    read_test_infile(argc, argv);

    geometry_gpu();

    start_ranlux(0, 12345);

    random_ud();

    set_bc();
    set_ud_phase();
    copy_udflds2device();

    ucom_gpu();
    bstap_com_gpu();
    qflt plaq = action0(1);
    qflt plaq_g = action0_gpu(1);
    scl_qflt(-1, plaq.q);
    add_qflt(plaq.q, plaq_g.q, plaq_g.q);

    double diff = fabs(plaq_g.q[0]);

    message("Action CPU vs GPU abs %e rel %e \n", fabs(diff), diff / fabs(plaq.q[0]));
    message("\n(should be less than 1*10^(-12) or so)\n\n");

    error_gpu(diff / fabs(plaq.q[0]) > 1.e-10, 1, "check_frc0", "Action do not match  rel %e abs %e",
              plaq_g.q[0] / fabs(plaq.q[0]), plaq_g);

    double *ff;

    force0_gpu(1.2);
    cudaMallocHost(&ff, 8 * sizeof(double) * VOLUME);
    force0(1.2);

    frc_t frc = get_force_field();
    su3_alg_dble *frcc = mdflds()->frc;

    for (int n = 0; n < 4; n++) {
        cudaMemcpy(ff, frc.f[n], 8 * sizeof(double) * VOLUME, cudaMemcpyDeviceToHost);
        int x0, x1, x2, x3;
        double dev = 0, d, norm = 0;
        for (x0 = 0; x0 < L0; x0++) {
            for (x1 = 0; x1 < L1; x1++) {
                for (x2 = 0; x2 < L2; x2++) {
                    for (x3 = 0; x3 < L3; x3++) {
                        if ((x0 + x1 + x2 + x3) % 2 == 0) { continue; }
                        int i = ipt[x0 * L1 * L2 * L3 + x1 * L2 * L3 + x2 * L3 + x3];
                        int j = index_global(x0, x1, x2, x3);
                        double *f1 = &(frcc[8 * (i - VOLUME / 2) + 2 * n].c1);
                        double *f2 = ff + j;
                        for (int k = 0; k < 8; k++) {
                            d = f1[k] - f2[k * VOLUME];
                            dev += d * d;
                            if (d * d > 1.e-12) { nerr++; }
                            norm += f2[k * VOLUME] * f2[k * VOLUME];
                        }
                    }
                }
            }
        }

        global_dsum(&dev, 1);
        global_dsum(&norm, 1);
        message("Relative deviation of the force in dir %d %e\n", n, sqrt(dev / norm));
        error_gpu(sqrt(fabs(dev / norm)) > 1.e-10, 1, "check9", "Ftensor mismatch");
    }

    error_gpu(nerr != 0, 1, "check_frc0", "Forces do not match within the relative precision of 1.e-10)");

    message("End of test\n");
    message("------------------\n\n");

    if (my_rank_gpu == 0) { fclose(flog); }
    mpi_finalize_gpu();
    return nerr;
}
