
/*******************************************************************************
*
* File check_sw_term_gpu.cu
*
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* CPU/GPU regression check for the single- and double-precision SW fields.
* It copies device Pauli components to host storage in the GPU field layout
* and compares them with the corresponding CPU fields.
*
*
*******************************************************************************/

#define MAIN_PROGRAM

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <libgen.h>

extern "C" {
#include "su3.h"
#include "random.h"
#include "flags.h"
#include "utils.h"
#include "lattice.h"
#include "archive.h"
#include "uflds.h"
#include "sflds.h"
#include "vflds.h"
#include "linalg.h"
#include "dirac.h"
#include "dfl.h"
#include "global.h"
#include "little.h"
#include "sw_term.h"
}
#include "gpu.h"
#include "sw_term_gpu.h"
#include "utils_gpu.h"
#include "vfields_gpu.h"
#include "dfl_gpu.h"
#include "uflds_gpu.h"
#include <cuda_runtime.h>
#include "linalg_gpu.h"
#include "linflds_gpu.h"
#include "gpu_geometry.cuh"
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

#define _pauli_sub_assign(r, s)       \
    for (int _i = 0; _i < 36; _i++) { \
        (r).u[_i] -= (s).u[_i];       \
    }

template <typename TF> static double unorm_pauli(int size, TF *w) {
    double unorm = 0., tmp, ret;
    for (int i = 0; i < size; i++) {
        for (int j = 0; j < 36; j++) {
            tmp = w[i].u[j];
            tmp = sqrt(tmp * tmp);
            if (unorm < tmp) { unorm = tmp; }
        }
    }

    MPI_Allreduce(&unorm, &ret, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    return ret;
}

void copy_swfld2host(pauli *host_storage) {
    cudaError_t err;
    pauli_field *pauli_host, *pauli_device;

    pauli_device = swfld_gpu();
    pauli_host = (pauli_field *)malloc(2 * VOLUME * sizeof(pauli));

    err = cudaMemcpy(pauli_host, pauli_device, 2 * VOLUME * sizeof(pauli), cudaMemcpyDeviceToHost);
    error_check(err);

    int x[4], ix0, ix1;

    for (x[0] = 0; x[0] < L0; x[0]++) {
        for (x[1] = 0; x[1] < L1; x[1]++) {
            for (x[2] = 0; x[2] < L2; x[2]++) {
                for (x[3] = 0; x[3] < L3; x[3]++) {
                    ix0 = ipt[x[3] + L3 * x[2] + L2 * L3 * x[1] + L1 * L2 * L3 * x[0]];
                    ix1 = index_global(x[0], x[1], x[2], x[3]);

                    for (int i = 0; i < 36; i++) {
                        host_storage[2 * ix0].u[i] = pauli_host[i * VOLUME + ix1];
                    }

                    for (int i = 0; i < 36; i++) {
                        host_storage[2 * ix0 + 1].u[i] = pauli_host[(i + 36) * VOLUME + ix1];
                    }
                }
            }
        }
    }
    free(pauli_host);
}

void copy_swdfld2host(pauli_dble *host_storage) {
    cudaError_t err;
    pauli_field_dble *pauli_host, *pauli_device;

    pauli_device = swdfld_gpu();
    pauli_host = (pauli_field_dble *)malloc(2 * VOLUME * sizeof(pauli_dble));

    err = cudaMemcpy(pauli_host, pauli_device, 2 * VOLUME * sizeof(pauli_dble), cudaMemcpyDeviceToHost);
    error_check(err);

    int x[4], ix0, ix1;

    for (x[0] = 0; x[0] < L0; x[0]++) {
        for (x[1] = 0; x[1] < L1; x[1]++) {
            for (x[2] = 0; x[2] < L2; x[2]++) {
                for (x[3] = 0; x[3] < L3; x[3]++) {
                    ix0 = ipt[x[3] + L3 * x[2] + L2 * L3 * x[1] + L1 * L2 * L3 * x[0]];
                    ix1 = index_global(x[0], x[1], x[2], x[3]);

                    for (int i = 0; i < 36; i++) {
                        host_storage[2 * ix0].u[i] = pauli_host[i * VOLUME + ix1];
                    }

                    for (int i = 0; i < 36; i++) {
                        host_storage[2 * ix0 + 1].u[i] = pauli_host[(i + 36) * VOLUME + ix1];
                    }
                }
            }
        }
    }
    free(pauli_host);
}

int main(int argc, char *argv[]) {
    double m0;
    FILE *flog = nullptr;

    lat_parms_t lat;

    mpi_init_gpu(argc, argv);

    if (my_rank_gpu == 0) {
        char log_file[NAME_SIZE + 4];
        snprintf(log_file, sizeof(log_file), "%s.log", basename(argv[0]));
        flog = freopen(log_file, "w", stdout);
    }
    openqcd_print_startup_banner();
    check_machine();

    message("\n");
    message("Check the generation of the sw field \n");
    message("----------------------------------------------------\n\n");

    read_test_infile(argc, argv);

    start_ranlux(0, 1234);
    geometry_gpu();

    init_linalg_gpu();

    lat = lat_parms();
    m0 = lat.m0[0];
    set_sw_parms(m0);

    random_ud();

    set_ud_phase();

    pauli_dble *paulid_storagegpu;
    pauli_dble *paulid_cpu;

    pauli *pauli_storagegpu;
    pauli *pauli_cpu;

    paulid_storagegpu = (pauli_dble *)malloc(2 * VOLUME * sizeof(pauli_dble));
    pauli_storagegpu = (pauli *)paulid_storagegpu;

    assign_ud2u();
    paulid_cpu = swdfld();
    pauli_cpu = swfld();

    copy_udflds2device();

    print_flags();
    ucom_gpu();

    double diff;

    message("Comparing sw field  inverted on ALL_PTS\n");
    sw_term(ALL_PTS);
    sw_term_gpu(ALL_PTS);

    message("Double field\n");
    copy_swdfld2host(paulid_storagegpu);
    for (int j = 0; j < 2 * VOLUME; j++) {
        _pauli_sub_assign(paulid_storagegpu[j], paulid_cpu[j]);
    }
    diff = unorm_pauli<pauli_dble>(2 * VOLUME, paulid_storagegpu) / unorm_pauli<pauli_dble>(2 * VOLUME, paulid_cpu);
    message("Max infinity norm difference %.10e \nShould be 10^-15 or so\n\n", diff);
    error_gpu(diff > 1.e-13, 1, "check_sw_term", "Too large deviation in sw_check for ALL_PTS");

    message("Float field\n");
    assign_swd2sw();
    assign_swd2sw_gpu(ALL_PTS);
    copy_swfld2host(pauli_storagegpu);
    for (int j = 0; j < 2 * VOLUME; j++) {
        _pauli_sub_assign(pauli_storagegpu[j], pauli_cpu[j]);
    }
    diff = unorm_pauli<pauli>(2 * VOLUME, pauli_storagegpu) / unorm_pauli<pauli>(2 * VOLUME, pauli_cpu);
    message("Max infinity norm difference %.10e\nShould be 10^-10 or so\n\n", diff);
    error_gpu(diff > 1.e-7, 1, "check_sw_term", "Too large deviation in sw_check for ALL_PTS");

    message("Comparing sw field dble inverted on ODD_PTS\n");
    sw_term(ODD_PTS);
    sw_term_gpu(ODD_PTS);

    message("Double field\n");
    copy_swdfld2host(paulid_storagegpu);
    for (int j = 0; j < 2 * VOLUME; j++) {
        _pauli_sub_assign(paulid_storagegpu[j], paulid_cpu[j]);
    }
    diff = unorm_pauli<pauli_dble>(2 * VOLUME, paulid_storagegpu) / unorm_pauli<pauli_dble>(2 * VOLUME, paulid_cpu);
    message("Max infinity norm difference %.10e \nShould be 10^-15 or so\n\n", diff);
    error_gpu(diff > 1.e-13, 1, "check_sw_term", "Too large deviation in sw_check for ODD_PTS");

    message("Float field\n");
    assign_swd2sw();
    assign_swd2sw_gpu(ODD_PTS);
    copy_swfld2host(pauli_storagegpu);
    for (int j = 0; j < 2 * VOLUME; j++) {
        _pauli_sub_assign(pauli_storagegpu[j], pauli_cpu[j]);
    }
    diff = unorm_pauli<pauli>(2 * VOLUME, pauli_storagegpu) / unorm_pauli<pauli>(2 * VOLUME, pauli_cpu);
    message("Max infinity norm difference %.10e\nShould be 10^-10 or so\n\n", diff);
    error_gpu(diff > 1.e-7, 1, "check_sw_term", "Too large deviation in sw_check for ODD_PTS");

    message("Comparing sw field dble inverted on NO_PTS\n");
    sw_term(NO_PTS);
    sw_term_gpu(NO_PTS);

    message("Double field\n");
    copy_swdfld2host(paulid_storagegpu);
    for (int j = 0; j < 2 * VOLUME; j++) {
        _pauli_sub_assign(paulid_storagegpu[j], paulid_cpu[j]);
    }
    diff = unorm_pauli<pauli_dble>(2 * VOLUME, paulid_storagegpu) / unorm_pauli<pauli_dble>(2 * VOLUME, paulid_cpu);
    message("Max infinity norm difference %.10e \nShould be 10^-15 or so\n\n", diff);
    error_gpu(diff > 1.e-13, 1, "check_sw_term", "Too large deviation in sw_check for NO_PTS");

    message("Float field\n");
    assign_swd2sw();
    assign_swd2sw_gpu(NO_PTS);
    copy_swfld2host(pauli_storagegpu);
    for (int j = 0; j < 2 * VOLUME; j++) {
        _pauli_sub_assign(pauli_storagegpu[j], pauli_cpu[j]);
    }
    diff = unorm_pauli<pauli>(2 * VOLUME, pauli_storagegpu) / unorm_pauli<pauli>(2 * VOLUME, pauli_cpu);
    message("Max infinity norm difference %.10e\nShould be 10^-10 or so\n\n", diff);
    error_gpu(diff > 1.e-7, 1, "check_sw_term", "Too large deviation in sw_check for NO_PTS");

    message("End of test\n");
    message("------------------\n\n");

    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    return 0;
}
