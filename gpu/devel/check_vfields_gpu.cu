
/*******************************************************************************
*
* File check_vfields_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Verifies allocation and initialization of the global CPU and GPU vector
* fields, including their fixed deflation-vector layout.
*
*
*******************************************************************************/

#define MAIN_PROGRAM

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <libgen.h>

extern "C" {
#include "random.h"
#include "flags.h"
#include "utils.h"
#include "lattice.h"
#include "vflds.h"
#include "global.h"
#include "linalg.h"
}
#include "gpu.h"
#include "utils_gpu.h"
#include "vfields_gpu.h"
#include "linalg_gpu.h"
#include "banner.h"

#define NFIELDS 7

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

    set_lat_parms(5.5, 1.0, 0, nullptr, 0, 1.534);
    print_lat_parms(0x2);

    read_bc_parms("Boundary conditions", 0x3);
    print_bc_parms(2);

    read_dfl_parms("Deflation subspace");

    print_dfl_parms(0x0);

    if (my_rank_gpu == 0) { fclose(fin); }
}

int main(int argc, char *argv[]) {
    int ie, k, i;
    int nb, nvec;
    complex **wv, **wv_cpu, **test, *test_storage, z;
    complex_dble **wvd, **wvd_cpu, **test_dble, *test_dble_storage, z_dble;
    FILE *flog = nullptr;
    qflt rqsm;
    double d;
    mpi_init_gpu(argc, argv);

    if (my_rank_gpu == 0) {
        char log_file[NAME_SIZE + 4];
        snprintf(log_file, sizeof(log_file), "%s.log", basename(argv[0]));
        flog = freopen(log_file, "w", stdout);
    }
    openqcd_print_startup_banner();
    check_machine();

    message("\n");
    message("Allocation and initialization of the GPU global vector fields\n");
    message("---------------------------------------------------------\n\n");

    read_test_infile(argc, argv);

    start_ranlux(0, 123456);

    nb = DFLVOLUME;
    nvec = Ns_GPU * (nb);
    ie = 0;
    int bs[4] = { DFLBS0, DFLBS1, DFLBS2, DFLBS3 };
    set_dfl_parms(bs, Ns_GPU);

    geometry_gpu();

    alloc_wv_gpu(NFIELDS);
    alloc_wvd_gpu(NFIELDS);
    wv = reserve_wv_gpu(NFIELDS);
    wvd = reserve_wvd_gpu(NFIELDS);
    for (k = 1; k < NFIELDS; k++) {
        if ((wv[k] - wv[0]) != (k * nvec)) { ie = 1; }
        if ((wvd[k] - wvd[0]) != (k * nvec)) { ie = 2; }
    }

    error_gpu(ie == 1, 1, "main [check_vfields_gpu.cu]", "Field addresses reserved by reserve_wv_gpu() are incorrect");
    error_gpu(ie == 2, 1, "main [check_vfields_gpu.cu]", "Field addresses reserved by wvd_reserve_gpu() are incorrect");

    release_wv_gpu();
    release_wvd_gpu();

    wv = vflds_gpu();
    wvd = vdflds_gpu();
    wvd_cpu = vdflds();
    wv_cpu = vflds();
    for (k = 1; k < NFIELDS; k++) {
        if ((wv[k] - wv[0]) != (k * Ns_GPU * DFLVOLUME)) { ie = 1; }

        if ((wvd[k] - wvd[0]) != (k * Ns_GPU * DFLVOLUME)) { ie = 2; }
    }
    error_gpu(ie == 1, 1, "main [check_vfields_gpu.cu]", "Field addresses reserved by vflds_gpu() are incorrect");
    error_gpu(ie == 2, 1, "main [check_vfields_gpu.cu]", "Field addresses reserved by vdflds_gpu() are incorrect");

    for (i = 0; i < Ns_GPU; i++) {
        random_vd(DFLVOLUME * Ns_GPU, 2, wvd_cpu[i], 1.0);
        random_v(DFLVOLUME * Ns_GPU, 2, wv_cpu[i], 1.0);
    }

    test_storage = (complex *)amalloc(DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(complex), 5);
    test_dble_storage = (complex_dble *)amalloc(DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(complex_dble), 6);

    test = (complex **)malloc(Ns_GPU * sizeof(complex *));
    test_dble = (complex_dble **)malloc(Ns_GPU * sizeof(complex_dble *));

    for (i = 0; i < Ns_GPU; i++) {
        test[i] = test_storage + i * DFLVOLUME * Ns_GPU;
        test_dble[i] = test_dble_storage + i * DFLVOLUME * Ns_GPU;
    }
    copy_vdflds2device(Ns_GPU, wvd_cpu, wvd[0]);

    complex_qflt res_cpu = vprod_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[0], wvd_cpu[0]);
    complex_dble res_gpu = vprod_dble_gpu(DFLVOLUME * Ns_GPU, 1, wvd[0], wvd[0]);
    double ncpu = sqrt((res_cpu.re.q[0]) * (res_cpu.re.q[0]) + (res_cpu.im.q[0]) * (res_cpu.im.q[0]));
    double ngpu = sqrt((res_gpu.re) * (res_gpu.re) + (res_gpu.im) * (res_gpu.im));

    double diff = sqrt((res_cpu.re.q[0] - res_gpu.re) * (res_cpu.re.q[0] - res_gpu.re) +
                       (res_cpu.im.q[0] - res_gpu.im) * (res_cpu.im.q[0] - res_gpu.im));
    message("Norm CPU %e Norm GPU %e Rel DIFF %e \nShould be 1.e-16 or so\n", ncpu, ngpu, diff / ncpu);
    error_root(diff / ncpu > 1.e-14, 1, "main [check_vfields_gpu.cu]", "Vector field double is not preserved");

    copy_vdflds2device(Ns_GPU, wvd_cpu, wvd[0]);

    copy_vdflds2host(Ns_GPU, wvd[0], test_dble);

    copy_vflds2device(Ns_GPU, wv_cpu, wv[0]);

    copy_vflds2host(Ns_GPU, wv[0], test);

    z.re = -1.0;
    z.im = 0.0;
    z_dble.re = -1.0;
    z_dble.im = 0.0;
    for (i = 0; i < Ns_GPU; i++) {
        mulc_vadd(DFLVOLUME * Ns_GPU, 2, wv_cpu[i], test[i], z);

        d = double(vnorm_square(DFLVOLUME * Ns_GPU, 1, wv_cpu[i]));
        error_root(d != 0.0, 1, "main [check8.c]", "Vector field is not preserved");

        mulc_vadd_dble(DFLVOLUME * Ns_GPU, 2, wvd_cpu[i], test_dble[i], z_dble);

        rqsm = vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i]);
        error_root(rqsm.q[0] != 0.0, 1, "main [check8.c]", "Vector field double is not preserved");
    }

    message("No errors detected\n\n");

    message("End of test\n");
    message("------------------\n\n");

    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    return 0;
}
