
/*******************************************************************************
 *
 * File check_dfl_subspace.cu
 *
 * based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
 * Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
 *
 * This software is distributed under the terms of the GNU General Public
 * License (GPL)
 *
 * CPU/GPU regression check for deflation-subspace generation and the spinor
 * to little-vector conversion routines.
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
}
#include "gpu.h"
#include "utils_gpu.h"
#include "vfields_gpu.h"
#include "dfl_gpu.h"
#include "uflds_gpu.h"
#include "sw_term_gpu.h"
#include "linflds_gpu.h"

#include "gpu_geometry.cuh"
#include <cuda_runtime.h>
#include "linalg_gpu.h"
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

    set_lat_parms(5.5, 1.0, 0, nullptr, 0, 1.534);
    print_lat_parms(0x2);

    read_bc_parms("Boundary conditions", 0x3);
    print_bc_parms(2);

    read_dfl_parms("Deflation subspace");
    read_dfl_pro_parms("Deflation projection");
    read_dfl_gen_parms("Deflation subspace generation");
    print_dfl_parms(0x0);

    if (my_rank_gpu == 0) { fclose(fin); }
}

int main(int argc, char *argv[]) {
    int icheck;
    double d;
    float f, f1;
    FILE *flog = nullptr;

    spinor **ps;
    spinor_field **ps_gpu;

    complex **test, **test_gpu, **test_hgpu, *test_hgpu_storage, z;

    int i;

    z.re = -1.0;
    z.im = 0.;

    mpi_init_gpu(argc, argv);

    if (my_rank_gpu == 0) {
        char log_file[NAME_SIZE + 4];
        snprintf(log_file, sizeof(log_file), "%s.log", basename(argv[0]));
        flog = freopen(log_file, "w", stdout);
    }
    openqcd_print_startup_banner();
    check_machine();

    message("Check dfl subspace generation\n");
    message("----------------------------------------------------\n\n");

    read_test_infile(argc, argv);

    start_ranlux(0, 1235);

    geometry_gpu();

    set_sw_parms(0.5);

    init_linalg_gpu();

    alloc_ws(Ns_GPU + 16);
    alloc_ws_gpu(Ns_GPU + 6);

    alloc_wsd(11);
    alloc_wsd_gpu(11);

    alloc_wv(2);
    alloc_wv_gpu(2);

    alloc_wvd(4);
    alloc_wvd_gpu(4);

    test = vflds();

    test_gpu = vflds_gpu();

    test_hgpu_storage = (complex *)malloc(Ns_GPU * DFLVOLUME * 2 * Ns_GPU * sizeof(complex));

    test_hgpu = (complex **)malloc(Ns_GPU * 2 * sizeof(complex *));

    for (i = 0; i < 2 * Ns_GPU; i++) {
        test_hgpu[i] = test_hgpu_storage + i * Ns_GPU * DFLVOLUME;
    }

    ps = reserve_ws(Ns_GPU + 2);
    ps_gpu = reserve_ws_gpu(Ns_GPU + 4);

    random_ud();
    set_ud_phase();
    copy_udflds2device();

    ucom_gpu();
    sw_term_gpu(NO_PTS);
    assign_swd2sw_gpu(NO_PTS);
    assign_ud2u_gpu();

    for (i = 0; i < Ns_GPU; i++) {
        random_s(VOLUME, 3, ps[i], 1.0f);
        bnd_s2zero(ALL_PTS, ps[i]);
        copy_spinor2device(ps[i], ps_gpu[i]);
    }

    message("Generate dfl subspace on the CPU\n\n");

    dfl_subspace(ps);

    message("Generate dfl subspace on the GPU\n\n");

    dfl_subspace_gpu(ps_gpu);

    message("Comparing the generated spinor-subspaces: \nShould be 1e-7 or so\n");

    spinor_field **sub_gpu = get_dfl_subspace_spinor_gpu();
    icheck = 0;
    for (i = 0; i < Ns_GPU; i++) {
        dfl_blks2s(i + 1, ps[Ns_GPU]);

        copy_spinor2host(sub_gpu[i], ps[Ns_GPU + 1]);

        mulr_spinor_add(VOLUME, 1, ps[Ns_GPU + 1], ps[Ns_GPU], -1.0f);
        double norm = (sqrt(norm_square(VOLUME, 1, ps[Ns_GPU]) / (NPROC * VOLUME)));
        f = unorm(VOLUME, 1, ps[Ns_GPU + 1]) / norm;

        message("|vec_gpu - vec_cpu|/||vec_cpu||  %d/%d max normalized difference = %.2e\n", i, Ns_GPU, f);

        if ((f) > 2.e-6) { icheck++; }
    }
    error_root(icheck != 0, 1, "main [check_dfl_subspace.cu]", "CPU and GPU subspaces do not coincide");
    message("\nComparing the projection matrices:\nShould be 1e-7 or so\n");

    test = vflds();

    test_gpu = vflds_gpu();

    copy_vflds2host(2 * Ns_GPU, test_gpu[0], test_hgpu);

    for (i = 0; i < 2 * Ns_GPU; i++) {
        mulc_vadd(Ns_GPU * DFLVOLUME, 2, test_hgpu[i], test[i], z);

        f = v_unorm(Ns_GPU * DFLVOLUME, 0, test_hgpu[i]);
        f1 = (sqrt(vnorm_square(Ns_GPU * DFLVOLUME, 0, test[i]) / (NPROC * Ns_GPU * DFLVOLUME)));
        if (f1 < __FLT_EPSILON__) { f1 = 1.0; }
        f /= f1;
        message("column %d/%d max normalized difference =%.6e \n", i, Ns_GPU, f);
        if (f > 2.e-6) { icheck++; }
    }
    error_root(icheck != 0, 1, "main [check_dfl_subspace.cu]", "CPU and GPU matrix of dfl projection do not coincide");

    spinor_field *sd = *reserve_ws_gpu(1);
    spinor *s = *reserve_ws(1);
    spinor *s2 = *reserve_ws(1);

    complex_dble **wvd_gpu = reserve_wvd_gpu(2);
    complex_dble **wvd = reserve_wvd(2);

    random_s(VOLUME, 0, s, 1.0);
    copy_spinor2device(s, sd);
    dfl_s2vd_gpu(sd, wvd_gpu[0]);
    copy_vdflds2host(1, wvd_gpu[0], wvd);
    dfl_s2vd(s, wvd[1]);

    complex_dble zd = { -1.0, 0.0 };
    mulc_vadd_dble(Ns_GPU * DFLVOLUME, 0, wvd[1], wvd[0], zd);
    double q1 = v_unorm_dble(Ns_GPU * DFLVOLUME, 0, wvd[1]);
    qflt q2 = vnorm_square_dble(Ns_GPU * DFLVOLUME, 0, wvd[0]);

    d = q1 / sqrt(q2.q[0] / (Ns_GPU * DFLVOLUME * NPROC));
    message("\ndfl_s2vd check normalized difference =%.2e  from %.2e / %.2e \n", d, q1,
            sqrt(q2.q[0] / (Ns_GPU * DFLVOLUME * NPROC)));
    if (d > 1.e-6) { icheck++; }
    error_root(icheck != 0, 1, "main [check_dfl_subspace.cu]", "CPU and GPU s2vd routines do not coincide");
    test_gpu = vflds_gpu() + Ns_GPU;

    for (int l = 0; l < Ns_GPU; l++) {
        fflush(stdout);
        mpi_barrier();
        assign_v2vd_gpu(Ns_GPU * DFLVOLUME, test_gpu[l], wvd_gpu[1]);

        dfl_s2vd_gpu(ps_gpu[l], wvd_gpu[0]);
        mulc_vadd_dble_gpu(Ns_GPU * DFLVOLUME, wvd_gpu[0], wvd_gpu[1], zd);
        message("step %d\n", l);
        fflush(stdout);
        mpi_barrier();
        error_check(cudaPeekAtLastError());
        double x1 = sqrt(vnorm_square_dble_gpu(Ns_GPU * DFLVOLUME, 1, wvd_gpu[0]));
        double x2 = sqrt(vnorm_square_dble_gpu(Ns_GPU * DFLVOLUME, 1, wvd_gpu[1]));

        d = x1 / x2;
        message("dfl_vd2s vs vflds on the GPU check normalized difference =%.2e from %.2e / %.2e \n", d, x1, x2);
        if (d > 1.e-6) { icheck++; }
    }
    error_root(icheck != 0, 1, "main [check_dfl_subspace.cu]", "dfl_vd2s vs vflds on the GPU routines do not coincide");

    copy_vdflds2device(1, wvd, wvd_gpu[0]);
    dfl_vd2s_gpu(wvd_gpu[0], sd);
    copy_spinor2host(sd, s2);
    dfl_vd2s(wvd[0], s);
    mulr_spinor_add(VOLUME, 2, s2, s, -1);
    double x1 = unorm(VOLUME, 1, s2);
    double x2 = sqrt(norm_square(VOLUME, 1, s) / (VOLUME * NPROC));

    d = x1 / x2;
    message("dfl_vd2s check normalized difference =%.2e from %.2e / %.2e \n", d, x1, x2);
    if (d > 1.e-6) { icheck++; }

    error_root(icheck != 0, 1, "main [check_dfl_subspace.cu]", "CPU and GPU s2vd routines do not coincide");

    release_ws_gpu();
    release_ws();

    message("\nTest successfully completed.\n");
    message("End of test\n");
    message("------------------\n\n");

    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    return 0;
}
