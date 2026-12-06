
/*******************************************************************************
 *
 * File check_dfl_modes_gpu.cu
 *
 * based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
 * Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
 *
 * This software is distributed under the terms of the GNU General Public
 * License (GPL)
 *
 * CPU/GPU regression check for full deflation-mode generation. It compares
 * the generated subspace vectors and projection-matrix columns after the two
 * implementations start from matching input vectors.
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
#include "banner.h"

static struct {
    int nkv, nmx, istop;
    double mu, res;
} gcr_parms;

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

    read_sap_parms("SAP", 0x3);
    print_sap_parms(0x3);

    read_dfl_parms("Deflation subspace");
    read_dfl_pro_parms("Deflation projection");
    read_dfl_gen_parms("Deflation subspace generation");
    print_dfl_parms(0x0);

    int nkv, nmx, istop, eoflg;
    double mu, res;

    if (my_rank_gpu == 0) {
        find_section("GCR");

        read_line("mu", "%lf", &mu);
        read_line("eoflg", "%d", &eoflg);
        read_line("nkv", "%d", &nkv);
        read_line("nmx", "%d", &nmx);
        read_line("istop", "%d", &istop);
        read_line("res", "%lf", &res);
    }

    MPI_Bcast(&mu, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&eoflg, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&nkv, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&nmx, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&istop, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&res, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    gcr_parms.mu = mu;
    gcr_parms.nkv = nkv;
    gcr_parms.nmx = nmx;
    gcr_parms.istop = istop;
    gcr_parms.res = res;

    message("GCR parameters:\n");
    message("mu = %.6e\n", gcr_parms.mu);
    message("nkv = %d\n", nkv);
    message("nmx = %d\n", nmx);
    message("istop = %d\n", istop);
    message("res = %.2e\n\n", res);

    (void)(set_tm_parms(eoflg));

    if (my_rank_gpu == 0) { fclose(fin); }
}
int main(int argc, char *argv[]) {
    int *status, *status_gpu;
    int i;
    double m0;
    int ifail, ifail_gpu, icheck = 0;
    FILE *flog = nullptr;
    spinor **ps;
    spinor_field **ps_gpu;

    lat_parms_t lat;
    dfl_pro_parms_t dpr;

    mpi_init_gpu(argc, argv);

    if (my_rank_gpu == 0) {
        char log_file[NAME_SIZE + 4];
        snprintf(log_file, sizeof(log_file), "%s.log", basename(argv[0]));
        flog = freopen(log_file, "w", stdout);
    }

#ifndef DFL_MODES_DBG_GPU
    message(
        "In order for this test to work the code must be compiled with DFL_MODES_DBG_GPU\nPlease recompile and run the test again");
    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    exit(1);
#endif

    openqcd_print_startup_banner();
    check_machine();

    message("\n");
    message("Check the generation of the entire dfl subspace\n");
    message("----------------------------------------------------\n\n");
    print_lattice_sizes();

    read_test_infile(argc, argv);

    start_ranlux(0, 1234);
    geometry_gpu();

    init_linalg_gpu();

    lat = lat_parms();
    m0 = lat.m0[0];
    set_sw_parms(m0);

    dpr = dfl_pro_parms();
    set_dfl_geometry();
    alloc_bgr(SAP_BLOCKS);
    alloc_bgr(DFL_BLOCKS);

    if (Ns_GPU <= (gcr_parms.nkv)) {
        alloc_ws(2 * gcr_parms.nkv + 12);
        alloc_ws_gpu(2 * gcr_parms.nkv + 2);
    } else {
        alloc_ws(2 * Ns_GPU + 12);
        alloc_ws_gpu(2 * Ns_GPU + 4);
    }

    alloc_wsd(11);
    alloc_wsd_gpu(11);

    alloc_wv(2 * dpr.nmx_gcr + 2 * dpr.nkv + 2);
    alloc_wv_gpu(2 * dpr.nmx_gcr + 2 * dpr.nkv + 2);

    alloc_wvd(2 * dpr.nkv + 4);
    alloc_wvd_gpu(2 * dpr.nkv + 5);
    status = alloc_std_status();
    status_gpu = alloc_std_status();

    complex **test, **test_gpu, **test_hgpu, *test_hgpu_storage, z;
    z.re = -1.0;
    z.im = 0.;
    float f, f1;

    test_hgpu_storage = (complex *)malloc(Ns_GPU * DFLVOLUME * 2 * Ns_GPU * sizeof(complex));

    test_hgpu = (complex **)malloc(Ns_GPU * 2 * sizeof(complex *));

    for (i = 0; i < 2 * Ns_GPU; i++) {
        test_hgpu[i] = test_hgpu_storage + i * Ns_GPU * DFLVOLUME;
    }

    test = vflds();

    test_gpu = vflds_gpu();

    ps = reserve_ws(Ns_GPU + 2);

    ps_gpu = reserve_ws_gpu(Ns_GPU);

    random_ud();

    set_ud_phase();

    sw_term(NO_PTS);

    assign_ud2u();
    assign_swd2sw();
    assign_ud2ubgr(SAP_BLOCKS);
    assign_swd2swbgr(SAP_BLOCKS, NO_PTS);

    copy_udflds2device();
    print_flags();
    ucom_gpu();
    sw_term_gpu(NO_PTS);
    assign_ud2u_gpu();

    for (i = 0; i < Ns_GPU; i++) {
        random_s(VOLUME, 1, ps[i], 1.0f);
        copy_spinor2device(ps[i], ps_gpu[i]);
    }

    message("Full DFL modes generations on the CPU\n\n");

    dfl_modes_set_stored_mds(ps);

    dfl_modes(&ifail, status);

    message("Subspace generation CPU: ifail = %d, status = %d,%d\n", ifail, status[0], status[1]);

    error_root(ifail < 0, 1, "main [check_dfl_modes_gpu.cu]", "Subspace generation failed");

    dfl_modes_set_stored_mds_gpu(ps_gpu);

    dfl_modes_gpu(&ifail_gpu, status_gpu);

    message("Subspace generation GPU: ifail = %d, status = %d,%d\n", ifail_gpu, status_gpu[0], status_gpu[1]);

    copy_vflds2host(2 * Ns_GPU, test_gpu[0], test_hgpu);

    for (i = 0; i < 2 * Ns_GPU; i++) {
        mulc_vadd(Ns_GPU * DFLVOLUME, 2, test_hgpu[i], test[i], z);

        f = v_unorm(Ns_GPU * DFLVOLUME, 0, test_hgpu[i]);
        f1 = (sqrt(vnorm_square(Ns_GPU * DFLVOLUME, 0, test[i]) / (NPROC * Ns_GPU * DFLVOLUME)));
        if (f1 < __FLT_EPSILON__) { f1 = 1.0; }
        f /= f1;
        message("column %d/%d max normalized difference =%.6e \n", i, Ns_GPU, f);
        if (f > 1.e-5) { icheck++; }
    }
    error_root(icheck != 0, 1, "main [check_dfl_subspace.cu]", "CPU and GPU matrix of dfl projection do not coincide");

    spinor_field **sub_gpu = get_dfl_subspace_spinor_gpu();
    for (i = 0; i < Ns_GPU; i++) {
        dfl_blks2s(i + 1, ps[Ns_GPU]);

        copy_spinor2host(sub_gpu[i], ps[Ns_GPU + 1]);

        mulr_spinor_add(VOLUME, 1, ps[Ns_GPU + 1], ps[Ns_GPU], -1.0f);

        f = unorm(VOLUME, 1, ps[Ns_GPU + 1]) / (sqrt(norm_square(VOLUME, 1, ps[Ns_GPU]) / (NPROC * Ns_GPU * (double)(VOLUME))));

        message("|vec_gpu - vec_cpu|/||vec_cpu||  %d/%d max normalized difference = %.2e\n", i, Ns_GPU, f);

        if ((f) > 2.e-5) { icheck++; }
    }
    error_root(icheck != 0, 1, "main [check_dfl_modes_gpu.cu]", "DFL vectors do not coincide");

    message("End of test\n");
    message("------------------\n\n");
    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    return 0;
}
