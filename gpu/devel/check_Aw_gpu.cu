
/*******************************************************************************
 *
 * File check_Aw_gpu.cu
 *
 * based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
 * Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
 *
 * This software is distributed under the terms of the GNU General Public
 * License (GPL)
 *
* CPU/GPU regression check for applications of the little Dirac operator and
* its even-odd components. The program builds compatible CPU and GPU gauge,
* clover and deflation-subspace data, applies the listed operators to random
* vector fields, and fails when the normalized differences exceed the local
* precision-specific criteria. It also compares the deflation projections and
* ltl_gcr solver status and output.
*
*
 *******************************************************************************/

#define MAIN_PROGRAM
#define AW_BLK_C

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <libgen.h>

extern "C" {
#include "su3.h"
#include "random.h"
#include "flags.h"
#include "flags_gpu.h"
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
#include "utils_gpu.h"
#include "vfields_gpu.h"
#include "dfl_gpu.h"
#include "uflds_gpu.h"
#include <cuda_runtime.h>
#include "linalg_gpu.h"
#include "little_gpu.h"
#include "Awhat_dble_gpu.h"
#include "sw_term_gpu.h"
#include "cuda_profiler_api.h"
#include "linflds_gpu.h"
#include <unistd.h>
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

    read_sap_parms("SAP", 0x3);
    print_sap_parms(0x3);

    read_dfl_parms("Deflation subspace");
    read_dfl_pro_parms("Deflation projection");
    read_dfl_gen_parms("Deflation subspace generation");
    print_dfl_parms(0x0);

    if (my_rank_gpu == 0) { fclose(fin); }
}

int main(int argc, char *argv[]) {
    double res;
    double m0;
    FILE *flog = nullptr;

    spinor **ps;
    spinor_field **ps_gpu;

    lat_parms_t lat;
    dfl_pro_parms_t dpr;
    qflt rqsm;

    int i, bs[4], ifail, icheck = 0;

    complex **wv, **wv_cpu, **test, *test_storage, z;
    complex_dble **wvd, **wvd_cpu, **test_dble, *test_dble_storage, z_dble;

    double d;
    z_dble.re = -1.0;
    z_dble.im = 0.;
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

    message("\n");
    message("Check the application of Aw_xx operators\n");
    message("----------------------------------------------------\n\n");

    read_test_infile(argc, argv);

    start_ranlux(0, 1234);
    geometry_gpu();

    init_linalg_gpu();

    bs[0] = DFLBS0;
    bs[1] = DFLBS1;
    bs[2] = DFLBS2;
    bs[3] = DFLBS3;
    set_dfl_parms(bs, Ns_GPU);

    lat = lat_parms();
    m0 = lat.m0[0];
    set_sw_parms(m0);

    dpr = dfl_pro_parms();
    set_dfl_geometry();
    alloc_bgr(SAP_BLOCKS);
    alloc_bgr(DFL_BLOCKS);

    alloc_ws(Ns_GPU + 16);
    alloc_ws_gpu(2 * Ns_GPU + 6 + 3);

    alloc_wsd(11);
    alloc_wsd_gpu(11);

    alloc_wv(2 * dpr.nmx_gcr + 2 * dpr.nkv + 2);
    alloc_wv_gpu(2 * dpr.nkv + 2 * dpr.nkv + 4);

    alloc_wvd(2 * dpr.nkv + 8);
    alloc_wvd_gpu(2 * dpr.nkv + 8);

    ps = reserve_ws(Ns_GPU + 2);

    ps_gpu = reserve_ws_gpu(Ns_GPU);
    test_storage = (complex *)amalloc(DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(complex), 5);
    test_dble_storage = (complex_dble *)amalloc(DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(complex_dble), 6);

    test = (complex **)malloc(Ns_GPU * sizeof(complex *));
    test_dble = (complex_dble **)malloc(Ns_GPU * sizeof(complex_dble *));

    for (i = 0; i < Ns_GPU; i++) {
        test[i] = test_storage + i * DFLVOLUME * Ns_GPU;
        test_dble[i] = test_dble_storage + i * DFLVOLUME * Ns_GPU;
    }

    wvd = reserve_wvd_gpu(2);
    wvd_cpu = reserve_wvd(2);

    wv = reserve_wv_gpu(2);
    wv_cpu = reserve_wv(2);

    cudaProfilerStart();

    random_ud();
    set_bc();
    set_ud_phase();
    sw_term(NO_PTS);

    assign_ud2u();
    assign_swd2sw();
    assign_ud2ubgr(SAP_BLOCKS);
    assign_swd2swbgr(SAP_BLOCKS, NO_PTS);

    copy_udflds2device();

    ucom_gpu();
    sw_term_gpu(NO_PTS);
    assign_ud2u_gpu();
    assign_swd2sw_gpu(NO_PTS);

    for (i = 0; i < Ns_GPU; i++) {
        random_s(VOLUME, 1, ps[i], 1.0f);
        bnd_s2zero(ALL_PTS, ps[i]);
        copy_spinor2device(ps[i], ps_gpu[i]);
    }

    message("Generate dfl Awhat matrices on the CPU\n\n");

    dfl_subspace(ps);
    ifail = set_Awhat(m0 * 1.1);

    error_gpu(ifail != 0, 1, "main [check_Aw_gpu.c]", "Inversion of CPU Ablk failed");

    message("Generate dfl Awhat matrices on the GPU\n\n");

    set_flags_gpu(ERASED_AW_GPU);
    set_flags_gpu(ERASED_AWHAT_GPU);

    dfl_subspace_gpu(ps_gpu);
    ifail = set_Awhat_gpu(m0 * 1.1);
    error_gpu(ifail != 0, 1, "main [check_Aw_gpu.c]", "Inversion of GPU Ablk failed");

    last_error_check();
    message("Comparing various Awxx operators action on a random vector from CPU with GPU version\n");

    for (i = 0; i < 2; i++) {
        random_vd(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i], 1.0f);
        random_v(DFLVOLUME * Ns_GPU, 1, wv_cpu[i], 1.0f);
    }
    copy_vdflds2device(2, wvd_cpu, wvd[0]);

    Awooinv_dble(wvd_cpu[0], wvd_cpu[1]);
    Awooinv_dble_gpu(wvd[0], wvd[1]);
    copy_vdflds2host(2, wvd[0], test_dble);
    mulc_vadd_dble(DFLVOLUME * Ns_GPU, 2, test_dble[1], wvd_cpu[1], z_dble);
    d = sqrt(double(vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, test_dble[1]).q[0]) /
             double(vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[1]).q[0]));
    message("\nAwooinv_dble normalized difference =%.2e \n", d);
    message("(They should be 1.e-8 or so)\n");
    if (d > 1.e-6) { icheck++; }
    fflush(stdout);

    for (i = 0; i < 2; i++) {
        random_vd(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i], 1.0f);
    }
    copy_vdflds2device(2, wvd_cpu, wvd[0]);

    Aweeinv_dble(wvd_cpu[0], wvd_cpu[1]);
    Aweeinv_dble_gpu(wvd[0], wvd[1]);
    copy_vdflds2host(2, wvd[0], test_dble);
    mulc_vadd_dble(DFLVOLUME * Ns_GPU, 2, test_dble[1], wvd_cpu[1], z_dble);
    d = sqrt(double(vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, test_dble[1]).q[0]) /
             double(vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[1]).q[0]));
    message("\nAweeinv_dble normalized difference =%.2e \n", d);
    message("(They should be 1.e-8 or so)\n");
    if (d > 1.e-6) { icheck++; }
    fflush(stdout);

    for (i = 0; i < 2; i++) {
        random_vd(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i], 1.0f);
    }
    copy_vdflds2device(2, wvd_cpu, wvd[0]);
    last_error_check();

    Awoe_dble(wvd_cpu[0], wvd_cpu[1]);
    Awoe_dble_gpu(wvd[0], wvd[1]);
    last_error_check();

    copy_vdflds2host(2, wvd[0], test_dble);
    mulc_vadd_dble(DFLVOLUME * Ns_GPU, 2, test_dble[1], wvd_cpu[1], z_dble);
    d = sqrt(double(vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, test_dble[1]).q[0]) /
             double(vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[1]).q[0]));
    message("\nAwoe_dble normalized difference =%.2e \n", d);
    message("(They should be 1.e-8 or so)\n");
    if (d > 1.e-6) { icheck++; }
    last_error_check();

    for (i = 0; i < 2; i++) {
        random_vd(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i], 1.0f);
    }
    copy_vdflds2device(2, wvd_cpu, wvd[0]);
    Aweo_dble(wvd_cpu[0], wvd_cpu[1]);
    Aweo_dble_gpu(wvd[0], wvd[1]);
    copy_vdflds2host(2, wvd[0], test_dble);
    mulc_vadd_dble(DFLVOLUME * Ns_GPU, 2, test_dble[1], wvd_cpu[1], z_dble);
    d = sqrt(double(vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, test_dble[1]).q[0]) /
             double(vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[1]).q[0]));
    message("\nAweo_dble normalized difference =%.2e \n", d);
    message("(They should be 1.e-8 or so)\n");
    if (d > 1.e-6) { icheck++; }

    for (i = 0; i < 2; i++) {
        random_vd(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i], 1.0f);
    }
    copy_vdflds2device(2, wvd_cpu, wvd[0]);
    Awhat_dble(wvd_cpu[0], wvd_cpu[1]);
    Awhat_dble_gpu(wvd[0], wvd[1]);
    copy_vdflds2host(2, wvd[0], test_dble);
    mulc_vadd_dble(DFLVOLUME * Ns_GPU, 2, test_dble[1], wvd_cpu[1], z_dble);
    d = sqrt(double(vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, test_dble[1]).q[0]) /
             double(vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[1]).q[0]));
    message("\nAwhat_dble normalized difference =%.2e \n", d);
    message("(They should be 1.e-8 or so)\n");
    if (d > 1.e-6) { icheck++; }

    random_vd(DFLVOLUME * Ns_GPU, 1, wvd_cpu[0], 1.0f);
    random_vd(DFLVOLUME * Ns_GPU, 1, wvd_cpu[1], 1.0f);

    copy_vflds2device(2, wv_cpu, wv[0]);
    Awhat(wv_cpu[0], wv_cpu[1]);
    Awhat_gpu(wv[0], wv[1]);
    copy_vflds2host(2, wv[0], test);

    mulc_vadd(DFLVOLUME * Ns_GPU, 2, test[1], wv_cpu[1], z);
    d = sqrt(double(vnorm_square(DFLVOLUME * Ns_GPU, 1, test[1])) / double(vnorm_square(DFLVOLUME * Ns_GPU, 1, wv_cpu[1])));
    message("\nAwhat normalized difference =%.2e \n", d);
    message("(They should be 1.e-8 or so)\n");
    if (d > 1.e-5) { icheck++; }

    message("\nChecking the effect of dfl_Lvd on the (P_L*vd) vector \n");
    message("(They should be 1.e-15 or so)\n");
    for (i = 0; i < 1; i++) {
        random_vd(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i], 1.0f);
    }
    copy_vdflds2device(1, wvd_cpu, wvd[0]);
    dfl_Lvd(wvd_cpu[0]);
    dfl_Lvd_gpu(wvd[0]);
    cudaDeviceSynchronize();
    copy_vdflds2host(1, wvd[0], test_dble);
    z_dble.re = -1.0;
    z_dble.im = 0.0;
    d = vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[0]).q[0];
    mulc_vadd_dble(DFLVOLUME * Ns_GPU, 2, wvd_cpu[0], test_dble[0], z_dble);
    rqsm = vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[0]);
    message("Difference output vector fields after dfl_Lvd->%.14e\n", rqsm.q[0] / d);
    if (sqrt(rqsm.q[0] / d) > 1.e-7) { icheck++; }
    error_root(icheck != 0, 1, "main [check_set_Awhat_gpu.cu]", "vector fields do not coincide");

    wv = reserve_wv_gpu(2);
    wv_cpu = reserve_wv(2);

    message("\nChecking the effect of dfl_Lv on the (P_L*v) vector \n");
    message("(They should be 1.e-15 or so)\n");
    for (i = 0; i < 1; i++) {
        random_v(DFLVOLUME * Ns_GPU, 1, wv_cpu[i], 1.0f);
    }
    copy_vflds2device(1, wv_cpu, wv[0]);
    dfl_Lv(wv_cpu[0]);
    dfl_Lv_gpu(wv[0]);
    cudaDeviceSynchronize();
    copy_vflds2host(1, wv[0], test);
    z.re = -1.0;
    z.im = 0.0;
    d = vnorm_square(DFLVOLUME * Ns_GPU, 1, wv_cpu[0]);
    mulc_vadd(DFLVOLUME * Ns_GPU, 2, wv_cpu[0], test[0], z);
    res = vnorm_square(DFLVOLUME * Ns_GPU, 1, wv_cpu[0]);
    message("Difference output of the vector fields after dfl_Lv->%.14e\n", res / d);
    if (sqrt(res / d) > 1.e-6) { icheck++; }
    error_root(icheck != 0, 1, "main [check_set_Awhat_gpu.cu]", "vector fields do not coincide");

    message("\nChecking the effect of dfl_LRvd on the (0:P_L*vd,1:P0*M*P0*vd) vectors \n");
    message("(They should be 1.e-15 or so)\n");
    for (i = 0; i < 2; i++) {
        random_vd(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i], 1.0f);
    }
    copy_vdflds2device(2, wvd_cpu, wvd[0]);
    dfl_LRvd(wvd_cpu[0], wvd_cpu[1]);
    dfl_LRvd_gpu(wvd[0], wvd[1]);
    cudaDeviceSynchronize();
    copy_vdflds2host(2, wvd[0], test_dble);
    z_dble.re = -1.0;
    z_dble.im = 0.0;
    for (i = 0; i < 2; i++) {
        d = vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i]).q[0];
        mulc_vadd_dble(DFLVOLUME * Ns_GPU, 2, wvd_cpu[i], test_dble[i], z_dble);
        rqsm = vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i]);
        message("Difference output vector fields after dfl_LRvd [%d]->%.14e\n", i, rqsm.q[0] / d);
        if (sqrt(rqsm.q[0] / d) > 1.e-7) { icheck++; }
    }
    error_root(icheck != 0, 1, "main [check_set_Awhat_gpu.cu]", "vector fields do not coincide");

    message("\nChecking the effect of dfl_RLvd on the (0:vd-P0*M*P0*wd,1:P_L*wd) vectors \n");
    message("(They should be 1.e-15 or so)\n");
    for (i = 0; i < 2; i++) {
        random_vd(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i], 1.0f);
    }
    copy_vdflds2device(2, wvd_cpu, wvd[0]);
    dfl_RLvd(wvd_cpu[0], wvd_cpu[1]);
    dfl_RLvd_gpu(wvd[0], wvd[1]);
    cudaDeviceSynchronize();
    copy_vdflds2host(2, wvd[0], test_dble);
    z_dble.re = -1.0;
    z_dble.im = 0.0;
    for (i = 0; i < 2; i++) {
        d = vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i]).q[0];
        mulc_vadd_dble(DFLVOLUME * Ns_GPU, 2, wvd_cpu[i], test_dble[i], z_dble);
        rqsm = vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i]);
        message("Difference output vector fields after dfl_RLvd [%d]->%.14e\n", i, rqsm.q[0] / d);
        if (sqrt(rqsm.q[0] / d) > 1.e-7) { icheck++; }
    }
    random_vd(DFLVOLUME * Ns_GPU, 1, wvd_cpu[0], 1.0f);
    copy_vdflds2device(1, wvd_cpu, wvd[0]);
    int ifail_cpu, ifail_gpu;
    int status[3], status_gpu[3];

    ltl_gcr_gpu(m0 * 1.1, wvd[0], wvd[0], &ifail_gpu, status_gpu);
    ltl_gcr(m0 * 1.1, wvd_cpu[0], wvd_cpu[0], &ifail_cpu, status);

    if (ifail_cpu != ifail_gpu) { icheck++; }
    if (ifail_cpu != 0) { icheck++; }

    for (int j = 0; j < 2; j++) {
        if (abs(status[j] - status_gpu[j]) > 1) { icheck++; }
    }
    error_root(icheck != 0, 1, "main [check_set_Awhat_gpu.cu]", "Statuses of ltl_gcr do not match.");

    cudaDeviceSynchronize();
    copy_vdflds2host(1, wvd[0], test_dble);
    z_dble.re = -1.0;
    z_dble.im = 0.0;
    {
        d = vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[0]).q[0];

        mulc_vadd_dble(DFLVOLUME * Ns_GPU, 2, wvd_cpu[0], test_dble[0], z_dble);

        rqsm = vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[0]);
        message("Difference output vector fields after ltl_gcr [%d]->%.14e\n", i, rqsm.q[0] / d);
        if (sqrt(rqsm.q[0] / d) > 1.e-6) { icheck++; }
    }

    error_root(icheck != 0, 1, "main [check_set_Awhat_gpu.cu]", "vector fields do not coincide");

    cudaProfilerStop();
    message("End of test\n");
    message("------------------\n\n");
    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    return 0;
}
