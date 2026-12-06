
/*******************************************************************************
*
* File check_set_Awhat_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* CPU/GPU regression check for construction of the even-odd preconditioned
* little Dirac operator Awhat. The program builds CPU and GPU deflation
* subspaces, compares the Ablk and eight Ahop components of Awophat, checks
* the resulting single- and double-precision vector fields, and compares the
* ltl_gcr matrix Ads.
*
*******************************************************************************/

#define MAIN_PROGRAM
#define AW_HOP_C_GPU
#define AW_HOP_C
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
#include "sw_term_gpu.h"
#include "linflds_gpu.h"
#include "little_gpu.h"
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
    int mu;
    int icheck = 0;
    double m0;
    FILE *flog = nullptr;
    spinor **ps;
    spinor_field **ps_gpu;

    lat_parms_t lat;
    dfl_pro_parms_t dpr;
    int i, bs[4];
    double comp, norm;
    complex_dble **A_op;
    complex_dble **A_opgpu, *Matstore = nullptr;
    Aw_dble_t Aw;
    cudaError_t err;

    complex_dble **wvd, **wvd_cpu, **test_dble, *test_dble_storage, z_dble;
    complex **wv, **wv_cpu, **test, *test_storage, z;
    double rsm;
    qflt rqsm;
    double d[4];

    mpi_init_gpu(argc, argv);

    if (my_rank_gpu == 0) {
        char log_file[NAME_SIZE + 4];
        snprintf(log_file, sizeof(log_file), "%s.log", basename(argv[0]));
        flog = freopen(log_file, "w", stdout);
    }
    openqcd_print_startup_banner();
    check_machine();

    message("\n");
    message("Check the generation of Aw_Op matrices\n");
    message("----------------------------------------------------\n\n");
    print_lattice_sizes();

    read_test_infile(argc, argv);

    start_ranlux(0, 1234);

    geometry_gpu();

    init_linalg_gpu();

    lat = lat_parms();
    m0 = lat.m0[0];
    message("Read mass %.6e\n", m0);
    set_sw_parms(m0);

    bs[0] = DFLBS0;
    bs[1] = DFLBS1;
    bs[2] = DFLBS2;
    bs[3] = DFLBS3;
    set_dfl_parms(bs, Ns_GPU);

    dpr = dfl_pro_parms();
    set_dfl_geometry();
    alloc_bgr(SAP_BLOCKS);
    alloc_bgr(DFL_BLOCKS);

    if (Ns_GPU <= (2 * dpr.nkv)) {
        alloc_ws(2 * dpr.nkv + 12);
        alloc_ws_gpu(2 * dpr.nkv + 2 + 3 + Ns_GPU);
    } else {
        alloc_ws(Ns_GPU + 16);
        alloc_ws_gpu(2 * Ns_GPU + 6 + 3);
    }
    alloc_wsd(11);
    alloc_wsd_gpu(11);

    alloc_wv(2 * dpr.nkv + 2);
    alloc_wv_gpu(2 * dpr.nkv + 2);

    alloc_wvd(2 * dpr.nkv + 4);
    alloc_wvd_gpu(4);

    ps = reserve_ws(Ns_GPU + 2);

    ps_gpu = reserve_ws_gpu(Ns_GPU);
    test_dble_storage = (complex_dble *)amalloc(DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(complex_dble), 6);
    test_dble = (complex_dble **)malloc(Ns_GPU * sizeof(complex_dble *));

    test_storage = (complex *)amalloc(DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(complex), 5);
    test = (complex **)malloc(Ns_GPU * sizeof(complex *));

    for (i = 0; i < Ns_GPU; i++) {
        test_dble[i] = test_dble_storage + i * DFLVOLUME * Ns_GPU;
        test[i] = test_storage + i * DFLVOLUME * Ns_GPU;
    }

    random_ud();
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
    wvd = vdflds_gpu();
    wvd_cpu = vdflds();

    wv = vflds_gpu() + Ns_GPU;
    wv_cpu = vflds() + Ns_GPU;

    for (i = 0; i < Ns_GPU; i++) {
        random_s(VOLUME, 1, ps[i], 1.0f);
        bnd_s2zero(ALL_PTS, ps[i]);
        copy_spinor2device(ps[i], ps_gpu[i]);
    }

    set_flags(ERASED_AW);
    set_flags(ERASED_AWHAT);

    message("Generate dfl Awhat matrices on the CPU\n\n");

    dfl_subspace(ps);

    set_Awhat(m0 * 1.1);

    message("Generate dfl Awhat matrices on the GPU\n\n");

    set_flags_gpu(ERASED_AW_GPU);
    set_flags_gpu(ERASED_AWHAT_GPU);

    dfl_subspace_gpu(ps_gpu);

    set_Awhat_gpu(m0 * 1.1);
    last_error_check();

    if (Matstore == nullptr) { Matstore = (complex_dble *)malloc(Ns_GPU * Ns_GPU * DFLVOLUME * sizeof(*Matstore)); }

    message("Comparing Awdhat.Ablk from CPU with GPU version\n");

    for (int imu = 0; imu < 9; imu++) {
        if (imu == 0) {
            mu = 0;
            message("Awdhat.Ablk : ");
            Aw = Awophat_dble();
            A_op = Aw.Ablk;
            Aw = Awophat_dble_gpu();
            A_opgpu = Aw.Ablk;
        } else {
            mu = imu - 1;
            message("Awdhat.hop Direction [%d]: ", mu);
            Aw = Awophat_dble();
            A_op = Aw.Ahop;
            Aw = Awophat_dble_gpu();
            A_opgpu = Aw.Ahop;
        }
        cudaDeviceSynchronize();
        err = cudaMemcpy(Matstore, A_opgpu[mu], DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(*Matstore), cudaMemcpyDeviceToHost);
        error_check(err);
        norm = vnorm_square_dble(Ns_GPU * Ns_GPU * DFLVOLUME, 2, Matstore).q[0];

        for (int b0 = 0; b0 < DFLB0; b0++) {
            for (int b1 = 0; b1 < DFLB1; b1++) {
                for (int b2 = 0; b2 < DFLB2; b2++) {
                    for (int b3 = 0; b3 < DFLB3; b3++) {
                        int i_lcl, icpu, isite;
                        icpu = (b0 * DFLB1 * DFLB2 * DFLB3 + b1 * DFLB2 * DFLB3 + b2 * DFLB3 + b3) / 2;
                        i_lcl = icpu;

                        if ((b0 + b1 + b2 + b3) % 2 != 0) {
                            i_lcl += DFLVOLUME / 2 * Ns_GPU * Ns_GPU;
                            icpu += DFLVOLUME / 2;
                        }
                        isite = icpu;
                        if (imu != 0) { icpu = 8 * icpu + mu; }

                        for (int l = 0; l < Ns_GPU * Ns_GPU; l++) {
                            int idx = (imu != 0) ? (isite * Ns_GPU * Ns_GPU + l) : (i_lcl + DFLVOLUME / 2 * l);
                            Matstore[idx].re -= A_op[icpu][l].re;
                            Matstore[idx].im -= A_op[icpu][l].im;
                        }
                    }
                }
            }
        }
        comp = vnorm_square_dble(Ns_GPU * Ns_GPU * DFLVOLUME, 2, Matstore).q[0] / norm;
        message(" diff=%.10e\n", comp);
        if (sqrt(comp) > 1.e-6) { icheck++; }
    }
    error_root(icheck != 0, 1, "main [check_set_Awhat_gpu.cu]", "CPU and GPU Aw do not coincide");

    message("(They should be 1.e-14 or so)\n");

    copy_vdflds2host(Ns_GPU, wvd[0], test_dble);

    z_dble.re = -1.0;
    z_dble.im = 0.0;
    message("\nComparing the output vector fields from CPU with GPU version\n");

    for (i = 0; i < Ns_GPU; i++) {
        d[0] = vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i]).q[0];

        mulc_vadd_dble(DFLVOLUME * Ns_GPU, 2, wvd_cpu[i], test_dble[i], z_dble);

        rqsm = vnorm_square_dble(DFLVOLUME * Ns_GPU, 1, wvd_cpu[i]);

        message("Difference output of the double vector fields after set_Awhat id[%d/%d]->%.14e\n", i, Ns_GPU,
                rqsm.q[0] / d[0]);

        if (sqrt(rqsm.q[0] / d[0]) > 1.e-6) { icheck++; }
    }
    error_root(icheck != 0, 1, "main [check_set_Awhat_gpu.cu]", "vector fields do not coincide");
    message("(They should be 1.e-14 or so)\n");

    copy_vflds2host(Ns_GPU, wv[0], test);

    z.re = -1.0;
    z.im = 0.0;

    for (i = 0; i < Ns_GPU; i++) {
        d[0] = vnorm_square(DFLVOLUME * Ns_GPU, 1, wv_cpu[i]);

        mulc_vadd(DFLVOLUME * Ns_GPU, 2, wv_cpu[i], test[i], z);

        rsm = vnorm_square(DFLVOLUME * Ns_GPU, 1, wv_cpu[i]);

        message("Difference output of the float vector fields after set_Awhat id[%d/%d]->%.14e\n", i, Ns_GPU, rsm / d[0]);

        if (sqrt(rsm / d[0]) > 1.e-6) { icheck++; }
    }
    error_root(icheck != 0, 1, "main [check_set_Awhat_gpu.cu]", "vector fields do not coincide");
    message("(They should be 1.e-8 or so)\n");

    message("\nComparing ltl_matrix(Ads) from CPU with GPU version\n");

    complex_dble *Ads_cpu;
    complex_dble *Ads;
    complex_dble mat_tmp[Ns_GPU * Ns_GPU];
    Ads_cpu = ltl_matrix();
    Ads = ltl_matrix_gpu();

    for (i = 0; i < Ns_GPU * Ns_GPU; i++) {
        mat_tmp[i] = Ads[i];
    }

    mulc_vadd_dble(Ns_GPU * Ns_GPU, 2, mat_tmp, Ads_cpu, z_dble);
    double dl = sqrt(double(vnorm_square_dble(Ns_GPU * Ns_GPU, 1, mat_tmp).q[0]) /
                     double(vnorm_square_dble(Ns_GPU * Ns_GPU, 1, Ads_cpu).q[0]));
    message("\nAds normalized difference =%.2e  \n", dl);
    message("(They should be 1.e-13 or so)\n");
    if (dl > 1.e-10) { icheck++; }

    error_root(icheck != 0, 1, "main [check_set_Awhat_gpu.cu]", "ltl_matrix(Ads) matrices do not coincide");
    message("End of test\n");
    message("------------------\n\n");

    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    return 0;
}
