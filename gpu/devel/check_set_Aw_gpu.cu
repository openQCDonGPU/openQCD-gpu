
/*******************************************************************************
*
* File check_set_Aw_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* CPU/GPU regression check for construction of the little Dirac operator Aw.
* The program initializes identical lattice data and explicitly copies the
* CPU deflation subspace into the device representation before comparing Ablk,
* the eight Ahop directions, and the stored basis fields.
*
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
#include "sw_term_gpu.h"
#include "linalg_gpu.h"
#include "linflds_gpu.h"
#include "little_gpu.h"
#include "gpu_geometry.cuh"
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

    read_sap_parms("SAP", 0x3);
    print_sap_parms(0x3);

    read_dfl_parms("Deflation subspace");
    read_dfl_pro_parms("Deflation projection");
    read_dfl_gen_parms("Deflation subspace generation");
    print_dfl_parms(0x2);
    if (my_rank_gpu == 0) { fclose(fin); }
}

static __host__ void copy_spinor2field(spinor *s, spinor_field *r) {
    int x[4], ix0, ix1;

    for (x[0] = 0; x[0] < L0; x[0]++) {
        for (x[1] = 0; x[1] < L1; x[1]++) {
            for (x[2] = 0; x[2] < L2; x[2]++) {
                for (x[3] = 0; x[3] < L3; x[3]++) {
                    ix0 = ipt[x[3] + L3 * x[2] + L2 * L3 * x[1] + L1 * L2 * L3 * x[0]];
                    ix1 = index_global(x[0], x[1], x[2], x[3]);
                    setSpinor(ix1, r, s + ix0);
                }
            }
        }
    }
}

void setup_identical_spinor_subspaces_cpu_gpu() {
    int l;
    spinor **ps;
    spinor_field **lmds = get_dfl_subspace_spinor_gpu();
    spinor_field *t;
    cudaError_t err;
    err = cudaMallocHost((void **)&t, VOLUME * sizeof(spinor));
    error_check(err);

    ps = reserve_ws(1);

    for (l = 0; l < Ns_GPU; l++) {
        dfl_blks2s(l + 1, ps[0]);
        copy_spinor2field(ps[0], t);
        err = cudaMemcpy(lmds[l], t, 4 * VOLUME * sizeof(su3_vector), cudaMemcpyHostToDevice);

        error_check(err);
    }
    release_ws();
    err = cudaFreeHost((void *)t);
    error_check(err);
}

int main(int argc, char *argv[]) {
    int mu;
    int icheck = 0;
    double m0;
    static FILE *flog = nullptr;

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

    start_ranlux(0, 4234);

    geometry_gpu();

    init_linalg_gpu();

    lat = lat_parms();
    m0 = lat.m0[0];
    set_sw_parms(m0);

    dpr = dfl_pro_parms();

    bs[0] = DFLBS0;
    bs[1] = DFLBS1;
    bs[2] = DFLBS2;
    bs[3] = DFLBS3;
    set_dfl_parms(bs, Ns_GPU);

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

    alloc_wv(2 * dpr.nmx_gcr + 2 * dpr.nkv + 2);
    alloc_wv_gpu(2 * dpr.nkv + 2);

    alloc_wvd(2 * dpr.nkv + 4);
    alloc_wvd_gpu(4);

    ps = reserve_ws(Ns_GPU + 2);

    ps_gpu = reserve_ws_gpu(Ns_GPU);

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

    message("Generate dfl Aw matrices on the CPU\n\n");

    dfl_subspace(ps);

    dfl_subspace_gpu(ps_gpu);

    setup_identical_spinor_subspaces_cpu_gpu();

    set_Aw(m0 * 1.1);

    message("Generate dfl Aw matrices on the GPU\n\n");

    set_flags_gpu(ERASED_AW_GPU);
    set_flags_gpu(ERASED_AWHAT_GPU);

    set_Aw_gpu(m0 * 1.1);

    if (Matstore == nullptr) { Matstore = (complex_dble *)malloc(Ns_GPU * Ns_GPU * DFLVOLUME * sizeof(*Matstore)); }

    message("Comparing Aw_Op from CPU with GPU version\n");

    for (int imu = 0; imu < 9; imu++) {
        if (imu == 0) {
            mu = 0;
            message("Ablk ");
            Aw = Awop_dble();
            A_op = Aw.Ablk;
            Aw = Awop_dble_gpu();
            A_opgpu = Aw.Ablk;
        } else {
            mu = imu - 1;
            message("Ahop Direction [%d] ", mu);
            Aw = Awop_dble();
            A_op = Aw.Ahop;
            Aw = Awop_dble_gpu();
            A_opgpu = Aw.Ahop;
        }

        err = cudaMemcpy(Matstore, A_opgpu[mu], DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(**A_opgpu), cudaMemcpyDeviceToHost);
        error_check(err);
        norm = sqrt(vnorm_square_dble(Ns_GPU * Ns_GPU * DFLVOLUME, 2, Matstore).q[0]) / (NPROC * Ns_GPU * Ns_GPU * DFLVOLUME);

        for (int b0 = 0; b0 < DFLB0; b0++) {
            for (int b1 = 0; b1 < DFLB1; b1++) {
                for (int b2 = 0; b2 < DFLB2; b2++) {
                    for (int b3 = 0; b3 < DFLB3; b3++) {
                        int i_lcl, icpu;
                        icpu = (b0 * DFLB1 * DFLB2 * DFLB3 + b1 * DFLB2 * DFLB3 + b2 * DFLB3 + b3) / 2;
                        i_lcl = icpu;

                        if ((b0 + b1 + b2 + b3) % 2 != 0) {
                            i_lcl += DFLVOLUME / 2 * Ns_GPU * Ns_GPU;
                            icpu += DFLVOLUME / 2;
                        }
                        if (imu != 0) { icpu = 8 * icpu + mu; }

                        for (int l = 0; l < Ns_GPU * Ns_GPU; l++) {
                            norm = sqrt(A_op[icpu][l].re * A_op[icpu][l].re + A_op[icpu][l].im * A_op[icpu][l].im) + 1.e-3;
                            Matstore[i_lcl + DFLVOLUME / 2 * l].re -= A_op[icpu][l].re;
                            if (norm > 1.e-12) { Matstore[i_lcl + DFLVOLUME / 2 * l].re /= norm; }
                            Matstore[i_lcl + DFLVOLUME / 2 * l].im -= A_op[icpu][l].im;
                            if (norm > 1.e-12) { Matstore[i_lcl + DFLVOLUME / 2 * l].im /= norm; }
                        }
                    }
                }
            }
        }
        comp = v_unorm_dble(Ns_GPU * Ns_GPU * DFLVOLUME, 1, Matstore);
        message(" diff=%.10e\n", comp);
        if (comp > 1.e-4) {
            icheck++;
            message("failure\n");
        }
    }
    error_root(icheck != 0, 1, "main [check_set_Aw_gpu.cu]", "CPU and GPU Aw do not coincide");

    message("(They should be 1.e-5 or so)\n");

    complex **wv, **wv_cpu, **test, *test_storage, z;

    double d[4];
    test_storage = (complex *)amalloc(DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(complex), 6);

    test = (complex **)malloc(Ns_GPU * sizeof(complex *));

    for (i = 0; i < Ns_GPU; i++) {
        test[i] = test_storage + i * DFLVOLUME * Ns_GPU;
    }

    wv = vflds_gpu() + Ns_GPU;
    wv_cpu = vflds() + Ns_GPU;

    copy_vflds2host(Ns_GPU, wv[0], test);

    z.re = -1.0;
    z.im = 0.0;

    for (i = 0; i < Ns_GPU; i++) {
        d[0] = v_unorm(Ns_GPU * DFLVOLUME, 1, test[i]);

        d[1] = v_unorm(DFLVOLUME * Ns_GPU, 1, wv_cpu[i]);

        mulc_vadd(DFLVOLUME * Ns_GPU, 2, wv_cpu[i], test[i], z);

        d[2] = v_unorm(DFLVOLUME * Ns_GPU, 1, wv_cpu[i]);

        message("column %d/%d max normalized difference =CPU=%.6e GPU=%.6e (GPU-CPU)/GPU=%.6e \n", i, Ns_GPU, d[0], d[1],
                d[2] / d[1]);
        if (d[2] / d[1] > 1.e-4) { icheck++; }
    }
    error_root(icheck != 0, 1, "main [check_set_Awhat_gpu.cu]", "vector fields do not coincide");

    message("End of test\n");
    message("------------------\n\n");

    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    return 0;
}
