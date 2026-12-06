
/*******************************************************************************
*
* File check_update_Awblk_gpu.cu
*
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* CPU/GPU regression check for a mass update of the block-diagonal little
* Dirac operator. The program builds Awblk, changes the bare mass, updates
* the CPU and GPU Ablk, P and optional S matrices, then compares their
* matching even-odd block layouts.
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
#include "sw_term_gpu.h"
#include "gpu.h"
#include "utils_gpu.h"
#include "vfields_gpu.h"
#include "dfl_gpu.h"
#include "linflds_gpu.h"
#include "uflds_gpu.h"

#include <cuda_runtime.h>
#include "linalg_gpu.h"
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
    int icheck = 0;
    double m0;
    static FILE *flog = nullptr;

    spinor **ps;
    spinor_field **ps_gpu;

    lat_parms_t lat;
    dfl_pro_parms_t dpr;
    int i, bs[4];
    double comp, norm;
    complex_dble **S = nullptr, **P, **Ablk;
    complex_dble *Sgpu = nullptr, *Pgpu, *Ablkgpu, *Matstore = nullptr;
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
    message("Check the update of Awblk P and S matrices\n");
    message("----------------------------------------------------\n\n");

    read_test_infile(argc, argv);

    start_ranlux(0, 1234);
    geometry_gpu();

    init_linalg_gpu();

    lat = lat_parms();
    m0 = lat.m0[0];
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

    for (i = 0; i < Ns_GPU; i++) {
        random_s(VOLUME, 1, ps[i], 1.0f);
        bnd_s2zero(ALL_PTS, ps[i]);
        copy_spinor2device(ps[i], ps_gpu[i]);
    }

    message("Generate and update dfl Awblk P S matrices on the CPU\n\n");

    dfl_subspace(ps);
    set_Awblk(m0);
    set_tm_parms(0);
    set_sw_parms(1.1 * m0);
    update_Awblk(1.1 * m0);
    set_tm_parms(1);
    set_sw_parms(m0);

    message("Generate and update dfl Awblk P S matrices on the GPU\n\n");

    dfl_subspace_gpu(ps_gpu);
    set_Awblk_gpu(m0);
    set_tm_parms(0);
    set_sw_parms(1.1 * m0);
    update_Awblk_gpu(1.1 * m0);

    Aw = Awop_dble();
    Ablk = Aw.Ablk;
    P = get_P_S_mat();
    if (lat.isw == 0) { S = P + DFLVOLUME; }

    Aw = Awop_dble_gpu();
    Ablkgpu = Aw.Ablk[0];
    Pgpu = get_P_S_mat_gpu();
    if (lat.isw == 0) { Sgpu = Pgpu + DFLVOLUME * Ns_GPU * Ns_GPU; }

    if (Matstore == nullptr) { Matstore = (complex_dble *)malloc(Ns_GPU * Ns_GPU * DFLVOLUME * sizeof(*Matstore)); }

    message("Comparing Awblk from CPU with GPU version\n");

    err = cudaMemcpy(Matstore, Ablkgpu, DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(*Ablkgpu), cudaMemcpyDeviceToHost);
    error_check(err);

    norm = vnorm_square_dble(Ns_GPU * Ns_GPU * DFLVOLUME, 2, Matstore).q[0];
    for (int b0 = 0; b0 < DFLB0; b0++) {
        for (int b1 = 0; b1 < DFLB1; b1++) {
            for (int b2 = 0; b2 < DFLB2; b2++) {
                for (int b3 = 0; b3 < DFLB3; b3++) {
                    int icpu;
                    icpu = (b0 * DFLB1 * DFLB2 * DFLB3 + b1 * DFLB2 * DFLB3 + b2 * DFLB3 + b3) / 2;
                    i = icpu;

                    if ((b0 + b1 + b2 + b3) % 2 != 0) {
                        i += DFLVOLUME / 2 * Ns_GPU * Ns_GPU;
                        icpu += DFLVOLUME / 2;
                    }

                    for (int l = 0; l < Ns_GPU * Ns_GPU; l++) {
                        Matstore[i + DFLVOLUME / 2 * l].re -= Ablk[icpu][l].re;
                        Matstore[i + DFLVOLUME / 2 * l].im -= Ablk[icpu][l].im;
                    }
                }
            }
        }
    }
    comp = vnorm_square_dble(Ns_GPU * Ns_GPU * DFLVOLUME, 2, Matstore).q[0] / norm;
    message(" diff=%.10e\nShould be 10^-14 or so\n\n", comp);
    if (sqrt(comp) > 1.e-6) { icheck++; }
    error_root(icheck != 0, 1, "main [check_update_Awblk_gpu.cu]", "CPU and GPU Awblk do not coincide");

    message("Comparing P Matrix from CPU with GPU version\n");

    err = cudaMemcpy(Matstore, Pgpu, DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(*Pgpu), cudaMemcpyDeviceToHost);
    error_check(err);

    norm = vnorm_square_dble(Ns_GPU * Ns_GPU * DFLVOLUME, 2, Matstore).q[0];
    for (int b0 = 0; b0 < DFLB0; b0++) {
        for (int b1 = 0; b1 < DFLB1; b1++) {
            for (int b2 = 0; b2 < DFLB2; b2++) {
                for (int b3 = 0; b3 < DFLB3; b3++) {
                    int icpu;
                    icpu = (b0 * DFLB1 * DFLB2 * DFLB3 + b1 * DFLB2 * DFLB3 + b2 * DFLB3 + b3) / 2;
                    i = icpu;

                    if ((b0 + b1 + b2 + b3) % 2 != 0) {
                        i += DFLVOLUME / 2 * Ns_GPU * Ns_GPU;
                        icpu += DFLVOLUME / 2;
                    }

                    for (int l = 0; l < Ns_GPU * Ns_GPU; l++) {
                        Matstore[i + DFLVOLUME / 2 * l].re -= P[icpu][l].re;
                        Matstore[i + DFLVOLUME / 2 * l].im -= P[icpu][l].im;
                    }
                }
            }
        }
    }
    comp = vnorm_square_dble(Ns_GPU * Ns_GPU * DFLVOLUME, 2, Matstore).q[0] / norm;
    message(" diff=%.10e\nShould be 10^-14 or so\n\n", comp);
    if (sqrt(comp) > 1.e-6) { icheck++; }
    error_root(icheck != 0, 1, "main [check_update_Awblk_gpu.cu]", "CPU and GPU P matrix do not coincide");

    if (lat.isw == 0) {
        message("Comparing S Matrix from CPU with GPU version\n");

        err = cudaMemcpy(Matstore, Sgpu, DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(*Sgpu), cudaMemcpyDeviceToHost);
        error_check(err);

        norm = vnorm_square_dble(Ns_GPU * Ns_GPU * DFLVOLUME, 2, Matstore).q[0];
        for (int b0 = 0; b0 < DFLB0; b0++) {
            for (int b1 = 0; b1 < DFLB1; b1++) {
                for (int b2 = 0; b2 < DFLB2; b2++) {
                    for (int b3 = 0; b3 < DFLB3; b3++) {
                        int icpu;
                        icpu = (b0 * DFLB1 * DFLB2 * DFLB3 + b1 * DFLB2 * DFLB3 + b2 * DFLB3 + b3) / 2;
                        i = icpu;

                        if ((b0 + b1 + b2 + b3) % 2 != 0) {
                            i += DFLVOLUME / 2 * Ns_GPU * Ns_GPU;
                            icpu += DFLVOLUME / 2;
                        }

                        for (int l = 0; l < Ns_GPU * Ns_GPU; l++) {
                            Matstore[i + DFLVOLUME / 2 * l].re -= S[icpu][l].re;
                            Matstore[i + DFLVOLUME / 2 * l].im -= S[icpu][l].im;
                        }
                    }
                }
            }
        }
        comp = vnorm_square_dble(Ns_GPU * Ns_GPU * DFLVOLUME, 2, Matstore).q[0] / norm;
        message(" diff=%.10e\nShould be 10^-14 or so\n\n", comp);
        if (sqrt(comp) > 1.e-6) { icheck++; }
        error_root(icheck != 0, 1, "main [check_update_Awblk_gpu.cu]", "CPU and GPU S matrix do not coincide");
    } else {
        message("Skipping S Matrix comparison for isw=1 (S matrix is not allocated)\n\n");
    }

    message("End of test\n");
    message("------------------\n\n");
    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    return 0;
}
