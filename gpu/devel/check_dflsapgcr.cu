
/*******************************************************************************
*
* File check_dflsapgcr.c
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL) 
*
* CPU/GPU check program for the GPU deflated SAP+GCR solver over a configured
* sequence of gauge fields. It reports solver status, residual checks and
* timing; a nonzero exit status reports failed solver calls.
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
#include "random.h"
#include "flags.h"
#include "flags_gpu.h"

#include "utils.h"
#include "lattice.h"
#include "archive.h"
#include "uflds.h"
#include "sflds.h"
#include "linalg.h"
#include "dirac.h"
#include "dfl.h"
#include "sw_term.h"
}
#include "global.h"

#include "gpu.h"
#include "utils_gpu.h"
#include "vfields_gpu.h"
#include "dfl_gpu.h"
#include "uflds_gpu.h"
#include <cuda_runtime.h>
#include "linalg_gpu.h"
#include "linsolv_gpu.h"
#include "random_gpu.h"
#include "dirac_gpu.h"
#include "cuda_profiler_api.h"
#include "sw_term_gpu.h"
#include "linflds_gpu.h"

#include "utils_gpu.h"
#include "linalg_gpu.h"
#include "banner.h"

static struct {
    int nkv, nmx, istop;
    double mu, res;
} gcr_parms;

static int first, last, step;
static iodat_t iodat[1];
static char nbase[NAME_SIZE], cnfg_file[NAME_SIZE + 20];
static FILE *flog = nullptr;

static void read_run_parms(void) {
    if (my_rank_gpu == 0) {
        find_section("Run name");
        read_line("name", "%s", nbase);
    }

    bcast_char(nbase, NAME_SIZE);

    read_iodat("Configurations", "i", iodat);

    if (my_rank_gpu == 0) {
        read_line("first", "%d", &first);
        read_line("last", "%d", &last);
        read_line("step", "%d", &step);

        error_root((first < 1) || (last < first) || (step < 1) || ((last - first) % step != 0), 1,
                   "read_run_parms [check_dflsapgcr.c]", "Improper configuration range");
    }

    bcast_int(&first, 1);
    bcast_int(&last, 1);
    bcast_int(&step, 1);

    read_lat_parms("Lattice parameters", 0x2);
    print_lat_parms(0x2);

    read_bc_parms("Boundary conditions", 0x2);
    read_sap_parms("SAP", 0x3);
    print_sap_parms(0x3);

    read_dfl_parms("Deflation subspace");
    read_dfl_pro_parms("Deflation projection");
    read_dfl_gen_parms("Deflation subspace generation");
    print_dfl_parms(0x0);
}

static void read_gcr_parms(void) {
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

    bcast(&mu, 1);
    bcast(&res, 1);

    bcast_int(&eoflg, 1);
    bcast_int(&nkv, 1);
    bcast_int(&nmx, 1);
    bcast_int(&istop, 1);

    gcr_parms.mu = mu;
    gcr_parms.nkv = nkv;
    gcr_parms.nmx = nmx;
    gcr_parms.istop = istop;
    gcr_parms.res = res;

    (void)(set_tm_parms(eoflg));
}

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

    read_run_parms();
    read_gcr_parms();

    if (my_rank_gpu == 0) { fclose(fin); }
}

static void check_files(void) {
    error_gpu(name_size("%sn%d", nbase, last) >= NAME_SIZE, 1, "check_files [check_dflsapgcr.c]",
              "Configuration base name is too long");
    sprintf(cnfg_file, "%sn%d", nbase, last);
    check_iodat(iodat, "i", 0x1, cnfg_file);
}

int main(int argc, char *argv[]) {
    int icnfg, ncnfg;
    int ifail, status[3], avgstat[3];
    int nkv, nmx, istop;
    double mu, res;
    double m0, rho, nrm, del, resm;
    double wta;
    spinor_dble **psd;
    qflt rqsm;
    spinor_field_dble **psd_gpu;
    lat_parms_t lat;
    dfl_pro_parms_t dpr;
    tm_parms_t tm;

    mpi_init_gpu(argc, argv);
    if (my_rank_gpu == 0) {
        char filename[NAME_SIZE + 4];
        snprintf(filename, sizeof(filename), "%s.log", basename(argv[0]));
        flog = freopen(filename, "w", stdout);
    }
    openqcd_print_startup_banner();
    check_machine();

    message("\n");
    message("Check and performance of the deflated SAP+GCR solver\n");
    message("----------------------------------------------------\n\n");

    read_test_infile(argc, argv);

    start_ranlux(0, 1234);

    geometry_gpu();

    init_linalg_gpu();

    check_files();

    lat = lat_parms();
    m0 = lat.m0[0];
    set_sw_parms(m0);
    tm = tm_parms();
    mu = gcr_parms.mu;
    nkv = gcr_parms.nkv;
    nmx = gcr_parms.nmx;
    istop = gcr_parms.istop;
    res = gcr_parms.res;

    message("GCR parameters:\n");
    message("mu = %.6e\n", gcr_parms.mu);
    message("eoflg = %d\n", tm.eoflg);
    message("nkv = %d\n", nkv);
    message("nmx = %d\n", nmx);
    message("istop = %d\n", istop);
    message("res = %.2e\n\n", res);

    print_iodat("i", iodat);

    message("Configurations %sn%d -> %sn%d in steps of %d\n\n", nbase, first, nbase, last, step);

    dpr = dfl_pro_parms();

    /* Factor for Ns in case of DOUBLE_AW? */

    int sap_tmp = 1;
#if (SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3 > 256)
    sap_parms_t spr = sap_parms();
    int sap_vol = SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3;
    if ((spr.isolv == 0) || (sap_vol > 512)) { sap_tmp = 2; }
#endif

#ifdef DOUBLE_AW
    int awblk_tmp = 4; /* reserve_wsd_gpu(2) -> 4 ws fields */
#else
    int awblk_tmp = 2; /* reserve_ws_gpu(2) */
#endif

    /* psd_gpu = reserve_wsd_gpu(3) is live in current check: 6 ws fields */
    int persistent_wsd = 6;

    int peak_modes = persistent_wsd + Ns_GPU + ((3 + sap_tmp > awblk_tmp) ? (3 + sap_tmp) : awblk_tmp);

    int peak_solver = persistent_wsd + 2 + 2 + (2 * nkv + 1) + 3 + sap_tmp;
    /*              rsd fgcr-wsd fgcr-ws       Mop sap */

    int n_ws_gpu = ((peak_modes > peak_solver) ? peak_modes : peak_solver) + 1;

    alloc_ws_gpu(n_ws_gpu);
    wsd_uses_ws_gpu();

    alloc_wsd(5);

    alloc_wv_gpu(2 * dpr.nmx_gcr + 3);
    alloc_wv(2);

    alloc_wvd_gpu(2 * dpr.nkv + 4);
    alloc_ws(1);

    psd = reserve_wsd(3);
    psd_gpu = reserve_wsd_gpu(3);

    ncnfg = 0;
    avgstat[0] = 0;
    avgstat[1] = 0;
    avgstat[2] = 0;
    resm = 0.0;
    wta = 0.0;
    start_ranlux_gpu(0, 3423);

    for (icnfg = first; icnfg <= last; icnfg += step) {
        message("Configuration no %d\n\n", icnfg);

        sprintf(cnfg_file, "%sn%d", nbase, icnfg);
        read_flds(iodat, cnfg_file, 0x0, 0x1);
        set_ud_phase();
        copy_udflds2device();

        set_sw_parms(lat.m0[0]);
        dfl_modes_gpu(&ifail, status);

        message("Subspace generation: ifail = %d, status = %d,%d\n", ifail, status[0], status[1]);

        error_root(ifail < 0, 1, "main [check_dflsapgcr.c]", "Subspace generation failed");
        random_sd(VOLUME_TRD, 2, psd[0], 1.0);
        bnd_sd2zero(ALL_PTS, psd[0]);

        if (istop) {
            nrm = unorm_dble(VOLUME, 1, psd[0]);
        } else {
            rqsm = norm_square_dble(VOLUME, 1, psd[0]);
            nrm = sqrt(rqsm.q[0]);
        }
        copy_spinor2device_dble(psd[0], psd_gpu[0]);
        for (int ik = 0; ik < lat.nk; ik++) {
            message("Evaluating propagator with kappa = %f\n", lat.kappa[ik]);
            m0 = lat.m0[ik];

            set_sw_parms(m0);

            double t1 = MPI_Wtime();
            rho = dfl_sap_gcr_gpu(nkv, nmx, istop, res, mu, psd_gpu[0], psd_gpu[1], &ifail, status);
            double t2 = MPI_Wtime();

            set_sw_parms(m0);
            if ((!query_flags_gpu(SWD_UP2DATE_GPU)) || query_flags_gpu(SWD_E_INVERTED_GPU) ||
                query_flags_gpu(SWD_O_INVERTED_GPU)) {
                sw_term_gpu(NO_PTS);
            }
            Dw_dble_gpu(mu, psd_gpu[1], psd_gpu[2]);

            complex_dble c = { -1., 0 };
            mulc_spinor_add_dble_gpu(VOLUME, psd_gpu[2], psd_gpu[0], c);
            if (istop) {
                del = unorm_dble_gpu(VOLUME, 1, psd_gpu[2]);
            } else {
                del = norm_square_dble_gpu(VOLUME, 1, psd_gpu[2]);
                del = sqrt(del);
            }

            message("ifail = %d, status = %d,%d,%d\n", ifail, status[0], status[1], status[2]);
            message("rho   = %.2e, res   = %.2e\n", rho, res);
            message("check = %.2e, check = %.2e\n", del, del / nrm);
            message("time %e %e\n", lat.kappa[ik], t2 - t1);
            if (my_rank_gpu == 0) {
                if (ifail == 0) { ncnfg++; }
                avgstat[0] += status[0];
                avgstat[1] += status[1];
                avgstat[2] += status[2];
                wta += t2 - t1;
            }
        }
        cudaDeviceSynchronize();

        cudaProfilerStop();
    }

    message("Summary of results\n");
    message("------------------\n\n");

    message("Processed %d configurations\n", ncnfg);
    message("Solver failed in %d cases\n", lat.nk * ((last - first) / step + 1) - ncnfg);
    message("Maximal relative residue = %.1e\n", resm);
    if (my_rank_gpu == 0) {
        status[0] = (avgstat[0] + ncnfg / 2) / ncnfg;
        status[1] = (avgstat[1] + ncnfg / 2) / ncnfg;
        status[2] = (avgstat[2] + ncnfg / 2) / ncnfg;
        wta /= (double)(ncnfg);
    }
    message("Average status = %d,%d,%d\n", status[0], status[1], status[2]);
    message("Average time = %.2e sec (w/o preparatory steps)\n", wta);
    message("             = %.2e usec (per point, thread and GCR iteration)\n",
            (1.0e6 * wta) / ((double)(status[0]) * (double)(VOLUME_TRD)));
    message("\n");

    message("End of test\n");
    message("------------------\n\n");

    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    return (my_rank_gpu == 0) ? lat.nk * ((last - first) / step + 1) - ncnfg : 0;
}
