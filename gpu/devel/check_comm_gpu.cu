/*******************************************************************************
*
* File check_comm_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Dedicated communication benchmark for the GPU layer, run at the PRODUCTION
* geometry / rank grid. See DESIGN_check_comm.md.
*
*   PASS 0 : structural verification (build with -DCOMM_SELFTEST so that
*            geometry_gpu() prints "COMM-SELFTEST OVERALL: ...").
*   PASS 1 : effective bandwidth of each comm routine in isolation.
*   PASS 2 : shadowing / overlap of the halo behind the operator bulk.
*
* Requires the two library hooks (already applied): mpi_HaloExc_payload_bytes()
* [gpu.h] and set_awhat_skip_comm() [Awhat_dble_gpu.h]. Uses the same input file
* as check_dflsapgcr (geometry + dfl/gcr parameters).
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
#include "sw_term_gpu.h"
#include "linflds_gpu.h"
#include "little_gpu.h"
#include "Awhat_dble_gpu.h"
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
                   "read_run_parms [check_comm_gpu.cu]", "Improper configuration range");
    }
    bcast_int(&first, 1);
    bcast_int(&last, 1);
    bcast_int(&step, 1);

    read_lat_parms("Lattice parameters", 0x2);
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
        error_root((ifile == 0), 1, "read_test_infile", "Syntax: -i <filename>");
        fin = freopen(argv[ifile + 1], "r", stdin);
        error_root(fin == nullptr, 1, "read_test_infile", "Unable to open input file %s", argv[ifile + 1]);
    }
    print_lattice_sizes();
    read_run_parms();
    read_gcr_parms();
    if (my_rank_gpu == 0) { fclose(fin); }
}

static inline double now_synced(void) {
    cudaDeviceSynchronize();
    return MPI_Wtime();
}

int main(int argc, char *argv[]) {
    int ifail, status[3];
    double mu, m0;
    lat_parms_t lat;
    dfl_pro_parms_t dpr;

    mpi_init_gpu(argc, argv);
    if (my_rank_gpu == 0) {
        char filename[NAME_SIZE + 4];
        snprintf(filename, sizeof(filename), "%s.log", basename(argv[0]));
        flog = freopen(filename, "w", stdout);
    }
    openqcd_print_startup_banner();
    check_machine();

    message("\n");
    message("Dedicated GPU communication benchmark (check_comm_gpu)\n");
    message("------------------------------------------------------\n\n");

    read_test_infile(argc, argv);
    start_ranlux(0, 1234);

    /* PASS 0 (structural) is emitted here by geometry_gpu() when built with
       -DCOMM_SELFTEST. */
    geometry_gpu();
    init_linalg_gpu();

    lat = lat_parms();
    m0 = lat.m0[0];
    set_sw_parms(m0);
    mu = gcr_parms.mu;

    dpr = dfl_pro_parms();

    /* workspaces (mirror check_dflsapgcr so dfl_modes_gpu / Awhat are happy) */
    if (Ns_GPU <= (2 * gcr_parms.nkv)) {
        alloc_ws_gpu(2 * gcr_parms.nkv + 5 + Ns_GPU);
    } else {
        alloc_ws_gpu(2 * Ns_GPU + 5);
    }
    alloc_wsd(5);
#ifdef DOUBLE_AW
    alloc_wsd_gpu(5 + Ns_GPU);
#else
    alloc_wsd_gpu(5);
#endif
    alloc_wv_gpu(2 * dpr.nmx_gcr + 4);
    alloc_wv(2);
    alloc_wvd_gpu(2 * dpr.nkv + 6);
    alloc_ws(1);

    start_ranlux_gpu(0, 3423);

    /* one production gauge config + deflation subspace + coarse operator */
    sprintf(cnfg_file, "%sn%d", nbase, first);
    read_flds(iodat, cnfg_file, 0x0, 0x1);
    set_ud_phase();
    copy_udflds2device();
    set_sw_parms(m0);
    dfl_modes_gpu(&ifail, status);
    error_gpu(ifail < 0, 1, "check_comm_gpu", "dfl_modes_gpu failed");
    set_Awhat_gpu(mu);

    /* coarse-vector workspace (little Dirac vectors) */
    complex **wv = reserve_wv_gpu(2);
    complex_dble **wvd = reserve_wvd_gpu(2);
    complex *v = wv[0], *w = wv[1];
    complex_dble *vd = wvd[0];

    const int WARM = 20, MEAS = 200;

    /* ===================== PASS 1 : comm-only effective BW ================= */
    message("\n=== PASS 1 : effective bandwidth (comm only) ===\n");
    {
        unsigned long P = mpi_HaloExc_payload_bytes(EXCH_DFL_VEC_HALF_FLT);
        for (int i = 0; i < WARM; i++) {
            dfl_start_vcom_gpu(0, v);
            dfl_wait_vcom_gpu();
        }
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = now_synced();
        for (int i = 0; i < MEAS; i++) {
            dfl_start_vcom_gpu(0, v);
            dfl_wait_vcom_gpu();
        }
        double dt = (now_synced() - t0) / MEAS;
        double bw = (dt > 0.0) ? P / dt / 1e9 : 0.0;
        message("  DFL halo SP : payload %lu B | %.2f us/exch | eff %.2f GB/s (one-way)\n", P, dt * 1e6, bw);
    }
    {
        unsigned long P = mpi_HaloExc_payload_bytes(EXCH_DFL_VEC_HALF_DBLE);
        for (int i = 0; i < WARM; i++) {
            dfl_start_vcom_dble_gpu(0, vd);
            dfl_wait_vcom_dble_gpu();
        }
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = now_synced();
        for (int i = 0; i < MEAS; i++) {
            dfl_start_vcom_dble_gpu(0, vd);
            dfl_wait_vcom_dble_gpu();
        }
        double dt = (now_synced() - t0) / MEAS;
        double bw = (dt > 0.0) ? P / dt / 1e9 : 0.0;
        message("  DFL halo DP : payload %lu B | %.2f us/exch | eff %.2f GB/s (one-way)\n", P, dt * 1e6, bw);
    }
    {
        const int n = 2 * Ns_GPU;
        double *dbuf = nullptr;
        cudaMalloc(&dbuf, n * sizeof(double));
        cudaMemset(dbuf, 0, n * sizeof(double));
        for (int i = 0; i < WARM; i++) {
            MPI_Allreduce(MPI_IN_PLACE, dbuf, n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = now_synced();
        for (int i = 0; i < MEAS; i++) {
            MPI_Allreduce(MPI_IN_PLACE, dbuf, n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        }
        double dt = (now_synced() - t0) / MEAS;
        cudaFree(dbuf);
        message("  global sum  : n=%d dbl | %.2f us/call (latency-bound)\n", n, dt * 1e6);
    }

    /* ===================== PASS 2 : overlap with operator bulk ============= */
    message("\n=== PASS 2 : overlap with operator bulk ===\n");
    {
        set_awhat_skip_comm(0);
        for (int i = 0; i < WARM; i++) {
            Awhat_gpu(v, w);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = now_synced();
        for (int i = 0; i < MEAS; i++) {
            Awhat_gpu(v, w);
        }
        double T_full = (now_synced() - t0) / MEAS;

        set_awhat_skip_comm(1);
        for (int i = 0; i < WARM; i++) {
            Awhat_gpu(v, w);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        t0 = now_synced();
        for (int i = 0; i < MEAS; i++) {
            Awhat_gpu(v, w);
        }
        double T_comp = (now_synced() - t0) / MEAS;
        set_awhat_skip_comm(0);

        for (int i = 0; i < WARM; i++) {
            dfl_start_vcom_gpu(0, v);
            dfl_wait_vcom_gpu();
        }
        MPI_Barrier(MPI_COMM_WORLD);
        t0 = now_synced();
        for (int i = 0; i < MEAS; i++) {
            dfl_start_vcom_gpu(0, v);
            dfl_wait_vcom_gpu();
        }
        double T_comm = (now_synced() - t0) / MEAS;

        double exposed = T_full - T_comp;
        if (exposed < 0.0) { exposed = 0.0; }
        double shadow = (T_comm > 0.0) ? (1.0 - exposed / T_comm) : 0.0;
        double T_ideal = (T_comm > T_comp ? T_comm : T_comp);

        message("  Awhat SP : T_full=%.2f  T_comp(bulk)=%.2f  T_comm=%.2f us\n", T_full * 1e6, T_comp * 1e6, T_comm * 1e6);
        message("             exposed_comm=%.2f us  shadow=%.0f%% (1=hidden)  T_ideal(overlap)=%.2f us\n", exposed * 1e6,
                100.0 * shadow, T_ideal * 1e6);
    }

    message("\n=== check_comm_gpu : done ===\n");
    release_wv_gpu();
    release_wvd_gpu();
    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();
    return 0;
}
