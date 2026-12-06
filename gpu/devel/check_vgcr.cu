
/*******************************************************************************
*
* File check_vgcr.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Test of the CPU and GPU little-Dirac inversions based on fgcr4vd. The local
* operator wrappers provide Awhat and preconditioned solves to the respective
* GCR interfaces for a common deflation subspace.
*
*
*******************************************************************************/

#define MAIN_PROGRAM

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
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
#include "linsolv.h"
}
#include "gpu.h"
#include "utils_gpu.h"
#include "vfields_gpu.h"
#include "dfl_gpu.h"
//#include "gpu_geometry.hu"
#include <cuda_runtime.h>
#include "linalg_gpu.h"
#include "linsolv_gpu.h"
#include "Awhat_dble_gpu.h"
#include "little_gpu.h"
#include "banner.h"

static int nvt = DFLVOLUME * Ns_GPU / 2;
static int nmx_gcr = 4;
static double res_gcr = 1.e-2;
static double tol = 1.e-2;
static int stat_gcr[2];

static void Dop(complex *vd, complex *wd) {
    Awhat(vd, wd);
}

static void Mop(complex_dble *vd, complex_dble *wd, complex_dble *zd) {
    int status;
    float res;
    double rn;
    complex **wvs = reserve_wv(3 + 2 * nmx_gcr);

    assign_vd2v(nvt, 2, vd, wvs[0]);
    rn = sqrt(vnorm_square(nvt, 3, wvs[0]));

    if ((rn * res_gcr) < tol) {
        res = (float)(tol / rn);
    } else {
        res = (float)(res_gcr);
    }

    (void)(gcr4v(nvt, Dop, wvs + 2, nmx_gcr, res, wvs[0], wvs[1], &status));

    if (status < 0) {
        (*stat_gcr) += nmx_gcr;
    } else {
        (*stat_gcr) += status;
    }

    assign_v2vd(nvt, 2, wvs[1], wd);
    Awhat_dble(wd, zd);
    release_wv();
}

static void Dop_dble(complex_dble *vd, complex_dble *wd) {
    Awhat_dble(vd, wd);
}

static void Dop_gpu(complex *vd, complex *wd) {
    Awhat_gpu(vd, wd);
}

static void Mop_gpu(complex_dble *vd, complex_dble *wd, complex_dble *zd) {
    int status;
    float res;
    double rn;
    complex **wvs = reserve_wv_gpu(3 + 2 * nmx_gcr);

    assign_vd2v_gpu(nvt, vd, wvs[0]);
    rn = sqrt(vnorm_square_gpu(nvt, 3, wvs[0]));

    if ((rn * res_gcr) < tol) {
        res = (float)(tol / rn);
    } else {
        res = (float)(res_gcr);
    }

    (void)(gcr4v_gpu(nvt, Dop_gpu, wvs + 2, nmx_gcr, res, wvs[0], wvs[1], &status));

    if (status < 0) {
        (*stat_gcr) += nmx_gcr;
    } else {
        (*stat_gcr) += status;
    }

    assign_v2vd_gpu(nvt, wvs[1], wd);
    Awhat_dble_gpu(wd, zd);

    release_wv_gpu();
}

static void Dop_dble_gpu(complex_dble *vd, complex_dble *wd) {
    Awhat_dble_gpu(vd, wd);
}

static struct {
    int nkv, nmx, istop;
    double mu, res;
} gcr_parms;

static int my_rank, first, last, step;
static char nbase[NAME_SIZE];
static FILE *flog = nullptr, *fin = nullptr;
static iodat_t iodat[1];

static void read_run_parms(void) {
    if (my_rank == 0) {
        find_section("Run name");
        read_line("name", "%s", nbase);
    }

    MPI_Bcast(nbase, NAME_SIZE, MPI_CHAR, 0, MPI_COMM_WORLD);

    read_iodat("Configurations", "i", iodat);

    if (my_rank == 0) {
        read_line("first", "%d", &first);
        read_line("last", "%d", &last);
        read_line("step", "%d", &step);

        error_root((first < 1) || (last < first) || (step < 1) || ((last - first) % step != 0), 1,
                   "read_run_parms [check_set_Awhat_gpu.cu]", "Improper configuration range");
    }

    MPI_Bcast(&first, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&last, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&step, 1, MPI_INT, 0, MPI_COMM_WORLD);

    read_lat_parms("Lattice parameters", 0x2);
    read_bc_parms("Boundary conditions", 0x3);
    read_sap_parms("SAP", 0x3);
    read_dfl_parms("Deflation subspace");
    read_dfl_pro_parms("Deflation projection");
    read_dfl_gen_parms("Deflation subspace generation");
}

static void read_gcr_parms(void) {
    int nkv, nmx, istop, eoflg;
    double mu, res;

    if (my_rank == 0) {
        find_section("GCR");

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

    (void)(set_tm_parms(eoflg));
}

int main(int argc, char *argv[]) {
    int icnfg, mu;
    int nkv, nmx, istop, icheck = 0;
    double res;
    double m0;

    dfl_grid_t *dfl_grid;

    spinor **ps;
    spinor_field **ps_gpu;

    lat_parms_t lat;
    dfl_parms_t dfl;
    dfl_pro_parms_t dpr;
    tm_parms_t tm;
    int i, bs[4];
    double comp, norm;
    complex_dble **A_op;
    complex_dble **A_opgpu, *Matstore = nullptr;
    Aw_dble_t Aw;
    cudaError_t err;

    complex **wv, **test, *test_storage;
    complex_dble **wvd, **wvd_cpu, **test_dble, *test_dble_storage, z_dble;
    qflt rqsm;
    double d[4];
    int status[3];

    mpi_init(argc, argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    if (my_rank == 0) {
        flog = freopen("check_gcr.log", "w", stdout);
        fin = freopen("check_gcr.in", "r", stdin);

        printf("\n");
        printf("Check the generation of Aw_Op matrices\n");
        printf("----------------------------------------------------\n\n");
        print_lattice_sizes();
    }

    read_run_parms();
    read_gcr_parms();

    if (my_rank == 0) { fclose(fin); }

    check_machine();
    print_lat_parms(0x2);
    print_bc_parms(0x3);
    print_sap_parms(0x1);
    print_dfl_parms(0x0);

    start_ranlux(0, 1234);
    geometry();
    //    check_files();

    init_gpu();
    init_linalg_gpu();

    lat = lat_parms();
    m0 = lat.m0[0];
    message("Read mass %.6e\n", m0);
    set_sw_parms(m0);
    tm = tm_parms();
    nkv = gcr_parms.nkv;
    nmx = gcr_parms.nmx;
    istop = gcr_parms.istop;
    res = gcr_parms.res;

    if (my_rank == 0) {
        printf("GCR parameters:\n");
        printf("eoflg = %d\n", tm.eoflg);
        printf("nkv = %d\n", nkv);
        printf("nmx = %d\n", nmx);
        printf("istop = %d\n", istop);
        printf("res = %.2e\n\n", res);

        print_iodat("i", iodat);

        printf("Configurations %sn%d -> %sn%d in steps of %d\n\n", nbase, first, nbase, last, step);
        fflush(flog);
    }
    bs[0] = DFLBS0;
    bs[1] = DFLBS1;
    bs[2] = DFLBS2;
    bs[3] = DFLBS3;
    set_dfl_parms(bs, Ns_GPU);

    dfl = dfl_parms();
    dpr = dfl_pro_parms();
    set_dfl_geometry();
    alloc_bgr(SAP_BLOCKS);
    alloc_bgr(DFL_BLOCKS);

    dfl_grid = dfl_geometry();

    if (Ns_GPU <= (2 * nkv)) {
        alloc_ws(2 * nkv + 12);
        alloc_ws_gpu(2 * nkv + 2 + 3 + Ns_GPU);
    } else {
        alloc_ws(Ns_GPU + 16);
        alloc_ws_gpu(2 * Ns_GPU + 6 + 3);
    }
    alloc_wsd(11);
    alloc_wsd_gpu(11);

    alloc_wv(2 * nmx_gcr + 2 * nkv + 3);
    alloc_wv_gpu(2 * nmx_gcr + 2 * nkv + 3);

    alloc_wvd(2 * nkv + 5);
    alloc_wvd_gpu(2 * nkv + 5);

    if (my_rank == 0) {
        printf("blocs sizes cpu %d %d %d %d \n", dfl.bs[0], dfl.bs[1], dfl.bs[2], dfl.bs[3]);

        printf("blocs sizes gpu %d %d %d %d \n", DFLBS0, DFLBS1, DFLBS2, DFLBS3);

        printf("number of blocs %d %d %d %d \n", DFLB0, DFLB1, DFLB2, DFLB3);

        printf("dfl_grid->nb= %d \n", dfl_grid->nb);
        printf("dfl_grid_>nbb= %d \n", dfl_grid->nbb);
        printf("DFLVOLUME= %d \n", DFLVOLUME);
        printf("DFLFACE0= %d \n", DFLFACE0);
        printf("DFLFACE1= %d \n", DFLFACE1);
        printf("DFLFACE2= %d \n", DFLFACE2);
        printf("DFLFACE3= %d \n", DFLFACE3);
    }

    ps = reserve_ws(Ns_GPU + 2);

    ps_gpu = reserve_ws_gpu(Ns_GPU);
    // ORRIBLE REDO THIS PROPERLY!!this is needed for the dfl space
    set_dfl_subspace_spinor_gpu(ps_gpu);
    test_storage = (complex *)amalloc(DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(complex), 5);
    test_dble_storage = (complex_dble *)amalloc(DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(complex_dble), 6);

    test = (complex **)malloc(Ns_GPU * sizeof(complex *));
    test_dble = (complex_dble **)malloc(Ns_GPU * sizeof(complex_dble *));

    for (i = 0; i < Ns_GPU; i++) {
        test[i] = test_storage + i * DFLVOLUME * Ns_GPU;
        test_dble[i] = test_dble_storage + i * DFLVOLUME * Ns_GPU;
    }

    for (icnfg = first; icnfg <= last; icnfg += step) {
        /*read_flds(iodat, cnfg_file, 0x0, 0x1);*/
        random_ud();
        set_ud_phase();
        sw_term(NO_PTS);

        assign_ud2u();
        assign_swd2sw();
        assign_ud2ubgr(SAP_BLOCKS);
        assign_swd2swbgr(SAP_BLOCKS, NO_PTS);

        copy_udflds2device();

        ucom_gpu();
        ftensor_gpu();
        sw_term_gpu();
        assign_ud2u_gpu();

        copy_uflds2sap();

        for (i = 0; i < Ns_GPU; i++) {
            random_s(VOLUME, 1, ps[i], 1.0f);
            copy_spinor2device(ps[i], ps_gpu[i]);
        }

        if (my_rank == 0) {
            printf("Generate dfl Awhat matrices on the CPU\n\n");
            fflush(flog);
        }
        dfl_subspace(ps);
        set_Awhat(m0 * 1.1);

        if (my_rank == 0) {
            printf("Generate dfl Awhat matrices on the GPU\n\n");
            fflush(flog);
        }
        set_flags(ERASED_AW);
        set_flags(ERASED_AWHAT);

        dfl_subspace_gpu(ps_gpu);

        wv = vflds_gpu() + Ns_GPU;

        wvd = vdflds_gpu();
        wvd_cpu = vdflds();
        set_Awhat_gpu(m0 * 1.1);
        last_error_check();

        complex **wv_cpu = reserve_wv(4 + 2 * nmx_gcr);
        complex **wv_gpu = reserve_wv_gpu(4 + 2 * nmx_gcr);

        complex_dble **wvd_cpu = reserve_wvd(4 + 2 * nkv);
        complex_dble **wvd_gpu = reserve_wvd_gpu(4 + 2 * nkv);
        int i;
        complex **test, *test_storage;
        complex_dble **testd, *testd_storage;
        complex z = { -1, 0 };
        complex_dble zd = { -1.0, 0.0 };
        double d;

        test_storage = (complex *)amalloc(DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(complex), 5);
        test = (complex **)malloc(Ns_GPU * sizeof(complex *));
        testd_storage = (complex_dble *)amalloc(DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(complex_dble), 5);
        testd = (complex_dble **)malloc(Ns_GPU * sizeof(complex_dble *));

        for (i = 0; i < Ns_GPU; i++) {
            test[i] = test_storage + i * DFLVOLUME * Ns_GPU;
            testd[i] = testd_storage + i * DFLVOLUME * Ns_GPU;
        }

        for (i = 0; i < 2; i++) {
            random_v(nvt, 1, wv_cpu[i], 1.0f);
        }

        for (i = 0; i < 2; i++) {
            random_vd(nvt, 1, wvd_cpu[i], 1.0f);
        }

        (void)(gcr4v(nvt, Dop, wv_cpu + 2, nmx_gcr, res, wv_cpu[0], wv_cpu[1], status));

        copy_vflds2device(1, wv_cpu, wv_gpu[0]);
        (void)(gcr4v_gpu(nvt, Dop_gpu, wv_gpu + 2, nmx_gcr, res, wv_gpu[0], wv_gpu[1], status));

        copy_vflds2host(1, wv_gpu[1], test + 1);

        mulc_vadd(nvt, 2, test[1], wv_cpu[1], z);

        d = sqrt(double(vnorm_square(nvt, 1, test[1])) / double(vnorm_square(nvt, 1, wv_cpu[1])));

        message("\n gcr normalized difference =%.2e \n", d);
        message("(They should be 1.e-8 or so)\n");

        copy_vdflds2device(1, wvd_cpu, wvd_gpu[0]);

        (void)(fgcr4vd(nvt, Dop_dble, Mop, wvd_cpu + 2, nkv, nmx_gcr, res, wvd_cpu[0], wvd_cpu[1], status));

        (void)(fgcr4vd_gpu(nvt, Dop_dble_gpu, Mop_gpu, wvd_gpu + 2, nkv, nmx_gcr, res, wvd_gpu[0], wvd_gpu[1], status));
        fflush(stdout);
        copy_vdflds2host(2, wvd_gpu[0], testd);

        mulc_vadd_dble(nvt, 2, testd[1], wvd_cpu[1], zd);

        d = sqrt(double(vnorm_square_dble(nvt, 1, testd[1]).q[0]) / double(vnorm_square_dble(nvt, 1, wvd_cpu[1]).q[0]));

        //          for (int ix=0;ix<nvt;ix++) printf("XX %e %e\n",test[1][ix].re,wv_cpu[1][ix].re);
        message("\n fgcr4vd normalized difference =%.2e \n", d);
        message("(They should be 1.e-8 or so)\n");

        release_wv();
        release_wv_gpu();
        release_wvd();
        release_wvd_gpu();
        fflush(stdout);
        MPI_Finalize();
        return 0;
    }

    if (my_rank == 0) {
        printf("End of test\n");
        printf("------------------\n\n");

        fclose(flog);
    }

    mpi_finalize_gpu();
    exit(0);
}
