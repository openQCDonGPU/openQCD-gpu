
/*******************************************************************************
*
* File check_sap.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Comparison between CPU and GPU versions of the SAP
* 
* call with 
*      check_sap -i <inputfile>
* for the checks for different boundary conditions and the two types of the SW term
*
* The two block solvers as well as the two possible tm terms are all checked.
*
*******************************************************************************/
#define MAIN_PROGRAM

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <libgen.h>

extern "C" {
#include "su3.h"
#include "random.h"
#include "su3fcts.h"
#include "flags.h"
#include "flags_gpu.h"

#include "utils.h"
#include "lattice.h"
#include "uflds.h"
#include "sflds.h"
#include "linalg.h"
#include "sw_term.h"
#include "dirac.h"
#include "sap.h"
#include "linsolv.h"
#include "archive.h"
}
#include "data_gpu.h"
#include "linsolv_gpu.h"
#include "linalg_gpu.h"
#include "gpu.h"
#include "dirac_gpu.h"
#include "utils_gpu.h"
#include "global.h"
#include "linalg_gpu.h"
#include "linflds_gpu.h"
#include "sap_gpu.h"
#include "uflds_gpu.h"
#include "sw_term_gpu.h"

#include "cuda_profiler_api.h"
#include "banner.h"

static int first, last, step;
static iodat_t iodat[1];
static char nbase[NAME_SIZE], cnfg_file[NAME_SIZE + 20];

static void read_test_infile(int argc, char *argv[]) {
    int ifile;

    FILE *fin = nullptr;
    if (my_rank_gpu == 0) {
        ifile = find_opt(argc, argv, "-i");
        error_root((ifile == 0), 1, "read_test_infile", "Syntax: -i <filename> ");

        fin = freopen(argv[ifile + 1], "r", stdin);
        error_root(fin == nullptr, 1, "read_test_infile", "Unable to open input file");

        // find_section("Run name");
        // read_line("name", "%s", nbase);
    }

    //    bcast_char(nbase, NAME_SIZE);
    //
    //  read_iodat("Configurations", "i", iodat);

    /* if (my_rank_gpu == 0) {
        read_line("first", "%d", &first);
        read_line("last", "%d", &last);
        read_line("step", "%d", &step);

        error_root((first < 1) || (last < first) || (step < 1) || ((last - first) % step != 0), 1,
                   "read_run_parms [check_sapgcr.c]", "Improper configuration range");
    }

    bcast_int(&first, 1);
    bcast_int(&last, 1);
    bcast_int(&step, 1);
*/

    print_lattice_sizes();

    read_lat_parms("Lattice parameters", 0x2);
    print_lat_parms(0x2);

    read_bc_parms("Boundary conditions", 0x3);
    print_bc_parms(2);

    read_sap_parms("SAP", 0x3);
    print_sap_parms(0x3);

    if (my_rank_gpu == 0) { fclose(fin); }
}

static void check_files(void) {
    error_gpu(name_size("%sn%d", nbase, last) >= NAME_SIZE, 1, "check_files [check_sapgcr.c]",
              "Configuration base name is too long");
    sprintf(cnfg_file, "%sn%d", nbase, last);
    check_iodat(iodat, "i", 0x1, cnfg_file);
}

int main(int argc, char *argv[]) {
    spinor **ps;
    spinor_field **psg;
    int nkv = 7, icnfg;
    FILE *flog = nullptr;
    sap_parms_t spr;
    lat_parms_t lat;
    double m0;

    mpi_init_gpu(argc, argv);

    if (my_rank_gpu == 0) {
        char log_file[NAME_SIZE + 4];
        snprintf(log_file, sizeof(log_file), "%s.log", basename(argv[0]));
        flog = freopen(log_file, "w", stdout);
    }
    openqcd_print_startup_banner();
    check_machine();

    message("\n");
    message("Compare CPU and GPU version of SAP inverter\n");
    message("----------------------------------------\n\n");
    read_test_infile(argc, argv);

    start_ranlux(0, 12345);
    geometry_gpu();

    lat = lat_parms();
    m0 = lat.m0[0];
    set_sw_parms(m0);

    alloc_wsd(3);
    alloc_ws(2 * nkv + 3);
    alloc_wsd_gpu(4);
    alloc_ws_gpu(2 * nkv + 6);

    ps = reserve_ws(3);
    psg = reserve_ws_gpu(4);

    sw_term(NO_PTS);

    assign_ud2u();
    assign_swd2sw();

    alloc_bgr(SAP_BLOCKS);

    spr = sap_parms();
    error_root(spr.ncy == 0, 1, "sap_gcr [sap_gcr.c]", "SAP parameters are not set");

    init_linalg_gpu();
    check_files();

    int ierr = 0;

    first = 0;
    last = 0;
    step = 1;

    for (icnfg = first; icnfg <= last; icnfg += step) {
        message("Configuration no %d\n\n", icnfg);

        sprintf(cnfg_file, "%sn%d", nbase, icnfg);

        random_ud();
        set_bc();
        set_ud_phase();

        set_ud_phase();
        sw_term(NO_PTS);
        assign_ud2ubgr(SAP_BLOCKS);
        copy_udflds2device();
        assign_ud2u_gpu();

        for (int eoflag = 0; eoflag < 2; eoflag++) {
            for (int isolv = 0; isolv < 2; isolv++) {
                random_s(VOLUME, 3, ps[0], 1);
                random_s(VOLUME, 3, ps[1], 1);
                bnd_s2zero(ALL_PTS, ps[0]);
                bnd_s2zero(ALL_PTS, ps[1]);

                copy_spinor2device(ps[0], psg[0]);
                copy_spinor2device(ps[1], psg[1]);

                set_tm_parms(eoflag);

                if (isolv == 0) {
                    assign_swd2swbgr(SAP_BLOCKS, NO_PTS);
                } else {
                    assign_swd2swbgr(SAP_BLOCKS, ODD_PTS);
                }
                if (isolv == 0) {
                    set_sap_fields(NO_PTS);
                } else {
                    set_sap_fields(ODD_PTS);
                }

                assign_sd2sap(psg[0], psg[2]);
                assign_sd2sap(psg[1], psg[3]);

                for (int i = 0; i < 3; i++) {
                    sap_gpu(0.102, isolv, 4, psg[2], psg[3]);
                }

                assign_sap2sd(psg[2], psg[0]);
                assign_sap2sd(psg[3], psg[1]);

                for (int i = 0; i < 3; i++) {
                    sap(0.102, isolv, 4, ps[0], ps[1]);
                }

                copy_spinor2host(psg[0], ps[2]);
                mulr_spinor_add(VOLUME, 1, ps[2], ps[0], -1);

                float nnn0 = unorm(VOLUME, 1, ps[0]);
                float nnn = unorm(VOLUME, 1, ps[2]);
                message("isolv = %d eoflag = %d S0 abs %e rel %e %e", isolv, eoflag, nnn, nnn / nnn0, nnn0);
                if (nnn / nnn0 > 1.e-6 || nnn0 < 1.e-4) { ierr++; }

                copy_spinor2host(psg[1], ps[2]);

                nnn0 = unorm(VOLUME, 1, ps[2]);
                mulr_spinor_add(VOLUME, 1, ps[2], ps[1], -1);
                nnn = unorm(VOLUME, 1, ps[2]);
                if (nnn / nnn0 > 1.e-6 || nnn0 < 1.e-4) { ierr++; }

                message(" S1 abs %e  rel %e %e\n", nnn, nnn / nnn0, nnn0);
            }
        }
    }
    message("End of test\n");
    message("------------------\n\n");
    if (my_rank_gpu == 0) { fclose(flog); }

    mpi_finalize_gpu();

    return (ierr > 0);
}
