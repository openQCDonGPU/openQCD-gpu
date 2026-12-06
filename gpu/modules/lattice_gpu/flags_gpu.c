
/*******************************************************************************
*
* File flags_gpu.c
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
*               2022-2024 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Flags data base input and query programs.
*
*   void set_flags_gpu(event_t event)
*     Reports an event to the data base, where some of the global field
*     arrays are changed.
*
*   int query_flags_gpu(query_t query)
*     Queries the data base on the status of the global field arrays.
*     The program returns 1 or 0 depending on whether the answer to the
*     specified query is "yes" or "no". If the query is unknown to the
*     the data base, the program returns -1.
*
*   void print_flags_gpu(void)
*     Prints the current values of all flags describing the state of
*     the global field arrays to stdout on process 0.
*
*
* static void set_flgs_gpu(void)
*     Snapshots current lattice flag struct into the flat flgs[] array (canonical order).
*
* static void find_gap_gpu(int *a, int *d)
*     Finds start 'a' and width 'd' of the largest positive gap between used flag tags in flgs[].
*
* static void compress_flags_gpu(void)
*     Compacts flag tags by subtracting (d-1) above pivot 'a' to avoid INT_MAX overflow; updates lat and tag.
*
* static int next_tag(void)
*     Returns the next global tag, compressing flags if tag hits INT_MAX.
*
* static void set_arrays_gpu(void)
*     Initializes event and query dispatch tables (set_events_gpu/set_queries_gpu) and marks flags as initialized.
*
*
* The programs set_flags_gpu() performs global operations
* and must be called on all processes simultaneously. As a consequence,
* the contents of the data base is the same everywhere. All other programs
* in this module can be called locally.
*
* The possible events and queries are defined in the header file flags_gpu.h.
* The associated actions are defined in the *.h files in the include/flags
* directory (application programs do not need to include these).
*
* For further explanations, see the file README.flags in this directory.
*
*******************************************************************************/

#define FLAGS_GPU_C

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <limits.h>
#include "mpi.h"
#include "utils.h"
#include "flags_gpu.h"
#include "global.h"

#define NFLGS 12

static struct {
    int u, ud, udbuf, usap;
    int bstap, fts;
    int sw[3], swd[3], swsap[3];
    int aw, awh;
    int phase;
} lat = { 0, 0, 0, 0, 0, 0, { 0, 0, 0 }, { 0, 0, 0 }, { 0, 0, 0 }, 0, 0, 0 };

static int init = 0, tag = 0;
static int flgs[NFLGS];

static void set_flgs_gpu(void) {
    flgs[0] = lat.u;
    flgs[1] = lat.ud;
    flgs[2] = lat.udbuf;
    flgs[3] = lat.bstap;
    flgs[4] = lat.fts;
    flgs[5] = lat.sw[0];
    flgs[6] = lat.swd[0];
    flgs[7] = lat.aw;
    flgs[8] = lat.awh;
    flgs[9] = lat.phase;
    flgs[10] = lat.swsap[0];
    flgs[11] = lat.usap;
}

static void find_gap_gpu(int *a, int *d) {
    int k, l;
    int fk, h, hmax;

    (*a) = 0;
    (*d) = INT_MAX;

    for (k = 0; k < NFLGS; k++) {
        h = flgs[k];

        if ((h > 0) && (h < (*d))) { (*d) = h; }
    }

    for (k = 0; k < NFLGS; k++) {
        fk = flgs[k];
        hmax = INT_MAX - fk;

        for (l = 0; l < NFLGS; l++) {
            h = flgs[l] - fk;

            if ((h > 0) && (h < hmax)) {
                hmax = h;

                if (h <= (*d)) { break; }
            }
        }

        if (hmax > (*d)) {
            (*a) = fk;
            (*d) = hmax;
        }
    }
}

static void compress_flags_gpu(void) {
    int k, a, d;

    set_flgs_gpu();
    find_gap_gpu(&a, &d);
    d -= 1;

    for (k = 0; k < NFLGS; k++) {
        if (flgs[k] > a) { flgs[k] -= d; }
    }

    lat.u = flgs[0];
    lat.ud = flgs[1];
    lat.udbuf = flgs[2];
    lat.bstap = flgs[3];
    lat.fts = flgs[4];
    lat.sw[0] = flgs[5];
    lat.swd[0] = flgs[6];
    lat.aw = flgs[7];
    lat.awh = flgs[8];
    lat.phase = flgs[9];
    lat.usap = flgs[10];
    lat.swsap[0] = flgs[11];

    tag -= d;
}

static int next_tag(void) {
    if (tag == INT_MAX) { compress_flags_gpu(); }
    tag += 1;

    return tag;
}

#include "events_gpu.h"
#include "queries_gpu.h"

static void set_arrays_gpu(void) {
    set_events_gpu();
    set_queries_gpu();

    init = 1;
}

void _set_flags_gpu(event_gpu_t event) {
    int iprms[1], iev;

    if (init == 0) { set_arrays_gpu(); }

    iev = (int)(event);

    if (NPROC > 1) {
        iprms[0] = iev;

        MPI_Bcast(iprms, 1, MPI_INT, 0, MPI_COMM_WORLD);

        error_root(iprms[0] != iev, 1, "set_flags [flags.c]", "Parameter is not global");
    }

    if (event_fcts[iev] == NULL) {
        error_root(1, 1, "set_flags [flags_gpu.c]", "No action associated to event");
    } else {
        event_fcts[iev]();
    }
#ifdef TRACK_FLAGS
    print_flags_gpu();
#endif
}

int query_flags_gpu(query_gpu_t query) {
    int iqr;

    if (init == 0) { set_arrays_gpu(); }

    iqr = (int)(query);

    if (query_fcts[iqr] == NULL) {
        error_loc(1, 1, "query_flags [flags.c]", "No response to query");
        return -1;
    } else {
        return query_fcts[iqr]();
    }
}

void print_flags_gpu(void) {
    if (init == 0) { set_arrays_gpu(); }

    message("Full lattice flags GPU:\n");
    message("u,usap     = %d,%d\n", lat.u, lat.usap);
    message("ud,udbuf   = %d,%d\n", lat.ud, lat.udbuf);
    message("bstap,fts  = %d,%d\n", lat.bstap, lat.fts);
    message("sw         = %d,%d,%d\n", lat.sw[0], lat.sw[1], lat.sw[2]);
    message("swd        = %d,%d,%d\n", lat.swd[0], lat.swd[1], lat.swd[2]);
    message("swsap      = %d,%d,%d\n", lat.swsap[0], lat.swsap[1], lat.swsap[2]);
    message("aw,awh     = %d,%d\n", lat.aw, lat.awh);
    message("phase      = %d\n\n", lat.phase);
}
