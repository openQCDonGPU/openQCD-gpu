/*******************************************************************************
*
* File utils_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Error handling and CPU/GPU parameter checks.
*
* void error_gpu(int test, int no, const char *name, const char *format, ...)
*   Reports the printf-style message if test is nonzero. Uses a local MPI
*   abort with threaded communication, or error() otherwise. Non-threaded
*   calls must satisfy the collective-call requirements of error().
*
* void check_sap_dfl_parms_cpu_gpu(void)
*   Checks the active SAP block sizes and deflation dimension/block sizes
*   against the GPU build settings. Reports mismatches on process 0.
*
*******************************************************************************/

#include "data_gpu.h"
#include "gpu.h"
extern "C" {
#include "global.h"
#include "flags.h"
#include <stdio.h>
#include <stdarg.h>
}

#ifdef THREAD_NONBLOCKINGCOMMS
void error_gpu(int test, int no, const char *name, const char *format, ...) {
    va_list args;

    if (test != 0) {
        printf("\nError in %s (mpiid=%d):\n", name, my_rank_gpu);
        va_start(args, format);
        vprintf(format, args);
        va_end(args);
        printf("\nProgram aborted\n\n");
        fflush(stdout);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#else
void error_gpu(int test, int no, const char *name, const char *format, ...) {
    if (test != 0) {
        char buf[512];
        va_list args;
        va_start(args, format);
        vsnprintf(buf, sizeof(buf), format, args);
        va_end(args);
        error(test, no, name, buf);
    }
}
#endif

void check_sap_dfl_parms_cpu_gpu(void) {
    static int report_sap = 0, report_dfl = 0;
    if (dfl_parms().Ns != 0) {
        error_root(dfl_parms().Ns != Ns_GPU, 1, __FILE__, "Deflation parameters (dfl.Ns) are not identical between GPU to CPU");
        error_root(dfl_parms().bs[0] != DFLBS0, 1, __FILE__,
                   "Deflation parameters (dfl.bs[0]) are not identical between GPU to CPU");
        error_root(dfl_parms().bs[1] != DFLBS1, 1, __FILE__,
                   "Deflation parameters (dfl.bs[1]) are not identical between GPU to CPU");
        error_root(dfl_parms().bs[2] != DFLBS2, 1, __FILE__,
                   "Deflation parameters (dfl.bs[2]) are not identical between GPU to CPU");
        error_root(dfl_parms().bs[3] != DFLBS3, 1, __FILE__,
                   "Deflation parameters (dfl.bs[3]) are not identical between GPU to CPU");
        if (report_dfl == 0) {
            report_dfl = 1;
            message("Dfl parameters coincide GPU to CPU\n");
        }
    }
    if (sap_parms().ncy != 0) {
        error_root(sap_parms().bs[0] != SAPBS0, 1, __FILE__,
                   "Deflation parameters (sap.bs[0]) are not identical between GPU to CPU");
        error_root(sap_parms().bs[1] != SAPBS1, 1, __FILE__,
                   "Deflation parameters (sap.bs[1]) are not identical between GPU to CPU");
        error_root(sap_parms().bs[2] != SAPBS2, 1, __FILE__,
                   "Deflation parameters (sap.bs[2]) are not identical between GPU to CPU");
        error_root(sap_parms().bs[3] != SAPBS3, 1, __FILE__,
                   "Deflation parameters (sap.bs[3]) are not identical between GPU to CPU");
        if (report_sap == 0) {
            report_sap = 1;
            message("Sap parameters coincide GPU to CPU\n");
        }
    }
};
