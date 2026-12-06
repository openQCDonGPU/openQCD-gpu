/*******************************************************************************
*
* File swflds_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Allocation, ownership and point-set dependent initialization of the global
*   SW fields on the GPU in both single and double precision, in standard and
*   SAP block layouts, including local inversion of the site-diagonal SW matrices
*   on selected point sets.*
*
*   pauli *swfld_gpu(void)
*     Returns the base address of the single-precision SW field.
*     If not already allocated, the field is allocated.
*
*   pauli_dble *swdfld_gpu(void)
*     Returns the base address of the double-precision SW field. If it
*     is not already allocated, the field is allocated.
*
*   pauli *swfld_sap_gpu(void)
*     Returns the base address of the single-precision SW field in SAP layout.
*     If it is not already allocated, the field is allocated.
*
*   int assign_swd2sap_gpu(ptset_t pt)
*     Ensure that the global double-precision SW field is up to date for the
*     requested point set set, and then assign the double-precision SW Pauli
*     blocks to the single-precision SAP-layout SW field,
*     return a non-zero value if any local inversion fails
*
*   int assign_swd2sw_gpu(ptset_t pt)
*     Ensure that the global double-precision SW field is up to date for the
*     requested point set set, and then assign the double-precision SW Pauli
*     blocks to the single-precision standard-layout SW field,
*     return a non-zero value if any local inversion fails
*
*   static void alloc_pauli_device()
*     Allocate the global single-precision SW Pauli field on the GPU if it is
*     not already present, and record that the single-precision storage is
*     initialized.
*
*   static void alloc_pauli_dble_device()
*     Allocate the global double-precision SW Pauli field and the associated
*     device-side failure flag on the GPU if they are not already present, and
*     record that the double-precision storage is initialized.
*
*   static void alloc_pauli_sap_device()
*     Allocate the global single-precision SW Pauli field in SAP layout on the
*     GPU if it is not already present, and record that the SAP storage is
*     initialized.
*
*   template <int B0, int B1, int B2, int B3>
*   static __global__ void assign_pauli_sap_gpu(double mu, pauli_field *mi,
*                                               bool invert_e, bool invert_o, int *rfail)
*     For all lattice sites, read the double-precision SW Pauli blocks m in
*     global layout, optionally invert them on even and or odd sites and write the resulting
*     Pauli blocks in single precision into the SAP-layout field mi.
*     Records any inversion failures in rfail.
*
*   static __global__ void assign_pauli_gpu(double mu, pauli_field_dble *m, pauli_field *mi,
*                                           bool invert_e, bool invert_o, int *rfail)
*     For all lattice sites, read the double-precision SW Pauli blocks m in
*     global layout, optionally invert them on even and or odd sites and write the resulting
*     Pauli blocks in single precision into the standard-layout field mi.
*     Records any inversion failures in rfail.
*
*******************************************************************************/

#include "data_gpu.h"
#include "gpu.h"
#include "su3.h"
extern "C" {
#include "flags_gpu.h"
#include "utils.h"
}
#include "sw_term_gpu.h"
#include "gpu_geometry.cuh"
#include "access_gpu.cuh"
#include "sw_invert.cuh"

#include "global.h"
#include "nthread_gpu.h"
#include "cub/block/block_reduce.cuh"

static int init_dble = 0;
static int init_float = 0;
static int init_sap = 0;

static pauli_field_dble *pli_dble = nullptr;
static pauli_field *pli_float = nullptr;
static pauli_field *pli_sap = nullptr;

static int *ifail_pauli;

static void alloc_pauli_device() {
    cudaError_t err;

    if (init_float != 0) { return; }
    init_float = 1;

    err = cudaMalloc((void **)&pli_float, 2 * VOLUME * sizeof(pauli));
    error_check(err);
}

static void alloc_pauli_dble_device() {
    cudaError_t err;

    if (init_dble != 0) { return; }
    init_dble = 1;

    err = cudaMalloc((void **)&pli_dble, 2 * VOLUME * sizeof(pauli_dble));
    error_check(err);

    err = cudaMalloc((void **)&ifail_pauli, sizeof(int));
    error_check(err);
}

static void alloc_pauli_sap_device() {
    cudaError_t err;

    if (init_sap != 0) { return; }
    init_sap = 1;

    err = cudaMalloc((void **)&pli_sap, 2 * VOLUME * sizeof(pauli));
    error_check(err);
}

pauli_field_dble *swdfld_gpu(void) {
    if (init_dble == 0) { alloc_pauli_dble_device(); }
    return pli_dble;
}

pauli_field *swfld_gpu(void) {
    if (init_float == 0) { alloc_pauli_device(); }

    return pli_float;
}

pauli_field *swfld_sap_gpu(void) {
    if (init_sap == 0) { alloc_pauli_sap_device(); }

    return pli_sap;
}

template <int B0, int B1, int B2, int B3>
static __global__ void assign_pauli_sap_gpu(double mu, pauli_field_dble *m, pauli_field *mi, bool invert_e, bool invert_o,
                                            int *rfail) {
    int ig, x0, x1, x2, x3;
    pauli_dble mt[2];
    pauli minv[2];
    int ifail = 0;

    for (int ix = blockDim.x * blockIdx.x + threadIdx.x; ix < VOLUME; ix += gridDim.x * blockDim.x) {
        index_blk_lex_eo_to_4d<B0, B1, B2, B3>(ix, x0, x1, x2, x3);
        ig = index_global(x0, x1, x2, x3);

        loadPauli2_dble(ig, m, mt);
        if ((invert_o && ((x0 + x1 + x2 + x3) % 2 == 1)) || (invert_e && ((x0 + x1 + x2 + x3) % 2 == 0))) {
            ifail |= inv_pauli_dble_gpu(mu, mt);
            ifail |= inv_pauli_dble_gpu(mu, mt + 1);
            if (ifail != 0) { atomicMax(rfail, ifail); }
        }

#pragma unroll
        for (int k = 0; k < 2; k++) {
#pragma unroll
            for (int i = 0; i < 36; i++) {
                minv[k].u[i] = mt[k].u[i];
            }
        }

        setPauli2(ix, mi, minv);
    }
}

int assign_swd2sap_gpu(ptset_t set) {
    int ie, io, ifail = 0;
    cudaError_t err;
    bool invert_swe = false;
    bool invert_swo = false;

    if (init_sap == 0) { alloc_pauli_sap_device(); }

    if (!query_flags_gpu(SWD_UP2DATE_GPU)) { sw_term_gpu(NO_PTS); }

    ie = query_flags_gpu(SWD_E_INVERTED_GPU);
    io = query_flags_gpu(SWD_O_INVERTED_GPU);

    error_root(((ie) && ((set == ODD_PTS) || (set == NO_PTS))) || ((io) && ((set == EVEN_PTS) || (set == NO_PTS))), 1,
               "assign_swd2sap [swflds_gpu.cu]", "Attempt to invert the SW field a second time");

    if (((set == ALL_PTS) || (set == ODD_PTS)) && (!io)) { invert_swo = true; }
    if (((set == ALL_PTS) || (set == EVEN_PTS)) && (!ie)) { invert_swe = true; }

    assign_pauli_sap_gpu<SAPBS0, SAPBS1, SAPBS2, SAPBS3><<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(
        0.0, swdfld_gpu(), pli_sap, invert_swe, invert_swo, ifail_pauli);

    if (set != NO_PTS) {
        err = cudaMemcpy(&ifail, ifail_pauli, sizeof(int), cudaMemcpyDeviceToHost);
        error_check(err);
        if (NPROC > 1) {
            int k = ifail;
            MPI_Allreduce(&k, &ifail, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        }
    }

    set_flags_gpu(ASSIGNED_SWD2SWSAP_GPU);
    if (invert_swo) { set_flags_gpu(INVERTED_SWSAP_O_GPU); }
    if (invert_swe) { set_flags_gpu(INVERTED_SWSAP_E_GPU); }
    return ifail;
}

static __global__ void assign_pauli_gpu(double mu, pauli_field_dble *m, pauli_field *mi, bool invert_e, bool invert_o,
                                        int *rfail) {
    pauli_dble mt[2];
    pauli mt2[2];
    int ifail = 0;

    for (int ix = blockDim.x * blockIdx.x + threadIdx.x; ix < VOLUME; ix += gridDim.x * blockDim.x) {
        loadPauli2_dble(ix, m, mt);

        if ((invert_o && (ix >= VOLUME / 2)) || (invert_e && (ix < VOLUME / 2))) {
            ifail |= inv_pauli_dble_gpu(mu, mt);
            ifail |= inv_pauli_dble_gpu(mu, mt + 1);
            if (ifail != 0) { atomicMax(rfail, ifail); }
        }

#pragma unroll
        for (int k = 0; k < 2; k++) {
#pragma unroll
            for (int i = 0; i < 36; i++) {
                mt2[k].u[i] = mt[k].u[i];
            }
        }

        setPauli2(ix, mi, mt2);
    }
}

int assign_swd2sw_gpu(ptset_t set) {
    int ifail, ie, io;
    cudaError err;
    bool invert_swe = false;
    bool invert_swo = false;

    if (!init_float) { alloc_pauli_device(); }

    if (!query_flags_gpu(SWD_UP2DATE_GPU)) { sw_term_gpu(NO_PTS); }

    if (query_flags_gpu(SW_UP2DATE_GPU)) { return 0; }

    ie = query_flags_gpu(SWD_E_INVERTED_GPU);
    io = query_flags_gpu(SWD_O_INVERTED_GPU);

    error_root(((ie) && ((set == ODD_PTS) || (set == NO_PTS))) || ((io) && ((set == EVEN_PTS) || (set == NO_PTS))), 1,
               "assign_swd2sw [swflds_gpu.cu]", "Attempt to invert the SW field a second time");

    if (((set == ALL_PTS) || (set == ODD_PTS)) && (!io)) { invert_swo = true; }
    if (((set == ALL_PTS) || (set == EVEN_PTS)) && (!ie)) { invert_swe = true; }

    err = cudaMemset(ifail_pauli, 0, sizeof(int));
    error_check(err);
    assign_pauli_gpu<<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(0.0, swdfld_gpu(), pli_float, invert_swe,
                                                                                invert_swo, ifail_pauli);
    if (set != NO_PTS) {
        err = cudaMemcpy(&ifail, ifail_pauli, sizeof(int), cudaMemcpyDeviceToHost);
        error_check(err);
        if (NPROC > 1) {
            int k = ifail;
            MPI_Allreduce(&k, &ifail, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        }
    }

    set_flags_gpu(ASSIGNED_SWD2SW_GPU);
    if (invert_swo) { set_flags_gpu(INVERTED_SW_O_GPU); }
    if (invert_swe) { set_flags_gpu(INVERTED_SW_E_GPU); }
    return ifail;
}
