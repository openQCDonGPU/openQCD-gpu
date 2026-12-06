/*******************************************************************************
*
* File uflds_dble_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Double precision gauge-field storage on GPU and host memory.
*
* The device layout (links) is:
*
*   links.u[0] to links.u[3]:
*              pointers to the four directional fields obtained
*              by shifting the base by one VOLUME * su3_field_dble at time.
*   links.u[4] : pointer into the buffer region, contigous to the bulk, which
*                is reserved for boundary and communication storage.
*
* The host layout (links_host) mirrors only the bulk part:.
*
*
* static void alloc_links_dble_device()
*   Allocate the contiguous double precision gauge-field buffer on the GPU and
*   initialize the device-side links_dble_t container.
*   This routine does not perform any MPI communication; it only manages
*   device memory layout for the local sublattice and its associated
*   boundary storage.
*
* void alloc_links_dble_host()
*   Allocate the host buffer for the double precision gauge links and
*   initialize the host-side links_dble_t container.
*
* links_dble_t get_links_dble_device()
*   Return the device double precision gauge-field container, allocating
*   it if necessary.
*
* links_dble_t get_links_dble_host()
*   Return the host-side double precision gauge-field container, allocating
*   the  host buffer if necessary.
*
* void copy_udflds2device(void)
*   Build the double precision  gauge links from the plaquette-based
*   CPU representation and copy them to the GPU device buffer.
*
*
*********************************************************************************/

#include "data_gpu.h"
#include "gpu.h"
#include "su3.h"
extern "C" {
#include "uflds.h"
#include "lattice.h"
#include "flags_gpu.h"
#include "flags.h"
#include "su3fcts.h"
}
#include "gpu_geometry.cuh"
#include "uflds_gpu.h"
#include "cuda_runtime.h"
#include "global.h"
#include "access_gpu.cuh"

static int init = 0;
static links_dble_t links = { nullptr, nullptr, nullptr, nullptr };
static links_dble_t links_host = { nullptr, nullptr, nullptr, nullptr };

static void alloc_links_dble_device() {
    int i;
    cudaError_t err;

    if (init != 0) { return; }
    init = 1;

    err = cudaMalloc((void **)&(links.u[0]), (4 * VOLUME + 3 * BNDRY / 2) * sizeof(su3_field_dble) * SU3_FIELD_SIZE);
    error_check(err);
    for (i = 1; i <= 4; i++) {
        links.u[i] = (su3_field_dble *)(((char *)links.u[0]) + i * VOLUME * sizeof(su3_field_dble) * SU3_FIELD_SIZE);
    }
}

void alloc_links_dble_host() {
    int i;
    cudaError_t err;

    if (links_host.u[0] != nullptr) { return; }

    err = cudaMallocHost((void **)&(links_host.u[0]), 4 * VOLUME * sizeof(su3_field_dble) * SU3_FIELD_SIZE);
    error_check(err);
    for (i = 1; i < 4; i++) {
        links_host.u[i] = (su3_field_dble *)(((char *)links_host.u[0]) + i * VOLUME * sizeof(su3_field_dble) * SU3_FIELD_SIZE);
    }
}

links_dble_t get_links_dble_device() {
    alloc_links_dble_device();
    return links;
}

links_dble_t get_links_dble_host() {
    alloc_links_dble_host();
    return links_host;
}

void copy_udflds2device(void) {
    int ix0, ix1, x[4], ip[4];
    su3_dble *ud = udfld(), uu;
    cudaError_t err;
    int reset = 0, boundary;
    int bc;
    double r = -1.0;

    copy_bnd_ud();
    bc = bc_type();

    alloc_links_dble_device();
    alloc_links_dble_host();
    if (query_flags(UD_PHASE_SET) == 1) { reset = 1; }

    for (x[0] = 0; x[0] < L0; x[0]++) {
        if ((x[0] + cpr[0] * L0 == NPROC0 * L0 - 1) && (bc == 3) && (reset == 1)) {
            boundary = 1;
        } else {
            boundary = 0;
        }
        for (x[1] = 0; x[1] < L1; x[1]++) {
            for (x[2] = 0; x[2] < L2; x[2]++) {
                for (x[3] = 0; x[3] < L3; x[3]++) {
                    ix0 = ipt[x[3] + L3 * x[2] + L2 * L3 * x[1] + L1 * L2 * L3 * x[0]];
                    ix1 = index_global(x[0], x[1], x[2], x[3]);
                    plaq_uidx(0, ix0, ip);

                    uu = ud[ip[0]];

                    if (boundary == 1) { cm3x3_mulr(&r, &uu, &uu); }

                    setSU3T<su3_field_dble, su3_dble, VOLUME>(ix1, links_host.u[0], &uu);

                    if (boundary == 1) { negativeSU3<su3_field_dble, double, VOLUME>(ix1, links_host.u[0]); }

                    uu = ud[ip[2]];
                    setSU3T<su3_field_dble, su3_dble, VOLUME>(ix1, links_host.u[1], &uu);

                    plaq_uidx(1, ix0, ip);
                    uu = ud[ip[2]];
                    setSU3T<su3_field_dble, su3_dble, VOLUME>(ix1, links_host.u[2], &uu);

                    plaq_uidx(2, ix0, ip);
                    uu = ud[ip[2]];
                    setSU3T<su3_field_dble, su3_dble, VOLUME>(ix1, links_host.u[3], &uu);
                }
            }
        }
    }

    err = cudaMemcpy(links.u[0], links_host.u[0], 4 * VOLUME * sizeof(su3_field_dble) * SU3_FIELD_SIZE, cudaMemcpyHostToDevice);
    error_check(err);

    set_flags_gpu(UPDATED_UD_GPU);
    if (query_flags(UD_PHASE_SET) == 1) {
        set_flags_gpu(SET_UD_PHASE_GPU);
    } else {
        set_flags_gpu(UNSET_UD_PHASE_GPU);
    }
}
