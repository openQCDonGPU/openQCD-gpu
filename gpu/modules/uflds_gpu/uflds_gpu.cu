/*******************************************************************************
*
* File uflds_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* This module manages the allocation and layout of gauge link fields on the GPU
* and on pinned host memory. It provides device and host views of the gauge
* links in single precision and supports an additional
* SAP block representation where forward and backward links in all four
* directions are stored in a compressed block layout.
*
* The module maintains two main device link containers:
*
*   links      : standard device gauge links, four directions, full volume
*   links2     : SAP representation, eight link arrays (forward and backward
*                for each direction) stored on a reduced volume per SAP block
*
* and corresponding pinned host buffers:
*
*   links_host  : host buffer for standard links
*   links_host2 : host buffer for SAP links
*
* The standard layout stores four su3_field arrays of length VOLUME, one for
* each direction, in a single contiguous buffer that is split by pointer
* arithmetic. The SAP layout stores eight su3_field arrays of length VOLUME/2,
* corresponding to forward and backward links in each of the four directions on
* the even or odd sublattice inside SAP blocks.
*
* All operations in this file act only on the local sublattice of the current
* MPI rank. MPI communication, halo exchange, and gauge field synchronization
* are handled elsewhere before these routines are called. The double precision
* gauge field on the device is considered the reference configuration; single
* precision standard and SAP representations are derived from it.
*
* void alloc_links_device()
*  Allocate and initialize the device side storage for the single precision
*  gauge link fields in both the standard and SAP representations.
*
* void alloc_links_host(void)
*  Allocate pinned host memory for the single precision gauge link fields in
*  both the standard and SAP representations.
*
* links_t get_links_device(void)
*  Return the device container for the standard single precision gauge link
*  fields.
*  The content of the returned arrays is not guaranteed to be up to date
*    with respect to the double precision reference field unless
*    assign_ud2u_gpu has been called after the last update of the gauge
*    configuration.
*  Only the local sublattice of the current MPI rank is covered; halo data
*    are handled by other modules.
*
*links_t get_links_device2(void)
*  Return the device container for the SAP single precision gauge link fields.
*
*__global__ void assign_uflds2uflds2(links_dble_t ud, links_t u2, int offset, int bc) {
*  Device kernel that builds the SAP block representation of the single
*  precision gauge links from the double precision standard gauge field on
*  the device.
*
* void copy_uflds2sap(void)
*  Construct or update the single precision SAP representation of the gauge
*  field on the GPU from the double precision device field.
*
* void assign_ud2u_gpu(void)
*  Copy the double precision device gauge field from the reference layout into
*  the standard single precision device gauge field.
*

* template <typename TF, typename TR, int vol> static __global__ void assign_u(TF *lksin, TR *lksout)
*  Device kernel that copies a gauge field from an TF input to a TR output
*  with the same component and site indexing.
*******************************************************************************/

#include "data_gpu.h"
#include "gpu.h"
#include "su3.h"
extern "C" {
#include "uflds.h"
#include "lattice.h"
#include "flags_gpu.h"
#include "flags.h"
}
#include "cuda_runtime.h"
#include "gpu_geometry.cuh"
#include "access_gpu.cuh"
#include "global.h"
#include "nthread_gpu.h"
#include "utils_gpu.h"

static links_t links = { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
static links_t links2 = { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
static links_t links_host = { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
static links_t links_host2 = { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
static int init = 0;

void alloc_links_device() {
    int i;
    cudaError_t err;

    error_gpu(init, 1, "alloc_links_device() [uflds_gpu.cu]", "Gauge fields already initialized.");

    if (links.u[0] != nullptr) { return; }

    err = cudaMalloc((void **)&(links2.u[0]), 4 * VOLUME * sizeof(su3_field) * SU3_FIELD_SIZE);
    error_check(err);
    for (i = 1; i < 8; i++) {
        links2.u[i] = (su3_field *)(((char *)links2.u[0]) + VOLUME / 2 * i * sizeof(su3_field) * SU3_FIELD_SIZE);
    }

    err = cudaMalloc((void **)&(links.u[0]), 4 * VOLUME * sizeof(su3_field) * SU3_FIELD_SIZE);
    error_check(err);
    for (i = 1; i < 4; i++) {
        links.u[i] = (su3_field *)(((char *)links.u[0]) + VOLUME * i * sizeof(su3_field) * SU3_FIELD_SIZE);
    }

    set_flags_gpu(UPDATED_U_GPU);
}
void alloc_links_host(void) {
    int i;
    cudaError_t err;

    if (links_host.u[0] != nullptr) { return; }

    err = cudaMallocHost((void **)&(links_host.u[0]), 4 * VOLUME * sizeof(su3_field) * SU3_FIELD_SIZE);
    error_check(err);
    for (i = 1; i < 4; i++) {
        links_host.u[i] = (su3_field *)(((char *)(links_host.u[0])) + i * VOLUME * sizeof(su3_field) * SU3_FIELD_SIZE);
    }

    err = cudaMallocHost((void **)&(links_host2.u[0]), 4 * VOLUME * sizeof(su3_field) * SU3_FIELD_SIZE);
    error_check(err);
    for (i = 1; i < 8; i++) {
        links_host2.u[i] = (su3_field *)(((char *)(links_host2.u[0])) + i * VOLUME / 2 * sizeof(su3_field) * SU3_FIELD_SIZE);
    }
}

links_t get_links_device(void) {
    if (!init) { alloc_links_device(); }
    return links;
}

links_t get_links_device2(void) {
    return links2;
}

template <typename TF, typename TR, int vol> static __global__ void assign_u(TF *lksin, TR *lksout) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    if (ix >= vol) { return; }
#ifdef SU3_EULER_COMPRESSION
    for (int i = 0; i < SU3_FIELD_SIZE; i++) {
        lksout[ix + i * vol] = lksin[ix + i * vol];
    }
#else
    for (int i = 0; i < SU3_FIELD_SIZE; i++) {
        lksout[ix + i * vol].re = lksin[ix + i * vol].re;
        lksout[ix + i * vol].im = lksin[ix + i * vol].im;
    }
#endif
}

__global__ void assign_uflds2uflds2(links_dble_t ud, links_t u2, int offset, int bc) {
    int ix1, iz;
    int x0, x1, x2, x3, y0, y1, y2, y3, z[4];
    su3_field *lksout;
    su3_field_dble *lksin;

    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int iy = blockIdx.y;
    int LL[] = { L0, L1, L2, L3 };

    if (ix >= SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3 / 2) { return; }
    if (iy >= VOLUME / (SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3)) { return; }

    index_4d_to_lex_eo_to_4d<L0 / SAPBS0, L1 / SAPBS1, L2 / SAPBS2, L3 / SAPBS3>(iy, y0, y1, y2, y3);
    index_4d_to_lex_eo_to_4d<SAPBS0, SAPBS1, SAPBS2, SAPBS3>(ix + SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3 / 2, x0, x1, x2, x3);

    z[0] = x0 + y0 * SAPBS0;
    z[1] = x1 + y1 * SAPBS1;
    z[2] = x2 + y2 * SAPBS2;
    z[3] = x3 + y3 * SAPBS3;

    iz = index_global(z[0], z[1], z[2], z[3]);

    ix1 = ix + SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3 / 2 * iy;
    if (bc == 3) {
        for (int k = 0; k < 4; k++) {
            lksin = ud.u[k];
            lksout = u2.u[2 * k];
#ifdef SU3_EULER_COMPRESSION
            for (int i = 0; i < SU3_FIELD_SIZE; i++) {
                lksout[ix1 + i * VOLUME / 2] = lksin[iz + i * VOLUME];
            }
#else
            for (int i = 0; i < SU3_FIELD_SIZE; i++) {
                lksout[ix1 + i * VOLUME / 2].re = lksin[iz + i * VOLUME].re;
                lksout[ix1 + i * VOLUME / 2].im = lksin[iz + i * VOLUME].im;
            }
#endif
        }

        for (int k = 0; k < 4; k++) {
            z[k] = (z[k] - 1 + LL[k]) % LL[k];
            iz = index_global(z[0], z[1], z[2], z[3]);

            lksin = ud.u[k];
            lksout = u2.u[2 * k + 1];
#ifdef SU3_EULER_COMPRESSION
            for (int i = 0; i < SU3_FIELD_SIZE; i++) {
                lksout[ix1 + i * VOLUME / 2] = lksin[iz + i * VOLUME];
            }
#else
            for (int i = 0; i < SU3_FIELD_SIZE; i++) {
                lksout[ix1 + i * VOLUME / 2].re = lksin[iz + i * VOLUME].re;
                lksout[ix1 + i * VOLUME / 2].im = lksin[iz + i * VOLUME].im;
            }
#endif

            z[k] = (z[k] + 1) % LL[k];
        }
    } else if (bc == 0) {
        int x0 = z[0] + offset;

        for (int k = 0; k < 4; k++) {
            if ((x0 == 0) || (x0 == L0 * NPROC0 - 1) || ((k == 0) && (x0 == L0 * NPROC0 - 2))) {
                lksout = u2.u[2 * k];
#ifdef SU3_EULER_COMPRESSION
                lksout[ix1] = -3.0 * M_PI;
                for (int i = 1; i < SU3_FIELD_SIZE; i++) {
                    lksout[ix1 + i * VOLUME / 2] = 0.;
                }
#else
                for (int i = 0; i < SU3_FIELD_SIZE; i++) {
                    lksout[ix1 + i * VOLUME / 2].re = 0.;
                    lksout[ix1 + i * VOLUME / 2].im = 0.;
                }
#endif
            } else {
                lksin = ud.u[k];
                lksout = u2.u[2 * k];
#ifdef SU3_EULER_COMPRESSION
                for (int i = 0; i < SU3_FIELD_SIZE; i++) {
                    lksout[ix1 + i * VOLUME / 2] = lksin[iz + i * VOLUME];
                }
#else
                for (int i = 0; i < SU3_FIELD_SIZE; i++) {
                    lksout[ix1 + i * VOLUME / 2].re = lksin[iz + i * VOLUME].re;
                    lksout[ix1 + i * VOLUME / 2].im = lksin[iz + i * VOLUME].im;
                }
#endif
            }
        }

        for (int k = 0; k < 4; k++) {
            z[k] = (z[k] - 1 + LL[k]) % LL[k];
            int x0 = z[0] + offset;
            if (((x0 == L0 * NPROC0 - 2) && (k == 0)) || (x0 == L0 * NPROC0 - 1) || (x0 == 0)) {
                lksout = u2.u[2 * k + 1];
#ifdef SU3_EULER_COMPRESSION
                lksout[ix1] = -3.0 * M_PI;
                for (int i = 1; i < SU3_FIELD_SIZE; i++) {
                    lksout[ix1 + i * VOLUME / 2] = 0.;
                }
#else
                for (int i = 0; i < SU3_FIELD_SIZE; i++) {
                    lksout[ix1 + i * VOLUME / 2].re = 0.;
                    lksout[ix1 + i * VOLUME / 2].im = 0.;
                }
#endif
            } else {
                iz = index_global(z[0], z[1], z[2], z[3]);

                lksin = ud.u[k];
                lksout = u2.u[2 * k + 1];
#ifdef SU3_EULER_COMPRESSION
                for (int i = 0; i < SU3_FIELD_SIZE; i++) {
                    lksout[ix1 + i * VOLUME / 2] = lksin[iz + i * VOLUME];
                }
#else
                for (int i = 0; i < SU3_FIELD_SIZE; i++) {
                    lksout[ix1 + i * VOLUME / 2].re = lksin[iz + i * VOLUME].re;
                    lksout[ix1 + i * VOLUME / 2].im = lksin[iz + i * VOLUME].im;
                }
#endif
            }

            z[k] = (z[k] + 1) % LL[k];
        }
    }
}

void copy_uflds2sap(void) {
    if (!init) { alloc_links_device(); }
    int bc = bc_type();
    assign_uflds2uflds2<<<dim3(((SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3) / 2 + NTHREAD_SAP - 1) / NTHREAD_SAP,
                               VOLUME / (SAPBS0 * SAPBS1 * SAPBS2 * SAPBS3)),
                          NTHREAD_SAP>>>(get_links_dble_device(), links2, cpr[0] * L0, bc);
    set_flags_gpu(ASSIGNED_UD2USAP_GPU);
}

void assign_ud2u_gpu(void) {
    links_dble_t lksd = get_links_dble_device();
    links_t lks = get_links_device();
    for (int mu = 0; mu < 4; mu++) {
        assign_u<su3_field_dble, su3_field, VOLUME>
            <<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(lksd.u[mu], lks.u[mu]);
    }

    set_flags_gpu(ASSIGNED_UD2U_GPU);
}
