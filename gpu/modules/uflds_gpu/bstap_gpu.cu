/*******************************************************************************
*
* File bstap_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* This module performs the communication of the boundary gauge field on the GPU.
* It extracts the gauge links located on the exterior faces of the local lattice
* and prepares the data needed for the boundary staples.
*
* The communication pattern follows the openQCD halo-exchange mechanism. For each
* lattice direction, the outgoing data are packed and
* sent to the neighbor in the positive and negative directions. The buffers
* correspond to the three  perpendicular directions relative to the exported face.
*
* All routines in this module must be called simultaneously by all MPI processes.
* The GPU kernels operate on the local sublattice and directly write into the
* GPU memory regions that back the halo-exchange send buffers.
*
* The offsets for the surfaces are
* 0 -> 0
* 1 -> 3*FACE0
* 2 -> 3*(FACE0+FACE1)
* 3 -> 3*(FACE0+FACE1+FACE2)
* where we first have all FACEX links in the first perpendicular direction,
* followed by the second and thrid direction
* They can be loaded with loadSU3_dble<FACEX>.
*
* void alloc_bstap(void)
*   Allocates the device array used to hold the boundary staples. This is a
*   persistent buffer of size three times BNDRY SU3 matrices. This routine must
*   be called before boundary-staple communication occurs.
*
* su3_field_dble *get_bstap_device(void)
*   Returns the pointer to the device-side boundary-staple buffer.
*
* void bstap_com_gpu(void)
*   Performs the complete communication of the boundary-staple field. For every
*   direction where NPROCdir > 1, the routine launches fill_bndry_plus() and
*   fill_bndry_minus(). This routine must be called collectively across
*   all MPI processes.
*
* template <int face, int nu>
* __global__ void fill_bndry_plus(su3_field_dble *buf0, links_dble_t lks)
*   Computes the outgoing gauge links on the positive side of direction "nu".
*   The layout matches the halo-exchange buffer layout for EXCH_STAP_FIELD_DBLE.
*
* template <int face, int nu>
* __global__ void fill_bndry_minus(su3_field_dble *buf0, links_dble_t lks)
*   Computes the outgoing gauge links on the negative side of direction "nu".
*   The layout matches the halo-exchange buffer layout for EXCH_STAP_FIELD_DBLE.
*
*
*******************************************************************************/

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
extern "C" {
#include "utils.h"
#include "flags_gpu.h"
}
#include "forces_gpu.h"
#include "su3.h"
#include "global.h"
#include "data_gpu.h"
#include "gpu_geometry.cuh"
#include "access_gpu.cuh"
#include "gpu.h"
#include "nthread_gpu.h"
#include "su3_func_gpu.cuh"

static int init = 0;
static su3_field_dble *bstap_field = nullptr;

void alloc_bstap(void) {
    cudaError_t err;
    init = 1;
    err = cudaMalloc((void **)&bstap_field, 3 * BNDRY * SU3_FIELD_SIZE * sizeof(su3_field_dble));
    error_check(err);
}

su3_field_dble *get_bstap_device(void) {
    if (init == 0) { alloc_bstap(); }
    return bstap_field;
}

#if NPROC > 1

template <int face, int nu> static __global__ void fill_bndry_plus(su3_field_dble *buf0, links_dble_t lks) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int ix0 = ix, x[4], mu;
    su3_dble wd[4];

    if (ix >= face) { return; }

    surface_point<nu, 1>(ix, x[0], x[1], x[2], x[3]);
    int s = index_global(x[0], x[1], x[2], x[3]);
    loadSU3_dble<VOLUME>(s, lks.u[nu], wd);

    mu = 0;
    for (int i = 0; i < 3; i++) {
        if (mu == nu) { mu++; }

        loadSU3_dble<VOLUME>(s, lks.u[mu], wd + 1);
        switch (mu) {
        case 0:
            get_link_mu<0>(lks, x, nu, wd + 2);
            break;
        case 1:
            get_link_mu<1>(lks, x, nu, wd + 2);
            break;
        case 2:
            get_link_mu<2>(lks, x, nu, wd + 2);
            break;
        case 3:
            get_link_mu<3>(lks, x, nu, wd + 2);
        }

        su3dagxsu3(wd, wd + 1, wd + 3);
        su3xsu3(wd + 3, wd + 2, wd + 1);

        setSU3_dble<face>(ix0, buf0, wd + 1);

        mu++;
        buf0 += face * SU3_FIELD_SIZE;
    }
}

template <int face, int nu> static __global__ void fill_bndry_minus(su3_field_dble *buf0, links_dble_t lks) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int ix0 = ix, x[4];
    su3_dble wd[4];
    int mu;

    if (ix >= face) { return; }
    surface_point<nu, 0>(ix, x[0], x[1], x[2], x[3]);

    mu = 0;
    if (mu == nu) { mu++; }

    load_staple(x, mu, nu, lks, wd);

    su3xsu3(wd, wd + 1, wd + 3);
    su3xsu3dag(wd + 3, wd + 2, wd + 1);

    setSU3_dble<face>(ix0, buf0, wd + 1);

    mu++;
    if (mu == nu) { mu++; }

    load_staple(x, mu, nu, lks, wd);

    su3xsu3(wd, wd + 1, wd + 3);
    su3xsu3dag(wd + 3, wd + 2, wd + 1);

    setSU3_dble<face>(ix0, buf0 + face * SU3_FIELD_SIZE, wd + 1);

    mu++;
    if (mu == nu) { mu++; }

    load_staple(x, mu, nu, lks, wd);

    su3xsu3(wd, wd + 1, wd + 3);
    su3xsu3dag(wd + 3, wd + 2, wd + 1);

    setSU3_dble<face>(ix0, buf0 + 2 * face * SU3_FIELD_SIZE, wd + 1);
}

#endif

void bstap_com_gpu(void) {
    links_dble_t lks = get_links_dble_device();
    su3_field_dble *snd_buf;

#if NPROC0 > 1
    snd_buf = (su3_field_dble *)(mpi_HaloExc_sndbuffer_dir(EXCH_STAP_FIELD_DBLE, 0));
    fill_bndry_plus<FACE0, 0><<<(FACE0 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(snd_buf, lks);

    snd_buf = (su3_field_dble *)(mpi_HaloExc_sndbuffer_dir(EXCH_STAP_FIELD_DBLE, 1));
    fill_bndry_minus<FACE0, 0><<<(FACE0 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(snd_buf, lks);

    cudaDeviceSynchronize();
    mpi_HaloExc_start_dir(EXCH_STAP_FIELD_DBLE, 0);
    mpi_HaloExc_start_dir(EXCH_STAP_FIELD_DBLE, 1);

#endif

#if NPROC1 > 1
    snd_buf = (su3_field_dble *)(mpi_HaloExc_sndbuffer_dir(EXCH_STAP_FIELD_DBLE, 2));
    fill_bndry_plus<FACE1, 1><<<(FACE1 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(snd_buf, lks);

    snd_buf = (su3_field_dble *)(mpi_HaloExc_sndbuffer_dir(EXCH_STAP_FIELD_DBLE, 3));
    fill_bndry_minus<FACE1, 1><<<(FACE1 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(snd_buf, lks);

    cudaDeviceSynchronize();
    mpi_HaloExc_start_dir(EXCH_STAP_FIELD_DBLE, 2);
    mpi_HaloExc_start_dir(EXCH_STAP_FIELD_DBLE, 3);
#endif

#if NPROC2 > 1
    snd_buf = (su3_field_dble *)(mpi_HaloExc_sndbuffer_dir(EXCH_STAP_FIELD_DBLE, 4));
    fill_bndry_plus<FACE2, 2><<<(FACE2 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(snd_buf, lks);

    snd_buf = (su3_field_dble *)(mpi_HaloExc_sndbuffer_dir(EXCH_STAP_FIELD_DBLE, 5));
    fill_bndry_minus<FACE2, 2><<<(FACE2 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(snd_buf, lks);

    cudaDeviceSynchronize();
    mpi_HaloExc_start_dir(EXCH_STAP_FIELD_DBLE, 4);
    mpi_HaloExc_start_dir(EXCH_STAP_FIELD_DBLE, 5);
#endif

#if NPROC3 > 1
    snd_buf = (su3_field_dble *)(mpi_HaloExc_sndbuffer_dir(EXCH_STAP_FIELD_DBLE, 6));
    fill_bndry_plus<FACE3, 3><<<(FACE3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(snd_buf, lks);

    snd_buf = (su3_field_dble *)(mpi_HaloExc_sndbuffer_dir(EXCH_STAP_FIELD_DBLE, 7));
    fill_bndry_minus<FACE3, 3><<<(FACE3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(snd_buf, lks);

    cudaDeviceSynchronize();
    mpi_HaloExc_start_dir(EXCH_STAP_FIELD_DBLE, 6);
    mpi_HaloExc_start_dir(EXCH_STAP_FIELD_DBLE, 7);
#endif

#if NPROC > 1
    mpi_HaloExc_wait(EXCH_STAP_FIELD_DBLE);
#endif

    cudaDeviceSynchronize();
}
