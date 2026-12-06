/*******************************************************************************
*
* File ucom_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Communication of the boundary gauge field.
*
* In the positive directions the gauge links on the exterior boundary,
* perpendicular to the surface are fetched and stored in buffers.
* These link variables will be stored in the fourth component of the
* links_dble_t structure provided by get_links_dble_device().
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
* After completion of the
* communication, the boundary links are available in the fourth component of
* links_dble_t and can be accessed by other GPU kernels.
*
* All operations in this file act on the local sublattice of the current
* MPI rank;
*
* void ucom_gpu(void)
*  Build and communicate the boundary gauge field on the GPU in all positive
*  directions for the double precision gauge field.
*  Uses EXCH_SU3_FIELD_HALF_DBLE exchange type, and the send buffers returned by
*   mpi_HaloExc_sndbuffer_dir
*
* template <int face, int iface>
* static __global__ void fill_bndry(su3_field_dble *buf, su3_field_dble *u1,
*                                   su3_field_dble *u2, su3_field_dble *u3)
*   Device kernel that gathers boundary gauge links for a given outer surface and
*   packs them into a contiguous send buffer on the GPU.
*   Buffer provided by mpi_HaloExc_sndbuffer_dir for EXCH_SU3_FIELD_HALF_DBLE.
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
#include "su3.h"
#include "global.h"
#include "data_gpu.h"
#include "gpu_geometry.cuh"
#include "access_gpu.cuh"
#include "gpu.h"
#include "nthread_gpu.h"

#if NPROC > 1

template <int face, int iface>
static __global__ void fill_bndry(su3_field_dble *buf, su3_field_dble *u1, su3_field_dble *u2, su3_field_dble *u3) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int ix0 = ix, x0, x1, x2, x3;
    surface_point<iface, 0>(ix, x0, x1, x2, x3);

    if (ix > face) { return; }

    ix = index_global(x0, x1, x2, x3);

    copySU3T<su3_field_dble, su3_field_dble, VOLUME, face>(ix, u1, ix0, buf);

    copySU3T<su3_field_dble, su3_field_dble, VOLUME, face>(ix, u2, ix0, buf + SU3_FIELD_SIZE * face);

    copySU3T<su3_field_dble, su3_field_dble, VOLUME, face>(ix, u3, ix0, buf + 2 * SU3_FIELD_SIZE * face);
}
#endif

void ucom_gpu(void) {
    links_dble_t lks = get_links_dble_device();

#if NPROC > 1
    su3_field_dble *snd_buf;
#endif
#if NPROC0 > 1
    snd_buf = (su3_field_dble *)(mpi_HaloExc_sndbuffer_dir(EXCH_SU3_FIELD_HALF_DBLE, 1));
    fill_bndry<FACE0, 0><<<(FACE0 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(snd_buf, lks.u[1], lks.u[2], lks.u[3]);
    cudaDeviceSynchronize();
    mpi_HaloExc_start_dir(EXCH_SU3_FIELD_HALF_DBLE, 1);

#endif

#if NPROC1 > 1
    snd_buf = (su3_field_dble *)(mpi_HaloExc_sndbuffer_dir(EXCH_SU3_FIELD_HALF_DBLE, 3));
    fill_bndry<FACE1, 1><<<(FACE1 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(snd_buf, lks.u[0], lks.u[2], lks.u[3]);
    cudaDeviceSynchronize();
    mpi_HaloExc_start_dir(EXCH_SU3_FIELD_HALF_DBLE, 3);
#endif

#if NPROC2 > 1
    snd_buf = (su3_field_dble *)(mpi_HaloExc_sndbuffer_dir(EXCH_SU3_FIELD_HALF_DBLE, 5));
    fill_bndry<FACE2, 2><<<(FACE2 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(snd_buf, lks.u[0], lks.u[1], lks.u[3]);
    cudaDeviceSynchronize();
    mpi_HaloExc_start_dir(EXCH_SU3_FIELD_HALF_DBLE, 5);

#endif

#if NPROC3 > 1
    snd_buf = (su3_field_dble *)(mpi_HaloExc_sndbuffer_dir(EXCH_SU3_FIELD_HALF_DBLE, 7));
    fill_bndry<FACE3, 3><<<(FACE3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(snd_buf, lks.u[0], lks.u[1], lks.u[2]);
    cudaDeviceSynchronize();
    mpi_HaloExc_start_dir(EXCH_SU3_FIELD_HALF_DBLE, 7);

#endif

#if NPROC > 1
    mpi_HaloExc_wait(EXCH_SU3_FIELD_HALF_DBLE);
    cudaDeviceSynchronize();
#endif
    set_flags_gpu(COPIED_BND_UD_GPU);
}
