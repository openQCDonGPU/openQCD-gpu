
/*******************************************************************************
*
* File vcom_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2021-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Communication functions for the global single-precision vector fields.
*
*
* template <typename cmplx> static __global__ void fill_vbndry_dfl(int eo, cmplx *vgpu, cmplx *buf)
*  Kernel: packs Ns_GPU components of the even/odd (eo) half-volume boundary from vgpu into the GPU halo send buffer buf over all 8 deflation faces.
*
* __host__ void dfl_start_vcom_dble_gpu(int eo, complex_dble *vgpu)
*  Packs double-precision boundary data for parity eo into the GPU halo send buffer and starts the MPI halo exchange (EXCH_DFL_VEC_HALF_DBLE).
*
* __host__ void dfl_start_vcom_gpu(int eo, complex *vgpu)
*  Packs single-precision boundary data for parity eo into the GPU halo send buffer and starts the MPI halo exchange (EXCH_DFL_VEC_HALF_FLT).
*
* __host__ complex_dble *dfl_wait_vcom_dble_gpu()
*  Waits for completion of the double-precision halo exchange and returns the GPU receive buffer pointer (EXCH_DFL_VEC_HALF_DBLE).
*
* __host__ complex *dfl_wait_vcom_gpu()
*  Waits for completion of the single-precision halo exchange and returns the GPU receive buffer pointer (EXCH_DFL_VEC_HALF_FLT).
*
* All these programs involve global communications and must be called on all
* MPI processes simultaneously.
*
*******************************************************************************/

#define VCOM_GPU

#include <cuda_runtime.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <typeinfo>

extern "C" {
#include "su3.h"
#include "flags.h"
#include "utils.h"
#include "dfl.h"
#include "vflds.h"
}
#include "vfields_gpu.h"
#include "global.h"
#include "gpu_geometry.cuh"
#include "gpu.h"
#include "nthread_gpu.h"

template <typename cmplx> static __global__ void fill_vbndry_dfl(int eo, cmplx *vgpu, cmplx *buf) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int iy, ix0, ifc, shift = 0;
    constexpr int face[] = { DFLFACE0 / 2, DFLFACE1 / 2, DFLFACE2 / 2, DFLFACE3 / 2 };
    if (ix >= DFLBNDRY) { return; }
    ix0 = ix;
    for (ifc = 0; ifc < 8; ifc++) {
        if (ix0 < face[ifc / 2]) {
            break;
        } else {
            shift += face[ifc / 2] * Ns_GPU;
            ix0 -= face[ifc / 2];
        }
    }

    dfl_surface_to_lex_eo(eo, ifc ^ 0x1, ix0, iy);

    for (int iy1 = 0; iy1 < Ns_GPU; iy1++) {
        buf[shift + ix0 + iy1 * face[ifc / 2]] = vgpu[iy + iy1 * (DFLVOLUME / 2)];
    }
}

__host__ void dfl_start_vcom_dble_gpu(int eo, complex_dble *vgpu) {
    complex_dble *wb_snd_gpu = (complex_dble *)(mpi_HaloExc_sndbuffer(EXCH_DFL_VEC_HALF_DBLE));

    fill_vbndry_dfl<complex_dble><<<(DFLBNDRY + NTHREAD_DFLBNDRY - 1) / NTHREAD_DFLBNDRY, NTHREAD_DFLBNDRY>>>(
        eo, vgpu + eo * DFLVOLUME / 2 * Ns_GPU, wb_snd_gpu);

    mpi_HaloExc_start(EXCH_DFL_VEC_HALF_DBLE);
}

__host__ void dfl_start_vcom_gpu(int eo, complex *vgpu) {
    complex *wb_snd_gpu = (complex *)(mpi_HaloExc_sndbuffer(EXCH_DFL_VEC_HALF_FLT));

    fill_vbndry_dfl<complex><<<(DFLBNDRY + NTHREAD_DFLBNDRY - 1) / NTHREAD_DFLBNDRY, NTHREAD_DFLBNDRY>>>(
        eo, vgpu + eo * DFLVOLUME / 2 * Ns_GPU, wb_snd_gpu);

    mpi_HaloExc_start(EXCH_DFL_VEC_HALF_FLT);
}

__host__ complex_dble *dfl_wait_vcom_dble_gpu() {
    complex_dble *wb_rcv_gpu = (complex_dble *)(mpi_HaloExc_rcvbuffer(EXCH_DFL_VEC_HALF_DBLE));

    mpi_HaloExc_wait(EXCH_DFL_VEC_HALF_DBLE);

    return wb_rcv_gpu;
}

__host__ complex *dfl_wait_vcom_gpu() {
    complex *wb_rcv_gpu = (complex *)(mpi_HaloExc_rcvbuffer(EXCH_DFL_VEC_HALF_FLT));

    mpi_HaloExc_wait(EXCH_DFL_VEC_HALF_FLT);

    return wb_rcv_gpu;
}
