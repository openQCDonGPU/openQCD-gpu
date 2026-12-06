
/*******************************************************************************
*
* File Awhat_dble_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Computation of the Awhat double terms of the little Dirac operator.
*
*
* complex_dble *get_Awhat_workspace(void)
*     Returns the GPU workspace used for the intermediate odd-parity vector
*     in Awhat_dble_gpu(). The workspace is allocated by set_Awhat_dble_gpu().
*
* __global__ void set_Awhat_dble_gpu_kernel(complex_dble *aw, complex_dble *awhat, complex_dble *aw_hop, complex_dble *awhat_hop,
*                                           int *lfail)
*     Forms the double-precision even-odd preconditioned little Dirac block
*     matrices and hopping matrices on the GPU. lfail marks blocks whose
*     matrix inversion exceeds the Frobenius condition-number limit.
*
* int set_Awhat_dble_gpu(Aw_dble_t *Min, Aw_dble_t *Mout)
*     Allocates persistent GPU workspaces if necessary, launches the
*     preconditioning kernel, reduces its inversion-failure flag over MPI,
*     and updates the little modes. Returns nonzero if any block is unsafe.
*
* void set_awhat_skip_comm(int on)
*     Sets the process-local test switch that skips Awhat halo communication.
*
* void Awhat_dble_gpu(complex_dble *vd, complex_dble *wd)
*     Applies the double-precision even-odd preconditioned little Dirac
*     operator. For each parity it starts all active halo faces, launches the
*     bulk kernel, waits for each active plus/minus face pair in direction
*     order, and launches the matching boundary kernel on the default CUDA
*     stream. The even-parity exchange begins only after all odd-parity
*     boundary kernels are queued.
*
*******************************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <typeinfo>
#include <float.h>
extern "C" {
#include "su3.h"
#include "utils.h"
#include "linalg.h"
}
#include "gpu.h"
#include "cmat_gpu.cuh"
#include <cuda_runtime.h>
#include <cub/device/device_reduce.cuh>
#include "little_gpu.h"
#include "utils_gpu.h"
#include "gpu_geometry.cuh"
#include "vfields_gpu.h"
#include "Awhat_gpu.cuh"

static complex_dble *votmp;

complex_dble *get_Awhat_workspace(void) {
    return votmp;
}

__global__ void set_Awhat_dble_gpu_kernel(complex_dble *aw, complex_dble *awhat, complex_dble *aw_hop, complex_dble *awhat_hop,
                                          int *lfail) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    if (ix >= DFLVOLUME) { return; }
    int ie;
    double fnsq, fnsqi;
    complex_dble aws[Ns_GPU * Ns_GPU];
    complex_dble bws[Ns_GPU * Ns_GPU];
    complex_dble cws[Ns_GPU * Ns_GPU];
    double rsv[Ns_GPU];

    load_cstruct_gpu<complex_dble, DFLVOLUME, Ns_GPU * Ns_GPU>(ix, aw, aws);

    ie = fwd_house_dble_gpu(Ns_GPU, aws, cws, rsv, bws, &fnsq);

    if (ie == 0) {
        solv_sys_dble_gpu(Ns_GPU, cws, bws);
        bck_house_dble_gpu(Ns_GPU, cws, rsv, bws);

        write_cstruct_gpu<complex_dble, DFLVOLUME, Ns_GPU * Ns_GPU>(ix, bws, awhat);

        fnsqi = 0.0;
        for (int i = 0; i < Ns_GPU * Ns_GPU; i++) {
            fnsqi += ((bws[i]).re * (bws[i]).re + (bws[i]).im * (bws[i]).im);
        }

        if (sqrt(fnsq * fnsqi) > MAX_FROBENIUS) { lfail[ix] = 1; }

        for (int ifc = 0; ifc < 8; ifc++) {
            load_cstruct_gpu<complex_dble, DFLVOLUME, Ns_GPU * Ns_GPU>(ix, aw_hop + DFLVOLUME * Ns_GPU * Ns_GPU * ifc, aws);
            cmat_mul_dble_gpu(Ns_GPU, bws, aws, cws);
            write_cmat_aos_gpu<complex_dble, DFLVOLUME, Ns_GPU * Ns_GPU>(ix, cws,
                                                                         awhat_hop + DFLVOLUME * Ns_GPU * Ns_GPU * ifc);
        }
    } else {
        lfail[ix] = 1;
    }
}

int set_Awhat_dble_gpu(Aw_dble_t *Min, Aw_dble_t *Mout) {
    static void *d_tmp_storage = nullptr;
    static size_t tmp_storage_bytes = 0;
    cudaError_t err;
    int ret = 0;

    static int *lfail = nullptr;

    if (d_tmp_storage == nullptr) {
        err = cudaMalloc((void **)&lfail, (DFLVOLUME + 1) * sizeof(*lfail));
        error_check(err);
        cub::DeviceReduce::Max(d_tmp_storage, tmp_storage_bytes, lfail, lfail + DFLVOLUME, DFLVOLUME);
        err = cudaMalloc(&d_tmp_storage, tmp_storage_bytes);
        error_check(err);
        err = cudaMalloc(&votmp, DFLVOLUME * Ns_GPU * sizeof(complex_dble));
        error_check(err);
        last_error_check();
    }
    cudaMemset(lfail, 0, (DFLVOLUME + 1) * sizeof(*lfail));
    cudaDeviceSynchronize();

    set_Awhat_dble_gpu_kernel<<<(DFLVOLUME + NTHREADS_GPU - 1) / NTHREADS_GPU, NTHREADS_GPU>>>(
        Min->Ablk[0], Mout->Ablk[0], Min->Ahop[0], Mout->Ahop[0], lfail);

    last_error_check();

    cub::DeviceReduce::Max(d_tmp_storage, tmp_storage_bytes, lfail, lfail + DFLVOLUME, DFLVOLUME);

    if (NPROC > 1) {
        MPI_Allreduce(lfail + DFLVOLUME, lfail, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        err = cudaMemcpy(&ret, lfail, sizeof(ret), cudaMemcpyDeviceToHost);
        error_check(err);
    } else {
        err = cudaMemcpy(&ret, lfail + DFLVOLUME, sizeof(ret), cudaMemcpyDeviceToHost);
        error_check(err);
    }

    ret |= set_ltl_modes_gpu();
    return ret;
}
extern "C" {
int awhat_skip_comm_flag = 0;
void set_awhat_skip_comm(int on) {
    awhat_skip_comm_flag = on;
}
}
void Awhat_dble_gpu(complex_dble *vd, complex_dble *wd) {
    Aw_dble_t Aw;
    complex_dble *wv, *wb;
    constexpr int nthread = Ns_GPU;

    wv = votmp;
    Aw = Awophat_dble_gpu();

    if (DFLBNDRY > 0 && !awhat_skip_comm_flag) { dfl_start_vcom_dble_gpu(0, vd); }

    Awhat_gpu_kernel_bulk_preinit_atomic<1, complex_dble, Ns_GPU><<<DFLVOLUME / 2, Ns_GPU>>>(nullptr, wv);
    Awhat_gpu_kernel_bulk_atomic<1, complex_dble, Ns_GPU><<<dim3(DFLVOLUME / 2, 8), Ns_GPU>>>(Aw.Ahop[0], vd, wv);

    if (DFLBNDRY > 0 && !awhat_skip_comm_flag) {
        if (NPROC0 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 0);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 1);
            wb = (complex_dble *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_DBLE, 0);
            Awhat_gpu_kernel_boundary<1, 0, complex_dble, nthread><<<DFLFACE0, Ns_GPU>>>(Aw.Ahop[0], wb, wv);
        }

        if (NPROC1 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 2);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 3);
            wb = (complex_dble *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_DBLE, 2);
            Awhat_gpu_kernel_boundary<1, 1, complex_dble, nthread><<<DFLFACE1, Ns_GPU>>>(Aw.Ahop[0], wb, wv);
        }

        if (NPROC2 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 4);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 5);
            wb = (complex_dble *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_DBLE, 4);
            Awhat_gpu_kernel_boundary<1, 2, complex_dble, nthread><<<DFLFACE2, Ns_GPU>>>(Aw.Ahop[0], wb, wv);
        }

        if (NPROC3 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 6);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 7);
            wb = (complex_dble *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_DBLE, 6);
            Awhat_gpu_kernel_boundary<1, 3, complex_dble, nthread><<<DFLFACE3, Ns_GPU>>>(Aw.Ahop[0], wb, wv);
        }
        dfl_start_vcom_dble_gpu(1, wv);
    }

    Awhat_gpu_kernel_bulk_preinit_atomic<0, complex_dble, Ns_GPU><<<DFLVOLUME / 2, Ns_GPU>>>(vd, wd);
    Awhat_gpu_kernel_bulk_atomic<0, complex_dble, Ns_GPU><<<dim3(DFLVOLUME / 2, 8), Ns_GPU>>>(Aw.Ahop[0], wv, wd);

    if (DFLBNDRY > 0 && !awhat_skip_comm_flag) {
        if (NPROC0 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 0);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 1);
            wb = (complex_dble *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_DBLE, 0);
            Awhat_gpu_kernel_boundary<0, 0, complex_dble, nthread><<<DFLFACE0, Ns_GPU>>>(Aw.Ahop[0], wb, wd);
        }

        if (NPROC1 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 2);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 3);
            wb = (complex_dble *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_DBLE, 2);
            Awhat_gpu_kernel_boundary<0, 1, complex_dble, nthread><<<DFLFACE1, Ns_GPU>>>(Aw.Ahop[0], wb, wd);
        }

        if (NPROC2 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 4);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 5);
            wb = (complex_dble *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_DBLE, 4);
            Awhat_gpu_kernel_boundary<0, 2, complex_dble, nthread><<<DFLFACE2, Ns_GPU>>>(Aw.Ahop[0], wb, wd);
        }

        if (NPROC3 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 6);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_DBLE, 7);
            wb = (complex_dble *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_DBLE, 6);
            Awhat_gpu_kernel_boundary<0, 3, complex_dble, nthread><<<DFLFACE3, Ns_GPU>>>(Aw.Ahop[0], wb, wd);
        }
    }
}
