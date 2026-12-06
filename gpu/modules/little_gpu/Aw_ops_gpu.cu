
/*******************************************************************************
*
* File Aw_ops_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*
* Allocation and computation of the little Dirac operator.
*
* static void alloc_Awd_gpu(Aw_dble_t *Aw)
*     Allocates the nine GPU-resident double-precision block and hopping
*     matrices and assigns their contiguous device storage to Aw.
*
* static void alloc_Aws_gpu(Aw_t *Aw)
*     Allocates the nine GPU-resident single-precision block and hopping
*     matrices and assigns their contiguous device storage to Aw.
*
* Aw_dble_t Awop_dble_gpu(void)
*     Returns the lazily allocated double-precision little Dirac operator.
*
* Aw_dble_t Awophat_dble_gpu(void)
*     Returns the lazily allocated double-precision even-odd preconditioned
*     little Dirac operator.
*
* Aw_t Awop_gpu(void)
*     Returns the lazily allocated single-precision little Dirac operator.
*
* Aw_t Awophat_gpu(void)
*     Returns the lazily allocated single-precision even-odd preconditioned
*     little Dirac operator.
*
*   void set_Aw_gpu(double mu)
*     Computes the single- and the double-precision little Dirac operator.
*     The SW term is updated if needed and the twisted mass is set to mu.
*     If the twisted-mass flag is set, the twisted-mass term is switched
*     off on the odd sites of the lattice.
*
*   int set_Awhat_gpu(double mu)
*     Computes the single- and the double-precision even-odd preconditioned
*     little Dirac operator. The program calls set_Aw_gpu(mu) and thus updates
*     the operator w/o even-odd preconditioning too. The little modes are
*     updated as well (see ltl_modes_gpu.cu). On exit the program returns 0 if
*     all matrix inversions were safe and 1 if not.
*
* void Awhat_gpu(complex *vd, complex *wd)
*     Applies the even-odd preconditioned little Dirac operator to the field
*     vd and assigns the result to the field wd on the even blocks. On the odd
*     blocks, wd is unchanged. The routine starts the halo exchange for each
*     parity, launches the bulk kernel, then waits for the two faces of each
*     active lattice direction before launching that direction's boundary
*     kernel. The boundary kernels remain ordered from direction zero through
*     direction three on the default CUDA stream. After all odd-parity
*     boundaries are queued, the even-parity halo exchange is started.
*
* For a description of the little Dirac operator and the associated data
* structures see README.Aw. The twisted-mass flag is retrieved from the
* parameter data base (see flags/lat_parms.c).
*
* The inversion of a double-precision complex matrix is considered to be
* safe if and only if its Frobenius condition number is less than 10^6.
* The program set_Awhat_gpu() calls set_Awhat_dble_gpu(), which
* requires a workspace of 2 double-precision complex vector fields.
*
* The programs in this module are assumed to be called by the OpenMP master
* thread on all MPI processes simultaneously.
*
*
*******************************************************************************/

#define AW_OPS_C_GPU
#include <cuda_runtime.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <omp.h>
extern "C" {
#include "flags_gpu.h"
#include "flags.h"
#include "vflds.h"
#include "linalg.h"
#include "block.h"
#include "dfl.h"
#include "little.h"
#include "global.h"
}
#include "little_gpu.h"
#include "gpu.h"
#include "vfields_gpu.h"
#include "Awhat_dble_gpu.h"
#include "Awhat_gpu.cuh"
#include "gpu_geometry.cuh"
#include "utils_gpu.h"

static int old_eo;
static double old_m0, old_mu;
static Aw_t Aws = { 0, 0, nullptr, nullptr }, Awshat = { 0, 0, nullptr, nullptr };
static Aw_dble_t Awd = { 0, 0, nullptr, nullptr }, Awdhat = { 0, 0, nullptr, nullptr };

static void alloc_Awd_gpu(Aw_dble_t *Aw) {
    int n;
    complex_dble **ww, *w;
    cudaError_t err;

    ww = (complex_dble **)malloc(9 * sizeof(*ww));

    err = cudaMalloc(&w, 9 * DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(*w));
    error_check(err);

    error_gpu((ww == nullptr) || (w == nullptr), 1, "alloc_Awd_gpu [Aw_ops_gpu.cu]", "Unable to allocate matrix arrays");

    for (n = 0; n < 9; n++) {
        ww[n] = w;
        w += DFLVOLUME * Ns_GPU * Ns_GPU;
    }

    (*Aw).Ns = Ns_GPU;
    (*Aw).nb = DFLVOLUME;
    (*Aw).Ablk = ww;
    (*Aw).Ahop = ww + 1;
}

static void alloc_Aws_gpu(Aw_t *Aw) {
    int n;
    complex **ww, *w;
    cudaError_t err;

    ww = (complex **)malloc(9 * sizeof(*ww));

    err = cudaMalloc(&w, 9 * DFLVOLUME * Ns_GPU * Ns_GPU * sizeof(*w));
    error_check(err);

    error_gpu((ww == nullptr) || (w == nullptr), 1, "alloc_Aws_gpu [Aw_ops_gpu.cu]", "Unable to allocate matrix arrays");

    for (n = 0; n < 9; n++) {
        ww[n] = w;
        w += DFLVOLUME * Ns_GPU * Ns_GPU;
    }

    (*Aw).Ns = Ns_GPU;
    (*Aw).nb = DFLVOLUME;
    (*Aw).Ablk = ww;
    (*Aw).Ahop = ww + 1;
}

Aw_dble_t Awop_dble_gpu(void) {
    if (Awd.Ns == 0) { alloc_Awd_gpu(&Awd); }

    return Awd;
}

Aw_dble_t Awophat_dble_gpu(void) {
    if (Awdhat.Ns == 0) { alloc_Awd_gpu(&Awdhat); }

    return Awdhat;
}

Aw_t Awop_gpu(void) {
    if (Aws.Ns == 0) { alloc_Aws_gpu(&Aws); }

    return Aws;
}

Aw_t Awophat_gpu(void) {
    if (Awshat.Ns == 0) { alloc_Aws_gpu(&Awshat); }

    return Awshat;
}

void set_Aw_gpu(double mu) {
    double dprms[1];

    if (NPROC > 1) {
        dprms[0] = mu;
        bcast(dprms, 1);
        error_gpu(dprms[0] != mu, 1, "set_Aw_gpu [Aw_ops_gpu.cu]", "Parameters are not global");
    }

    if (query_flags_gpu(AW_UP2DATE_GPU) == 1) {
        if (update_Awblk_gpu(mu)) { assign_vd2v_gpu(DFLVOLUME * Ns_GPU * Ns_GPU, Awd.Ablk[0], Aws.Ablk[0]); }
    } else {
        set_Awblk_gpu(mu);
        set_Awhop_gpu();

        if (Aws.Ns == 0) { alloc_Aws_gpu(&Aws); }

        assign_vd2v_gpu(9 * DFLVOLUME * Ns_GPU * Ns_GPU, Awd.Ablk[0], Aws.Ablk[0]);
    }

    set_flags_gpu(COMPUTED_AW_GPU);
}

int set_Awhat_gpu(double mu) {
    int eo, ifail;
    double m0;
    sw_parms_t swp;
    tm_parms_t tm;

    set_Aw_gpu(mu);

    tm = tm_parms();
    swp = sw_parms();
    eo = tm.eoflg;
    m0 = swp.m0;

    if (query_flags_gpu(AWHAT_UP2DATE_GPU) == 1) {
        if ((eo == old_eo) && (m0 == old_m0) && (mu == old_mu)) { return 0; }
    } else {
        if (Awdhat.Ns == 0) { alloc_Awd_gpu(&Awdhat); }
        if (Awshat.Ns == 0) { alloc_Aws_gpu(&Awshat); }
    }

    ifail = set_Awhat_dble_gpu(&Awd, &Awdhat);

    if (Aws.Ns == 0) { alloc_Aws_gpu(&Aws); }
    assign_vd2v_gpu(9 * DFLVOLUME * Ns_GPU * Ns_GPU, Awdhat.Ablk[0], Awshat.Ablk[0]);

    old_eo = eo;
    old_m0 = m0;
    old_mu = mu;
    set_flags_gpu(COMPUTED_AWHAT_GPU);

    return ifail;
}

void Awhat_gpu(complex *vd, complex *wd) {
    Aw_t Aw;
    complex *wv, *wb;
    wv = (complex *)get_Awhat_workspace();
    Aw = Awophat_gpu();
    constexpr int nthread = Ns_GPU;

    if (DFLBNDRY > 0 && !awhat_skip_comm_flag) { dfl_start_vcom_gpu(0, vd); }

    Awhat_gpu_kernel_bulk_preinit_atomic<1, complex, Ns_GPU><<<DFLVOLUME / 2, Ns_GPU>>>(nullptr, wv);
    Awhat_gpu_kernel_bulk_atomic<1, complex, Ns_GPU><<<dim3(DFLVOLUME / 2, 8), Ns_GPU>>>(Aw.Ahop[0], vd, wv);

    if (DFLBNDRY > 0 && !awhat_skip_comm_flag) {
        if (NPROC0 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 0);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 1);
            wb = (complex *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_FLT, 0);
            Awhat_gpu_kernel_boundary<1, 0, complex, nthread><<<DFLFACE0, Ns_GPU>>>(Aw.Ahop[0], wb, wv);
        }

        if (NPROC1 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 2);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 3);
            wb = (complex *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_FLT, 2);
            Awhat_gpu_kernel_boundary<1, 1, complex, nthread><<<DFLFACE1, Ns_GPU>>>(Aw.Ahop[0], wb, wv);
        }

        if (NPROC2 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 4);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 5);
            wb = (complex *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_FLT, 4);
            Awhat_gpu_kernel_boundary<1, 2, complex, nthread><<<DFLFACE2, Ns_GPU>>>(Aw.Ahop[0], wb, wv);
        }

        if (NPROC3 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 6);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 7);
            wb = (complex *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_FLT, 6);
            Awhat_gpu_kernel_boundary<1, 3, complex, nthread><<<DFLFACE3, Ns_GPU>>>(Aw.Ahop[0], wb, wv);
        }

        dfl_start_vcom_gpu(1, wv);
    }

    Awhat_gpu_kernel_bulk_preinit_atomic<0, complex, Ns_GPU><<<DFLVOLUME / 2, Ns_GPU>>>(vd, wd);
    Awhat_gpu_kernel_bulk_atomic<0, complex, Ns_GPU><<<dim3(DFLVOLUME / 2, 8), Ns_GPU>>>(Aw.Ahop[0], wv, wd);

    if (DFLBNDRY > 0 && !awhat_skip_comm_flag) {
        if (NPROC0 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 0);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 1);
            wb = (complex *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_FLT, 0);
            Awhat_gpu_kernel_boundary<0, 0, complex, nthread><<<DFLFACE0, Ns_GPU>>>(Aw.Ahop[0], wb, wd);
        }

        if (NPROC1 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 2);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 3);
            wb = (complex *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_FLT, 2);
            Awhat_gpu_kernel_boundary<0, 1, complex, nthread><<<DFLFACE1, Ns_GPU>>>(Aw.Ahop[0], wb, wd);
        }

        if (NPROC2 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 4);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 5);
            wb = (complex *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_FLT, 4);
            Awhat_gpu_kernel_boundary<0, 2, complex, nthread><<<DFLFACE2, Ns_GPU>>>(Aw.Ahop[0], wb, wd);
        }

        if (NPROC3 > 1) {
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 6);
            mpi_HaloExc_wait_dir(EXCH_DFL_VEC_HALF_FLT, 7);
            wb = (complex *)mpi_HaloExc_rcvbuffer_dir(EXCH_DFL_VEC_HALF_FLT, 6);
            Awhat_gpu_kernel_boundary<0, 3, complex, nthread><<<DFLFACE3, Ns_GPU>>>(Aw.Ahop[0], wb, wd);
        }
    }
}
