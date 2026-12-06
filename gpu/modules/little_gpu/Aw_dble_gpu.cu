
/*******************************************************************************
*
* File Aw_dble_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*
* Application of the double-precision little Wilson-Dirac operator Aw.
*
*
* void Aweeinv_dble_gpu(complex_dble *vd, complex_dble *wd)
*     Applies the inverse of the even-even part of the little Dirac operator
*     to the field vd and assigns the result to the field wd on the even
*     blocks. On the odd blocks, wd is unchanged.
*
* void Awooinv_dble_gpu(complex_dble *vd, complex_dble *wd)
*     Applies the inverse of the odd-odd part of the little Dirac operator
*     to the field vd and assigns the result to the field wd on the odd
*     blocks. On the even blocks, wd is unchanged.
*
* void Awoe_dble_gpu(complex_dble *vd, complex_dble *wd)
*     Applies the odd-even part of the little Dirac operator to the field vd
*     and assigns the result to the field wd on the odd blocks. On the even
*     blocks, wd is unchanged.
*
* void Aweo_dble_gpu(complex_dble *vd, complex_dble *wd)
*     Applies the even-odd part of the little Dirac operator to the field vd
*     and *subtracts* the result from the field wd on the even blocks. On the
*     odd blocks, wd is unchanged.
*
* template <int eo, int dir, int nthread>
* static __global__ void Awxx_dble_gpu_kernel_boundary(complex_dble *aw, complex_dble *vin, complex_dble *vout)
*     Kernel, Applies the even/odd part of the little Dirac operator to the boundary part of the field vd in direction dir (with 0<= dir< 8)
*     and assigns the result to the field wd on the even/odd blocks depending the eo parameters.
*
* template <int eo, int nthread>
* static __global__ void Awxx_dble_gpu_kernel_bulk(complex_dble *aw, complex_dble *vin, complex_dble *vout)
*     Kernel, Applies the even/odd part of the little Dirac operator to the bulk part of the field vd
*     and assigns the result to the field wd on the even/odd blocks depending the eo parameters.
*
* The little Dirac operator and the associated data structures are described
* in the file README.Aw.
*
* The programs Aweeinv_dble_gpu(), Awooinv_dble_gpu() Awoe_dble_gpu() and Aweo_dble_gpu(), assume the even-odd
* preconditioned operator to be up-to-date (see Aw_ops.c).
*
* Input and output fields must be different.
*
* The programs in this module are assumed to be called on all MPI processes simultaneously.
*
*
*******************************************************************************/

#define AW_DBLE_C_GPU

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <omp.h>
extern "C" {
#include "flags.h"
#include "utils.h"
#include "vflds.h"
#include "linalg.h"
#include "dfl.h"
#include "little.h"
#include "global.h"
}
#include "little_gpu.h"
#include "cublas_v2.h"
#include "gpu.h"
//#include "valg_gpu.cuh"
#include "valg_dble_gpu.cuh"
#include "vfields_gpu.h"
#include "gpu_geometry.cuh"
#include "cmat_gpu.cuh"
#include "nthread_gpu.h"
#include "utils_gpu.h"

static int check_dflparms = 0;

template <int eo, int dir, int nthread>
static __global__ void Awxx_dble_gpu_kernel_boundary(complex_dble *aw, complex_dble *vin, complex_dble *vout) {
    int ifc, ix1, iy;
    int ix = blockIdx.x;
    int ii = threadIdx.x;
    __shared__ complex_dble aws[Ns_GPU * Ns_GPU];

    __shared__ complex_dble vec_in[Ns_GPU];
    __shared__ complex_dble vec_out[Ns_GPU];
    constexpr int faces[] = { DFLFACE0, DFLFACE1, DFLFACE2, DFLFACE3 };
    constexpr int face = faces[dir];

    if (ix >= face) { return; }

    /* forward and backward direction x1 is index on one of the surfaces only*/
    ix1 = ix;
    ifc = 2 * dir;

    if (ix1 >= face / 2) {
        ix1 -= face / 2;
        ifc = 2 * dir + 1;
        ix += (Ns_GPU - 1) * face / 2;
    }

    dfl_surface_to_lex_eo(eo, ifc, ix1, iy);

    iy += eo * DFLVOLUME / 2;

    for (int iy1 = 0; iy1 < Ns_GPU; iy1++) {
        vec_in[iy1] = vin[ix + iy1 * face / 2];
    }

    load_cstruct_gpu_i<complex_dble, DFLVOLUME, Ns_GPU * Ns_GPU, nthread>(iy, ii, aw + DFLVOLUME * Ns_GPU * Ns_GPU * ifc, aws);

    load_cstruct_gpu_i<complex_dble, DFLVOLUME, Ns_GPU, nthread>(iy, ii, vout, vec_out);
    __syncthreads();

    if (eo == 1) {
        cmat_vec_add_assign_gpu_i<complex_dble, nthread>(Ns_GPU, ii, aws, vec_in, vec_out);
    } else {
        cmat_vec_sub_assign_gpu_i<complex_dble, nthread>(Ns_GPU, ii, aws, vec_in, vec_out);
    }
    write_cstruct_gpu_i<complex_dble, DFLVOLUME, Ns_GPU, nthread>(iy, ii, vec_out, vout);
}

template <int eo, int nthread>
static __global__ void Awxx_dble_gpu_kernel_bulk(complex_dble *aw, complex_dble *vin, complex_dble *vout) {
    int ix = blockIdx.x;
    int ii = threadIdx.x;
    int sites[9];
    unsigned dirs;
    constexpr unsigned mask[8] = { DIR0, DIR1, DIR2, DIR3, DIR4, DIR5, DIR6, DIR7 };

    __shared__ complex_dble aws[Ns_GPU * Ns_GPU];
    __shared__ complex_dble vec_in[Ns_GPU];
    __shared__ complex_dble vec_out[Ns_GPU];

    if (ix >= DFLVOLUME / 2) { return; }

    dfl_index_neighbor<DFLB0, DFLB1, DFLB2, DFLB3, eo>(ix, sites, &dirs);

    if (eo == 1) {
        for (int j = ii; j < Ns_GPU; j += nthread) {
            vec_out[j].re = 0.0;
            vec_out[j].im = 0.0;
        }
    } else {
        load_cstruct_gpu_i<complex_dble, DFLVOLUME, Ns_GPU, nthread>(sites[0], ii, vout, vec_out);
    }

    for (int ifc = 0; ifc < 8; ifc++) {
        if (dirs & mask[ifc]) {
            load_cstruct_gpu_i<complex_dble, DFLVOLUME, Ns_GPU * Ns_GPU, nthread>(sites[0], ii,
                                                                                  aw + DFLVOLUME * Ns_GPU * Ns_GPU * ifc, aws);
            load_cstruct_gpu_i<complex_dble, DFLVOLUME, Ns_GPU, nthread>(sites[1 + ifc], ii, vin, vec_in);
            __syncthreads();

            if (eo == 1) {
                cmat_vec_add_assign_gpu_i<complex_dble, nthread>(Ns_GPU, ii, aws, vec_in, vec_out);
            } else {
                cmat_vec_sub_assign_gpu_i<complex_dble, nthread>(Ns_GPU, ii, aws, vec_in, vec_out);
            }
        }
    }

    write_cstruct_gpu_i<complex_dble, DFLVOLUME, Ns_GPU, nthread>(sites[0], ii, vec_out, vout);
    __syncthreads();
}

void Aweeinv_dble_gpu(complex_dble *vd, complex_dble *wd) {
    complex_dble *A;

    if (check_dflparms == 0) {
        check_dflparms = 1;
        set_dfl_geometry();

        check_sap_dfl_parms_cpu_gpu();
    }
    A = Awophat_dble_gpu().Ablk[0];

    vmul_double_gpu_eo_kernel<DFLVOLUME, Ns_GPU><<<(DFLVOLUME / 2 + NTHREAD_DFL - 1) / NTHREAD_DFL, NTHREAD_DFL>>>(wd, A, vd);
}

void Awooinv_dble_gpu(complex_dble *vd, complex_dble *wd) {
    complex_dble *rv, *rw, *A;

    if (check_dflparms == 0) {
        check_dflparms = 1;
        set_dfl_geometry();

        check_sap_dfl_parms_cpu_gpu();
    }

    A = Awophat_dble_gpu().Ablk[0] + Ns_GPU * Ns_GPU * DFLVOLUME / 2;
    rv = vd + Ns_GPU * DFLVOLUME / 2;
    rw = wd + Ns_GPU * DFLVOLUME / 2;
    vmul_double_gpu_eo_kernel<DFLVOLUME, Ns_GPU><<<(DFLVOLUME / 2 + NTHREAD_DFL - 1) / NTHREAD_DFL, NTHREAD_DFL>>>(rw, A, rv);
}

void Awoe_dble_gpu(complex_dble *vd, complex_dble *wd) {
    complex_dble *wb;
    Aw_dble_t Aw;

    if (check_dflparms == 0) {
        check_dflparms = 1;
        set_dfl_geometry();

        check_sap_dfl_parms_cpu_gpu();
    }

    if (DFLBNDRY > 0) { dfl_start_vcom_dble_gpu(0, vd); }

    Aw = Awop_dble_gpu();

    Awxx_dble_gpu_kernel_bulk<1, Ns_GPU><<<DFLVOLUME / 2, Ns_GPU>>>(Aw.Ahop[0], vd, wd);

    if (DFLBNDRY > 0) {
        int shift = 0;
        wb = dfl_wait_vcom_dble_gpu();
        if (NPROC0 > 1) {
            Awxx_dble_gpu_kernel_boundary<1, 0, Ns_GPU><<<DFLFACE0, Ns_GPU>>>(Aw.Ahop[0], wb + shift, wd);
            shift += DFLFACE0 * Ns_GPU;
        }

        if (NPROC1 > 1) {
            Awxx_dble_gpu_kernel_boundary<1, 1, Ns_GPU><<<DFLFACE1, Ns_GPU>>>(Aw.Ahop[0], wb + shift, wd);
            shift += DFLFACE1 * Ns_GPU;
        }

        if (NPROC2 > 1) {
            Awxx_dble_gpu_kernel_boundary<1, 2, Ns_GPU><<<DFLFACE2, Ns_GPU>>>(Aw.Ahop[0], wb + shift, wd);
            shift += DFLFACE2 * Ns_GPU;
        }

        if (NPROC3 > 1) { Awxx_dble_gpu_kernel_boundary<1, 3, Ns_GPU><<<DFLFACE3, Ns_GPU>>>(Aw.Ahop[0], wb + shift, wd); }
    }
}

void Aweo_dble_gpu(complex_dble *vd, complex_dble *wd) {
    complex_dble *wb;
    Aw_dble_t Aw;

    if (check_dflparms == 0) {
        check_dflparms = 1;
        set_dfl_geometry();

        check_sap_dfl_parms_cpu_gpu();
    }

    if (DFLBNDRY > 0) { dfl_start_vcom_dble_gpu(1, vd); }

    Aw = Awop_dble_gpu();

    Awxx_dble_gpu_kernel_bulk<0, Ns_GPU><<<DFLVOLUME / 2, Ns_GPU>>>(Aw.Ahop[0], vd, wd);

    if (DFLBNDRY > 0) {
        int shift = 0;
        wb = dfl_wait_vcom_dble_gpu();
        if (NPROC0 > 1) {
            Awxx_dble_gpu_kernel_boundary<0, 0, Ns_GPU><<<DFLFACE0, Ns_GPU>>>(Aw.Ahop[0], wb + shift, wd);
            shift += DFLFACE0 * Ns_GPU;
        }

        if (NPROC1 > 1) {
            Awxx_dble_gpu_kernel_boundary<0, 1, Ns_GPU><<<DFLFACE1, Ns_GPU>>>(Aw.Ahop[0], wb + shift, wd);
            shift += DFLFACE1 * Ns_GPU;
        }

        if (NPROC2 > 1) {
            Awxx_dble_gpu_kernel_boundary<0, 2, Ns_GPU><<<DFLFACE2, Ns_GPU>>>(Aw.Ahop[0], wb + shift, wd);
            shift += DFLFACE2 * Ns_GPU;
        }

        if (NPROC3 > 1) { Awxx_dble_gpu_kernel_boundary<0, 3, Ns_GPU><<<DFLFACE3, Ns_GPU>>>(Aw.Ahop[0], wb + shift, wd); }
    }
}
