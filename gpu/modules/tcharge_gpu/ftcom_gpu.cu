
/*******************************************************************************
*
* File ftcom_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Communication routines for the field-strength tensor F_{mu,nu} and the associated X-tensor on the GPU.
* The communication is performed plane-by-plane, where each plane corresponds to one of the six
* independent (mu,nu) index pairs: (0,1), (0,2), (0,3), (2,3), (3,1), (1,2).
* For each plane, the exchange of data proceeds in two stages: first along the mu direction,
* and subsequently along the nu direction. Intermediate "corner" terms arising from
* the mu->nu communication path are correctly assembled and merged
* into the data transmitted in the nu direction.
* After both communication stages are completed, the received contributions are added to the local field-strength
* array on the relevant boundary surfaces. All routines act globally and must be called simultaneously on all MPI processes.
* The communication buffers are provided by the HALO exchange layer using the exchange types EXCH_FTENSOR1_DBLE and EXCH_FTENSOR2_DBLE.
*
* void fcom1(int n)
* Initiates the first-stage (mu-direction) communication for plane n.
* Starts the halo exchange of type EXCH_FTENSOR1_DBLE along the mu direction.
*  Must be called concurrently on all MPI processes.
*  Non-blocking; completion is handled by fcom2.
*
*
* void fcom2(int n, int tmin, int tmax, u3_alg_field_dble *snd_buf2,
*            u3_alg_field_dble *ftn)
* Completes the two-stage communication for plane n.
* First waits for the mu-direction halo exchange and, if required,
* computes and inserts the mu->nu corner contributions into the nu send buffer.
*  Then initiates or finalizes the nu-direction exchange as appropriate.
*  After both exchanges complete, adds the received mu and nu boundary data to the local field ftn.
*  All updates are restricted to the time interval tmin <= x0 <= tmax.
*  Must be called by all MPI processes simultaneously.
*
* The programs fcom1() and fcom2() act globally and must be called
* simultaneously by all MPI processes.
*
*
* static void add_assign_X(u3_alg_dble *Y, u3_alg_dble *X, double r)
* Adds r times the element X to Y component-wise.
* Accumulate contributions to the X-tensor and field-strength tensor on the boundaries.
*
* template <int mu> static global void add_buffers(u3_alg_field_dble *f, u3_alg_field_dble *fbuf, int sign, int tmin, int tmax)
* Adds boundary data stored in fbuf to the local field f on the mu-oriented surface.
* Each GPU-thread processes one point on the mu face.
* Only updates points with time coordinate tmin <= x0 <= tmax.
* The sign parameter determines whether the received buffer is added or subtracted and hence sorted with the direction.
*
* template <int n> static global void add_corner(u3_alg_field_dble *fc, u3_alg_field_dble *fnu, int tmin, int tmax)
* Adds the corner term obtained from the mu->nu communication into the nu send buffer.
* Each GPU-thread handles one site of the mu-nu corner volume.
* Restricted to the time range tmin <= x0 <= tmax.
* Required for the correct assembly of F_{mu,nu} in the two-step plane communication.
*
*
*******************************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
extern "C" {
#include "flags_gpu.h"
#include "flags.h"
#include "utils.h"
}
#include "data_gpu.h"
#include "gpu.h"
#include "global.h"
#include "gpu_geometry.cuh"
#include "access_gpu.cuh"
#include "su3_func_gpu.cuh"
#include "tcharge_gpu.h"
#include "nthread_gpu.h"
#include "utils_gpu.h"

template <int n> static __device__ void make_corner_point(int ix, int &x0, int &x1, int &x2, int &x3) {
    if constexpr (n == 0) {
        x0 = 0;
        x1 = L1 - 1;
        x2 = ix / L3;
        x3 = ix - x2 * L3;
    } else if constexpr (n == 1) {
        x0 = 0;
        x1 = ix / L3;
        x2 = L2 - 1;
        x3 = ix - x1 * L3;
    } else if constexpr (n == 2) {
        x0 = 0;
        x1 = ix / L2;
        x2 = ix - x1 * L2;
        x3 = L3 - 1;
    } else if constexpr (n == 3) {
        x0 = ix / L1;
        x1 = ix - x0 * L1;
        x2 = 0;
        x3 = L3 - 1;
    } else if constexpr (n == 4) {
        x0 = ix / L2;
        x1 = L1 - 1;
        x2 = ix - L2 * x0;
        x3 = 0;
    } else if constexpr (n == 5) {
        x0 = ix / L3;
        x1 = 0;
        x2 = L2 - 1;
        x3 = ix - L3 * x0;
    }
}

static void __device__ __forceinline__ add_assign_X(u3_alg_dble *Y, u3_alg_dble *X, const double r) {
    Y[0].c1 += r * (*X).c1;
    Y[0].c2 += r * (*X).c2;
    Y[0].c3 += r * (*X).c3;
    Y[0].c4 += r * (*X).c4;
    Y[0].c5 += r * (*X).c5;
    Y[0].c6 += r * (*X).c6;
    Y[0].c7 += r * (*X).c7;
    Y[0].c8 += r * (*X).c8;
    Y[0].c9 += r * (*X).c9;
}

/* mu-nu plane. mu is the direction in which is communicated
 * nnu number of processes in nu direction
 * lnu size of local lattice in nu direction
 */

template <int mu>
static __global__ void add_buffers(u3_alg_field_dble *f, u3_alg_field_dble *fbuf, int sign, int tmin, int tmax) {
    int x[4];
    u3_alg_dble X, Y;

    constexpr int faces[] = { FACE0, FACE1, FACE2, FACE3 };
    constexpr int face = faces[mu];

    for (int ix = blockDim.x * blockIdx.x + threadIdx.x; ix < face; ix += gridDim.x * blockDim.x) {
        surface_point<mu, 0>(ix, x[0], x[1], x[2], x[3]);
        if ((x[0] < tmin) || (x[0] > tmax)) { continue; }
        int s = index_global_to_lex_cb<CBLK0, CBLK1, CBLK2, CBLK3>(x[0], x[1], x[2], x[3]);
        int iz = surface_to_lex(mu, x[0], x[1], x[2], x[3]);
        load_u3_alg_gpu<VOLUME>(s, f, &X);
        load_u3_alg_gpu<face>(iz, fbuf, &Y);
        add_assign_X(&X, &Y, sign * 0.125);
        set_u3_alg_gpu<VOLUME>(s, f, &X);
    }
}

template <int n> static __global__ void add_corner(u3_alg_field_dble *fc, u3_alg_field_dble *fnu, int tmin, int tmax) {
    int x[4];
    u3_alg_dble X, Y;

    constexpr int mus[] = { 0, 0, 0, 2, 3, 1 };
    constexpr int nus[] = { 1, 2, 3, 3, 1, 2 };
    constexpr int faces[] = { FACE0, FACE1, FACE2, FACE3 };
    constexpr int ll[] = { L0, L1, L2, L3 };
    constexpr int nu = nus[n];
    constexpr int mu = mus[n];
    constexpr int face2 = faces[nu];
    constexpr int cvol = VOLUME / ll[mu] / ll[nu];

    for (int ix = blockDim.x * blockIdx.x + threadIdx.x; ix < cvol; ix += gridDim.x * blockDim.x) {
        make_corner_point<n>(ix, x[0], x[1], x[2], x[3]);
        if ((x[0] < tmin) || (x[0] > tmax)) { continue; }

        int iz = perp_plane_to_lex(mu, nu, x);
        load_u3_alg_gpu<cvol>(iz, fc, &Y);
        iz = surface_to_lex(nu, x[0], x[1], x[2], x[3]);
        load_u3_alg_gpu<face2>(iz, fnu, &X);
        add_assign_X(&X, &Y, -1);
        set_u3_alg_gpu<face2>(iz, fnu, &X);
    }
}

void fcom1(int n) {
    cudaDeviceSynchronize();

    mpi_HaloExc_start_dir(EXCH_FTENSOR1_DBLE, n);
}

void fcom2(int n, int tmin, int tmax, u3_alg_field_dble *ftn) {
    int mus[] = { 0, 0, 0, 2, 3, 1 };
    int nus[] = { 1, 2, 3, 3, 1, 2 };
    int faces[] = { FACE0, FACE1, FACE2, FACE3 };
    int nu = nus[n];
    int mu = mus[n];
    int fmu = faces[mu];
    int fnu = faces[nu];

    u3_alg_field_dble *r2 = (double *)mpi_HaloExc_rcvbuffer_dir(EXCH_FTENSOR2_DBLE, n);
    u3_alg_field_dble *s2 = (double *)mpi_HaloExc_sndbuffer_dir(EXCH_FTENSOR2_DBLE, n);

    if (fnu > 0) {
        if (fmu > 0) {
            switch (n) {
            case 0:
                add_corner<0><<<(L2 * L3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(r2, s2, tmin, tmax);
                break;
            case 1:
                add_corner<1><<<(L1 * L3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(r2, s2, tmin, tmax);
                break;
            case 2:
                add_corner<2><<<(L1 * L2 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(r2, s2, tmin, tmax);
                break;
            case 3:
                add_corner<3><<<(L0 * L1 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(r2, s2, tmin, tmax);
                break;
            case 4:
                add_corner<4><<<(L0 * L2 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(r2, s2, tmin, tmax);
                break;
            case 5:
                add_corner<5><<<(L0 * L3 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(r2, s2, tmin, tmax);
                break;
            default:
                error_gpu(1, 1, "fcom2 [ftcom.cu]", "Invalid plane %d", n);
            }
        }
        mpi_HaloExc_start_dir(EXCH_FTENSOR2_DBLE, n);
    }

    if (fmu > 0) {
        u3_alg_field_dble *r1 = (double *)mpi_HaloExc_rcvbuffer_dir(EXCH_FTENSOR1_DBLE, n);
        switch (mu) {
        case 0:
            add_buffers<0><<<(fmu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ftn, r1, +1, tmin, tmax);
            break;
        case 1:
            add_buffers<1><<<(fmu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ftn, r1, +1, tmin, tmax);
            break;
        case 2:
            add_buffers<2><<<(fmu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ftn, r1, +1, tmin, tmax);
            break;
        case 3:
            add_buffers<3><<<(fmu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ftn, r1, +1, tmin, tmax);
            break;
        default:
            error_gpu(1, 1, "fcom2 [ftcom.cu]", "Invalid plane %d", n);
        }
        error_check(cudaPeekAtLastError());
    }

    if (fnu > 0) {
        mpi_HaloExc_wait_dir(EXCH_FTENSOR2_DBLE, n);

        switch (nu) {
        case 0:
            add_buffers<0><<<(fnu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ftn, r2, -1, tmin, tmax);
            break;
        case 1:
            add_buffers<1><<<(fnu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ftn, r2, -1, tmin, tmax);
            break;
        case 2:
            add_buffers<2><<<(fnu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ftn, r2, -1, tmin, tmax);
            break;
        case 3:
            add_buffers<3><<<(fnu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ftn, r2, -1, tmin, tmax);
            break;
        default:
            error_gpu(1, 1, "fcom2 [ftcom_gpu.cu]", "Invalid plane %d", n);
        }
    }
}
