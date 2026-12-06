
/*******************************************************************************
*
* File ftensor_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Computation of the symmetric field tensor.
*
* ft_dble_t get_ftensor_gpu(void)
*  Returns the current field tensor descriptor ftd. If the tensor storage
*  has not yet been allocated, calls alloc_fts() first. This function does
*  not recompute the tensor; it only guarantees that the device arrays
*  ftd.f[0] to ftd.f[5] exist and can be used by the caller.
*
*   ft_dble_t ftensor_gpu(void)
*     Computes the symmetric field tensor of the global double-precision
*     gauge field and returns the pointers ft.f[0],..,.fft[5] to the field
*     components with the Lorentz indices (0,1),(0,2),(0,3),(2,3),(3,1),
*     (1,2). The arrays are automatically allocated if needed. Along the
*     boundaries of the lattice (if any), the program sets the field to
*     zero. On exit the flag COMPUTED_FTS_GPU is set in the global
*     flag data base.
*
*
* At all points x in the interior of the global lattice, the (mu,nu)-component
* of the field tensor is defined by
*
*  F_{mu,nu}(x) = (1/8)*[Q_{mu,nu}(x)-Q_{nu,mu}(x)],
*
* where
*
*  Q_{mu,nu}(x) = U(x,mu)*U(x+mu,nu)*U(x+nu,mu)^dag*U(x,nu)^dag + (3 more)
*
* denotes the sum of the four plaquette loops at x in the (mu,nu)-plane (the
* same as in the case of the SW term). Elsewhere the elements of the field
* arrays are set to zero. The interior points are those at global time x0
* in the range
*
*  0<x0<NPROC0*L0-1        (open bc),
*
*  0<x0<NPROC0*L0          (SF and open-SF bc),
*
*  0<=x0<NPROC0*L0         (periodic bc).
*
* The computation proceeds in two stages. First, bulk contributions are
* computed on the local sublattice using the kernel build_fts_gpu. This
* kernel loads the gauge links in the selected plane, constructs the four
* oriented plaquette products, converts them into algebra elements and
* accumulates them into the tensor field. Only points within the allowed
* time range (tmin to tmax), determined by the boundary conditions and the
* process position in the global time direction, contribute to the tensor.
* All boundary points are set to zero.
* Second, off-process contributions from the three dimensional surfaces and
* from possible two dimensional corners must be included if the lattice is
* distributed across more than one MPI rank. These contributions require
* halo exchanges. The functions fill1 and fill2 prepare the send buffers for
* the surface and corner terms in the two directions of the plane, using the
* template kernel fill_buffers. The functions fcom1 and fcom2 then perform
* the directional exchanges through the MPI halo exchange layer and apply the
* received data to the tensor arrays. The template kernels add_buffers and
* add_corner perform the actual accumulation of the received surface and
* corner terms.
*
*
* Note that the tensor computed here is in the algebra of U(3), not SU(3).
* Each element is stored as a u3_alg_dble structure containing nine real
* numbers. Memory layout and alignment requirements are enforced by static
* checks in alloc_fts.
*
* This module must be called collectively by all MPI processes. All device
* kernels operate only on local data, but communication steps rely on the
* global halo exchange mechanisms and therefore require all ranks to enter
* the routines simultaneously.
*
*
* static void alloc_fts(void)
*  Allocates the device storage for the double precision field tensor
*  components ftd.f[0] to ftd.f[5].
*
* static void add_assign_X(u3_alg_dble *Y, u3_alg_dble *X, const double r)
*  Adds r times the element pointed to by X to the element pointed to by Y
*  component wise.
*
* static global void build_fts_gpu(int n, int tmin, int tmax, const links_dble_t lks, u3_alg_field_dble *f)
*  Computes the contribution of the four plaquette loops in plane n at
*  every lattice site and stores the result in the array f. Only sites whose
*  global time coordinate lies in the range tmin to tmax are updated
*
* template <int n, int dir>
* static global void fill_buffers(links_dble_t lks, u3_alg_field_dble *f,
*                                 u3_alg_field_dble *f2)
*  Prepares communication buffers for the tensor in plane n. The template
*  parameter dir selects which direction is treated as the communication
*  direction (dir = 0 uses the nu direction for corner information, dir = 1
*  uses the mu direction).
*  For each site on the outer mu surface this
*  kernel builds a local contribution X from gauge links in directions mu
*  and nu and stores it in the face buffer f.
*  Both f and f2 are later sent through the halo exchange layer.
*
* static void fill1(int n, links_dble_t ud)
*  Fills the first set of send buffers for plane index n before the first
*  communication step. If the local lattice has
*  no external surface in direction mu, nothing is done.
*
* static void fill2(int n, links_dble_t ud)
*  Fills the second set of send buffers for plane index n before the
*  communication in the complementary direction nu.
*  If the local lattice has no external surface in direction nu,
*  the function returns without doing anything.
*
* static void ftensor_plane(int n, links_dble_t ud,
*                       u3_alg_field_dble *f,
*                       int tmin, int tmax)
* Assembles the field tensor component for plane n over the whole local
* sublattice. It first calls fill1 and starts the first stage of the halo
* exchange then launches build_fts_gpu to compute
* the bulk contribution, it then calls fill2 to prepare the second set of buffers.
* Any CUDA errors are checked and reported through error_check.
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
#include "lattice.h"
#include "data_gpu.h"
#include "gpu.h"
#include "global.h"
#include "gpu_geometry.cuh"
#include "access_gpu.cuh"
#include "su3_func_gpu.cuh"
#include "tcharge_gpu.h"

#include "nthread_gpu.h"

static ft_dble_t ftd;
static int nalloc = 0;

static void alloc_fts(void) {
    int n;

    static_assert(sizeof(u3_alg_dble) == (9 * sizeof(double)), "The u3_alg_dble structures are not properly packed");
    cudaError_t err = cudaMalloc(&(ftd.f[0]), sizeof(double) * 9 * 6 * VOLUME);
    error_check(err);

    for (n = 1; n < 6; n++) {
        ftd.f[n] = ftd.f[n - 1] + VOLUME * sizeof(u3_alg_dble) / sizeof(*(ftd.f[0]));
    }

    nalloc = 1;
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

static __global__ void build_fts_gpu(int n, int tmin, int tmax, const links_dble_t lks, u3_alg_field_dble *f) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    if (ix >= VOLUME) { return; }

    u3_alg_dble X = { 0, 0, 0, 0, 0, 0, 0, 0, 0 };

    clover_ctx c;
    const int t = clover_prepare(ix, n, c);

    if ((t >= tmin) && (t <= tmax)) {
        /* Carry reuse across consecutive terms: ub[2] -> ub[7] -> ub[5] */
        su3_dble carry ALIGNED16;
        su3_dble w1 ALIGNED16, w2 ALIGNED16;
        u3_alg_dble Y;

        /* ---------------- term 0 ---------------- */
        {
            su3_dble u0 ALIGNED16, u1 ALIGNED16, u2 ALIGNED16, u3 ALIGNED16;

            load_term0(lks, c, u0, u1, u2, u3);
            carry = u2; /* ub[2] */

            su3xsu3(&u0, &u1, &w1);
            su3dagxsu3dag(&u3, &u2, &w2);
            prod2u3alg(&w1, &w2, &Y);
            add_assign_X(&X, &Y, 0.125);
        }

        /* ---------------- term 1 ---------------- */
        {
            su3_dble u11 ALIGNED16, u10 ALIGNED16, u7 ALIGNED16;

            //const su3_dble &u2 = carry; /* ub[2] reused */
            load_term1_rest(lks, c, u11, u10, u7);

            su3xsu3dag(&carry, &u11, &w1);
            su3dagxsu3(&u10, &u7, &w2);
            prod2u3alg(&w1, &w2, &Y);
            add_assign_X(&X, &Y, 0.125);
            carry = u7; /* ub[7] */
        }

        /* ---------------- term 2 ---------------- */
        {
            su3_dble u8 ALIGNED16, u9 ALIGNED16, u5 ALIGNED16;

            //const su3_dble &u7 = carry; /* ub[7] reused */
            load_term2_rest(lks, c, u8, u9, u5);

            su3dagxsu3dag(&carry, &u8, &w1);
            su3xsu3(&u9, &u5, &w2);
            prod2u3alg(&w1, &w2, &Y);
            add_assign_X(&X, &Y, 0.125);
            carry = u5; /* ub[5] */
        }

        /* ---------------- term 3 ---------------- */
        {
            su3_dble u6 ALIGNED16, u4 ALIGNED16, u0 ALIGNED16;

            //            const su3_dble &u5 = carry; /* ub[5] reused */
            load_term3_rest(lks, c, u6, u4, u0);

            su3dagxsu3(&carry, &u6, &w1);
            su3xsu3dag(&u4, &u0, &w2);
            prod2u3alg(&w1, &w2, &Y);
            add_assign_X(&X, &Y, 0.125);
        }
    }

    set_u3_alg_gpu<VOLUME>(ix, f, &X);
}

/* mu-nu plane. mu is the direction in which is communicated
 * nnu number of processes in nu direction
 * lnu size of local lattice in nu direction
 **/

template <int n, int dir> static __global__ void fill_buffers(links_dble_t lks, u3_alg_field_dble *f, u3_alg_field_dble *f2) {
    int x[4];
    su3_dble u[7], w1, w2;
    constexpr int mus[] = { 0, 0, 0, 2, 3, 1 };
    constexpr int nus[] = { 1, 2, 3, 3, 1, 2 };
    constexpr int np[] = { NPROC0, NPROC1, NPROC2, NPROC3 };
    constexpr int faces[] = { FACE0, FACE1, FACE2, FACE3 };
    constexpr int ll[] = { L0, L1, L2, L3 };

    constexpr int nu = (dir == 0) ? nus[n] : mus[n];
    constexpr int mu = (dir == 0) ? mus[n] : nus[n];
    constexpr int face = faces[mu];
    constexpr int nnu = np[nu];
    constexpr int lnu = ll[nu];
    constexpr int cvol = (1 - dir) * (VOLUME / (ll[mu] * ll[nu])) * (1 - nnu % 2);
    for (int ix = blockDim.x * blockIdx.x + threadIdx.x; ix < face; ix += gridDim.x * blockDim.x) {
        surface_point<mu, 1>(ix, x[0], x[1], x[2], x[3]);

        int s = index_global(x[0], x[1], x[2], x[3]);

        loadSU3_dble<VOLUME>(s, lks.u[nu], u);
        loadSU3_dble<VOLUME>(s, lks.u[mu], u + 2);
        get_link_mu_nu(lks, x, nu, mu, u + 1);
        get_link_mu_nu(lks, x, mu, nu, u + 3);

        u3_alg_dble X, Y;

        su3xsu3dag(u + 3, u + 1, &w1);
        su3dagxsu3(u + 0, u + 2, &w2);
        prod2u3alg(&w1, &w2, &X);

        if ((nnu == 1) || (x[nu] > 0)) {
            x[nu] = (x[nu] - 1 + lnu) % lnu;
            int s = index_global(x[0], x[1], x[2], x[3]);
            loadSU3_dble<VOLUME>(s, lks.u[mu], u + 5);
            loadSU3_dble<VOLUME>(s, lks.u[nu], u + 4);
            get_link_mu_nu(lks, x, mu, nu, u + 6);

            su3dagxsu3dag(u + 2, u + 4, &w1);
            su3xsu3(u + 5, u + 6, &w2);
            prod2u3alg(&w1, &w2, &Y);
            add_assign_X(&X, &Y, 1);
            x[nu] = (x[nu] + 1) % lnu;
        }

        int iz = surface_to_lex(mu, x[0], x[1], x[2], x[3]);

        set_u3_alg_gpu<face>(iz, f, &X);

        if ((cvol > 0) && (x[nu] == lnu - 1)) {
            su3dagxsu3dag(u + 1, u + 0, &w1);
            su3xsu3(u + 2, u + 3, &w2);
            prod2u3alg(&w1, &w2, &Y);
            int iz = perp_plane_to_lex(mu, nu, x);
            set_u3_alg_gpu<cvol>(iz, f2, &Y);
        }
    }
}

ft_dble_t get_ftensor_gpu(void) {
    if (nalloc == 0) { alloc_fts(); }
    return ftd;
}

static void fill1(int n, links_dble_t ud) {
    int mus[] = { 0, 0, 0, 2, 3, 1 };
    int faces[] = { FACE0, FACE1, FACE2, FACE3 };
    int mu = mus[n];
    int fmu = faces[mu];

    double *snd_buf1 = (double *)mpi_HaloExc_sndbuffer_dir(EXCH_FTENSOR1_DBLE, n);
    double *snd_buf2 = (double *)mpi_HaloExc_sndbuffer_dir(EXCH_FTENSOR2_DBLE, n);

    if (fmu > 0) {
        switch (n) {
        case 0:
            fill_buffers<0, 0><<<(fmu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ud, snd_buf1, snd_buf2);
            break;
        case 1:
            fill_buffers<1, 0><<<(fmu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ud, snd_buf1, snd_buf2);
            break;
        case 2:
            fill_buffers<2, 0><<<(fmu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ud, snd_buf1, snd_buf2);
            break;
        case 3:
            fill_buffers<3, 0><<<(fmu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ud, snd_buf1, snd_buf2);
            break;
        case 4:
            fill_buffers<4, 0><<<(fmu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ud, snd_buf1, snd_buf2);
            break;
        case 5:
            fill_buffers<5, 0><<<(fmu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ud, snd_buf1, snd_buf2);
            break;
        }
    }
}

static void fill2(int n, links_dble_t ud) {
    constexpr int nus[] = { 1, 2, 3, 3, 1, 2 };
    constexpr int faces[] = { FACE0, FACE1, FACE2, FACE3 };

    int nu = nus[n];
    int fnu = faces[nu];
    double *snd_buf2 = (double *)mpi_HaloExc_sndbuffer_dir(EXCH_FTENSOR2_DBLE, n);

    if (fnu > 0) {
        switch (n) {
        case 0:
            fill_buffers<0, 1><<<(fnu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ud, snd_buf2, nullptr);
            break;
        case 1:
            fill_buffers<1, 1><<<(fnu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ud, snd_buf2, nullptr);
            break;
        case 2:
            fill_buffers<2, 1><<<(fnu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ud, snd_buf2, nullptr);
            break;
        case 3:
            fill_buffers<3, 1><<<(fnu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ud, snd_buf2, nullptr);
            break;
        case 4:
            fill_buffers<4, 1><<<(fnu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ud, snd_buf2, nullptr);
            break;
        case 5:
            fill_buffers<5, 1><<<(fnu + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(ud, snd_buf2, nullptr);
            break;
        }
        cudaDeviceSynchronize();
    }
}

static void ftensor_plane(int n, links_dble_t ud, u3_alg_field_dble *f, int tmin, int tmax) {
    int faces[] = { FACE0, FACE1, FACE2, FACE3 };
    int mus[] = { 0, 0, 0, 2, 3, 1 };
    int nus[] = { 1, 2, 3, 3, 1, 2 };

    int mu = mus[n];
    int nu = nus[n];

    if (faces[mu] > 0) {
        fill1(n, ud);
        fcom1(n);
    }

    build_fts_gpu<<<(VOLUME + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(n, tmin, tmax, ud, f);

    if (faces[mu] > 0) { mpi_HaloExc_wait_dir(EXCH_FTENSOR1_DBLE, n); }

    if (faces[nu] > 0) { fill2(n, ud); }
    error_check(cudaPeekAtLastError());

    if (faces[nu] > 0 || faces[mu] > 0) { fcom2(n, tmin, tmax, ftd.f[n]); }
    error_check(cudaPeekAtLastError());
}

ft_dble_t ftensor_gpu(void) {
    int bc = bc_type();
    int tmin = 0, tmax = L0 - 1;

    if ((cpr[0] == 0) && (bc != 3)) { tmin++; }
    if ((cpr[0] == NPROC0 - 1) && (bc == 0)) { tmax--; }

    if (nalloc == 0) { alloc_fts(); }
    if (query_flags_gpu(UDBUF_UP2DATE_GPU) != 1) { ucom_gpu(); }

    links_dble_t ud = get_links_dble_device();

    for (int n = 0; n < 6; n++) {
        ftensor_plane(n, ud, ftd.f[n], tmin, tmax);
    }

    set_flags_gpu(COMPUTED_FTS_GPU);

    return ftd;
}
