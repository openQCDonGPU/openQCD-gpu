
/*******************************************************************************
*
* File force0_gpu.cu
*
* Copyright (C) 2005-2018, 2021, 2023 Martin Luescher, John Bulava
                2024 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Action of the double-precision gauge field and associated force.
*
*   void force0_gpu(double c)
*     Computes the force deriving from the gauge action, including the
*     prefactor 1/g0^2, multiplies the calculated force by c and assigns
*     the result to the GPU MD force field. It starts the required gauge-link
*     and boundary-staple exchanges before launching the temporal and spatial
*     force kernels.
*
*   qflt action0_gpu(int icom)
*     Computes the local GPU gauge action including 1/g0^2. It reduces the
*     local qflt result across MPI when icom is odd.
*
*   static __device__ double prod2su3alg_gpu(su3_dble *u, su3_dble *v, su3_alg_dble *X)
*     Forms the traceless anti-hermitian algebra component of the product of
*     u and v and returns its real trace contribution.
*
*   __device__ void get_one_bstap(int iface, int nu, int *x, su3_field_dble *buf, su3_dble *v)
*     Loads one boundary staple from the received face buffer for the local
*     coordinate x.
*
*   static __device__ __inline__ void set_staple0(int mu, int nu, int *x, links_dble_t lks, su3_field_dble *bstap, su3_dble *vd)
*   static __device__ __inline__ void set_staple1(int mu, int nu, int *x, links_dble_t lks, su3_field_dble *bstap, su3_dble *vd)
*   static __device__ __inline__ void set_staple2(int mu, int nu, int *x, links_dble_t lks, su3_field_dble *bstap, su3_dble *vd)
*   static __device__ __inline__ void set_staple3(int mu, int nu, int *x, links_dble_t lks, su3_field_dble *bstap, su3_dble *vd)
*     Form the four oriented rectangle staples from local links or, at an MPI
*     process boundary, load the required staple from bstap.
*
*   force0_temp_gpu() and force0_spat_gpu()
*     Are GPU kernel families for temporal and spatial plaquette planes. They
*     add plaquette and rectangle force contributions with the configured
*     boundary coefficients to the device force field.
*
*   wloops(), action0_part(), sumup_qflt(), and init_qflt()
*     Form the plaquette and rectangle action terms, reduce each kernel block
*     in qflt arithmetic, and initialize or finish the device reduction.
*
* The quadruple-precision types qflt is defined in su3.h. See doc/qsum.pdf
* for further explanations.
*
* See the notes doc/gauge_action.pdf for the definition of the gauge action
* and a description of the computation of the force deriving from it. The
* molecular-dynamics (MD) force field is the one returned by the program
* mdflds() (see mdflds/mdflds.c).
*
* On the links in the local lattice where the static link variables reside,
* the programs plaq_frc() and force0() set the force field to zero.
*
* The programs in this module assume that the simulation parameters have
* been entered to the parameter data base and that the geometry arrays are
* set. They perform global operations and are assumed to be called by the
* OpenMP master thread on all MPI processes simultaneously.
*
*******************************************************************************/

#define FORCE0_C

#include <stdlib.h>
#include <stdio.h>
#include <math.h>

#include "data_gpu.h"
#include "su3_func_gpu.cuh"
#include "access_gpu.cuh"
#include "utils.h"
#include "lattice.h"
#include "uflds.h"
#include "mdflds.h"
#include "forces.h"
#include "gpu.h"
#include "utils_gpu.h"

#include "gpu_geometry.cuh"
#include "forces_gpu.h"
#include "qflt_gpu.hu"
#include "cub/block/block_reduce.cuh"
#include "global.h"
#include "nthread_gpu.h"
extern "C" {
#include "flags.h"
#include "flags_gpu.h"
}

#define N0 (NPROC0 * L0)

static __device__ double prod2su3alg_gpu(su3_dble *u, su3_dble *v, su3_alg_dble *X) {
    double tr;
    su3_vector_dble psi, chi;

    psi.c1 = (*v).c11;
    psi.c2 = (*v).c21;
    psi.c3 = (*v).c31;
    su3xsu3vec(u, &psi, &chi);
    tr = chi.c1.re;
    (*X).c1 = chi.c1.im;
    (*X).c2 = chi.c1.im;
    (*X).c3 = -chi.c2.re;
    (*X).c4 = chi.c2.im;
    (*X).c5 = -chi.c3.re;
    (*X).c6 = chi.c3.im;

    psi.c1 = (*v).c12;
    psi.c2 = (*v).c22;
    psi.c3 = (*v).c32;
    su3xsu3vec(u, &psi, &chi);
    tr += chi.c2.re;
    (*X).c3 += chi.c1.re;
    (*X).c4 += chi.c1.im;
    (*X).c1 -= chi.c2.im;
    (*X).c7 = -chi.c3.re;
    (*X).c8 = chi.c3.im;

    psi.c1 = (*v).c13;
    psi.c2 = (*v).c23;
    psi.c3 = (*v).c33;
    su3xsu3vec(u, &psi, &chi);
    tr += chi.c3.re;
    (*X).c5 += chi.c1.re;
    (*X).c6 += chi.c1.im;
    (*X).c7 += chi.c2.re;
    (*X).c8 += chi.c2.im;
    (*X).c2 -= chi.c3.im;

    (*X).c1 *= (1.0 / 3.0);
    (*X).c2 *= (1.0 / 3.0);
    (*X).c3 *= 0.5;
    (*X).c4 *= 0.5;
    (*X).c5 *= 0.5;
    (*X).c6 *= 0.5;
    (*X).c7 *= 0.5;
    (*X).c8 *= 0.5;

    return tr;
}

/*
  ^
  |         3
  nu   2  [   ]  1
  |         0
     --mu-->
*/

__device__ void get_one_bstap(int iface, int nu, int *x, su3_field_dble *buf, su3_dble *v) {
    int ff[] = { FACE0, FACE1, FACE2, FACE3 };

    for (int i = 0; i < iface; i++) {
        buf += 3 * ff[i / 2] * sizeof(su3_dble) / sizeof(su3_field_dble);
    }
    buf += (nu - ((iface / 2) < nu)) * ff[iface / 2] * sizeof(su3_dble) / sizeof(su3_field_dble);
    int ix = surface_to_lex(iface / 2, x[0], x[1], x[2], x[3]);
    switch (iface / 2) {
    case 0:
        loadSU3_dble<FACE0>(ix, buf, v);
        break;
    case 1:
        loadSU3_dble<FACE1>(ix, buf, v);
        break;
    case 2:
        loadSU3_dble<FACE2>(ix, buf, v);
        break;
    case 3:
        loadSU3_dble<FACE3>(ix, buf, v);
        break;
    default:
        break;
    }
}

static __device__ __inline__ void set_staple0(int mu, int nu, int *x, links_dble_t lks, su3_field_dble *bstap, su3_dble *vd) {
    su3_dble wd[4] ALIGNED16;
    constexpr int NP[] = { NPROC0, NPROC1, NPROC2, NPROC3 };

    if ((x[nu] != 0) || (NP[nu] == 1)) {
        load_staple_back(x, mu, nu, lks, wd);
        su3dagxsu3(wd, wd + 1, wd + 3);
        su3xsu3(wd + 3, wd + 2, vd);
    } else {
        get_one_bstap(2 * nu, mu, x, bstap, vd);
    }
}

static __device__ __inline__ void set_staple1(int mu, int nu, int *x, links_dble_t lks, su3_field_dble *bstap, su3_dble *vd) {
    su3_dble wd[4] ALIGNED16;
    constexpr int LL[] = { L0, L1, L2, L3 };
    constexpr int NP[] = { NPROC0, NPROC1, NPROC2, NPROC3 };

    if ((x[mu] != LL[mu] - 1) || (NP[mu] == 1)) {
        x[mu] = (x[mu] + 1) % LL[mu];
        load_staple(x, nu, mu, lks, wd);
        x[mu] = (x[mu] - 1 + LL[mu]) % LL[mu];
        su3xsu3(wd, wd + 1, wd + 3);
        su3xsu3dag(wd + 3, wd + 2, vd);
    } else {
        get_one_bstap(2 * mu + 1, nu, x, bstap, vd);
    }
}

static __device__ __inline__ void set_staple2(int mu, int nu, int *x, links_dble_t lks, su3_field_dble *bstap, su3_dble *vd) {
    su3_dble wd[4] ALIGNED16;
    constexpr int NP[] = { NPROC0, NPROC1, NPROC2, NPROC3 };

    if ((x[mu] != 0) || (NP[mu] == 1)) {
        load_staple_back(x, nu, mu, lks, wd);

        su3dagxsu3(wd, wd + 1, wd + 3);
        su3xsu3(wd + 3, wd + 2, vd);
    } else {
        get_one_bstap(2 * mu, nu, x, bstap, vd);
    }
}

static __device__ __inline__ void set_staple3(int mu, int nu, int *x, links_dble_t lks, su3_field_dble *bstap, su3_dble *vd) {
    su3_dble wd[4] ALIGNED16;
    constexpr int LL[] = { L0, L1, L2, L3 };
    constexpr int NP[] = { NPROC0, NPROC1, NPROC2, NPROC3 };

    if ((x[nu] != LL[nu] - 1) || (NP[nu] == 1)) {
        x[nu] = (x[nu] + 1) % LL[nu];
        load_staple(x, mu, nu, lks, wd);
        x[nu] = (x[nu] - 1 + LL[nu]) % LL[nu];

        su3xsu3(wd, wd + 1, wd + 3);
        su3xsu3dag(wd + 3, wd + 2, vd);
    } else {
        get_one_bstap(2 * nu + 1, mu, x, bstap, vd);
    }
}
#if 0

static void plaq_frc_part(int ofs_pt, int vol) {
    int bc, n, ix, t, ip[4];
    double r;
    su3_alg_dble X ALIGNED16;
    su3_dble wd[2] ALIGNED16;

    bc = bc_type();

    for (ix = ofs_pt; ix < (ofs_pt + vol); ix++) {
        t = global_time(ix);

        if ((t < (N0 - 1)) || (bc != 0)) {
            for (n = 0; n < 3; n++) {
                plaq_uidx(n, ix, ip);

                su3xsu3dag(udb + ip[1], udb + ip[3], wd);
                su3dagxsu3(udb + ip[2], udb + ip[0], wd + 1);

                if ((t < (N0 - 1)) || (bc == 3)) {
                    prod2su3alg_gpu(wd, wd + 1, &X);
                    _su3_alg_add_assign(*(fdb + ip[1]), X);
                }

                prod2su3alg_gpu(wd + 1, wd, &X);
                _su3_alg_sub_assign(*(fdb + ip[3]), X);

                su3xsu3dag(wd, udb + ip[2], wd + 1);
                prod2su3alg_gpu(udb + ip[0], wd + 1, &X);
                _su3_alg_add_assign(*(fdb + ip[0]), X);

                if ((t > 0) || (bc != 1)) { _su3_alg_sub_assign(*(fdb + ip[2]), X); }
            }
        }

        if ((t > 0) || (bc != 1)) {
            r = 1.0;

            if (((t == 0) && (bc != 3)) || ((t == (N0 - 1)) && (bc == 0))) { r = 0.5; }

            for (n = 3; n < 6; n++) {
                plaq_uidx(n, ix, ip);

                su3xsu3dag(udb + ip[1], udb + ip[3], wd);
                su3dagxsu3(udb + ip[2], udb + ip[0], wd + 1);
                prod2su3alg_gpu_gpu_gpu_gpu_gpu_gpu_gpu(wd, wd + 1, &X);
                _su3_alg_mul_add_assign(*(fdb + ip[1]), r, X);
                prod2su3alg_gpu_gpu_gpu_gpu_gpu_gpu_gpu(wd + 1, wd, &X);
                _su3_alg_mul_sub_assign(*(fdb + ip[3]), r, X);

                su3xsu3dag(wd, udb + ip[2], wd + 1);
                prod2su3alg_gpu_gpu_gpu_gpu_gpu_gpu_gpu(udb + ip[0], wd + 1, &X);
                _su3_alg_mul_add_assign(*(fdb + ip[0]), r, X);
                _su3_alg_mul_sub_assign(*(fdb + ip[2]), r, X);
            }
        }
    }
}

void plaq_frc_gpu(void) {
    int k, isb, ofs_pt, vol;
    mdflds_t *mdfs;
    force_t *frc;

    if (query_flags_gpu(UDBUF_UP2DATE_GPU) != 1) { ucom_gpu(); }

    links_dble_t lks = get_links_dble_device();
    frc = get_force_field();

    set_uidx();
    udb = udfld();
    mdfs = mdflds();
    fdb = (*mdfs).frc;
    set_frc2zero();

#pragma omp parallel private(k, isb, ofs_pt, vol)
    {
        k = omp_get_thread_num();

        for (isb = 0; isb < 16; isb++) {
            ofs_pt = k * (VOLUME_TRD / 2) + sbofs[isb] / 2;
            vol = sbvol[isb] / 2;

#pragma omp barrier
            plaq_frc_part(ofs_pt, vol);
            plaq_frc_part(ofs_pt + (VOLUME / 2), vol);
        }
    }

    add_bnd_frc();
}
#endif
static __global__ void force0_temp_gpu(int n, int ofs_pt, int time_off, links_dble_t lks, su3_field_dble *bstap, frc_t frc,
                                       double c, double c0, double c1, double cG0, double cG1, int bc) {
    int ix, t, x[4];
    double r0, r1;
    su3_alg_dble X ALIGNED16;
    su3_dble wd[3] ALIGNED16, u[4] ALIGNED16;
    su3_dble vd[1] ALIGNED16;
    constexpr int d1[6] = { 0, 0, 0, 2, 3, 1 };
    constexpr int d2[6] = { 1, 2, 3, 3, 1, 2 };
    int mu = d1[n];
    int nu = d2[n];

    for (ix = blockDim.x * blockIdx.x + threadIdx.x; ix < (VOLUME / 2); ix += gridDim.x * blockDim.x) {
        index_4d_to_lex_eo_to_4d<L0, L1, L2, L3>(ix + ofs_pt, x[0], x[1], x[2], x[3]);
        t = x[0] + time_off;

        if ((t < (N0 - 1)) || (bc != 0)) {
            r0 = c * c0;
            r1 = c * c1;

            if ((t == 0) && (bc == 1)) {
                r0 *= cG0;
            } else if ((t == (N0 - 1)) && (bc != 3)) {
                r0 *= cG1;
            }

            load_plaq(x, n, lks, u);

            su3xsu3dag(u + 1, u + 3, wd);
            su3dagxsu3(u + 2, u + 0, wd + 1);

            if ((t < (N0 - 1)) || (bc == 3)) {
                prod2su3alg_gpu(wd, wd + 1, &X);
                add_frc_gpu(x, n, 1, r0, frc, X);
            }

            prod2su3alg_gpu(wd + 1, wd, &X);
            add_frc_gpu(x, n, 3, -r0, frc, X);

            su3xsu3dag(wd, u + 2, wd + 1);
            prod2su3alg_gpu(u + 0, wd + 1, &X);
            add_frc_gpu(x, n, 0, r0, frc, X);

            if ((t > 0) || (bc != 1)) { add_frc_gpu(x, n, 2, -r0, frc, X); }

            if (c0 != 1.0) {
                if ((t == 0) && (bc == 1)) {
                    su3xsu3(wd + 1, u + 0, wd + 2);
                    su3xsu3(u + 0, wd + 2, wd + 2);

                    prod2su3alg_gpu(wd + 1, wd + 2, &X);
                    add_frc_gpu(x, n, 1, r1, frc, X);

                    prod2su3alg_gpu(wd + 2, wd + 1, &X);
                    add_frc_gpu(x, n, 0, r1, frc, X);

                    su3dagxsu3(u + 2, wd + 2, wd + 2);

                    prod2su3alg_gpu(wd + 2, wd, &X);
                    add_frc_gpu(x, n, 3, -r1, frc, X);
                }

                if ((t == (N0 - 1)) && (bc != 3)) {
                    su3xsu3(wd + 1, u + 0, wd + 2);
                    su3xsu3(u + 0, wd + 2, wd + 2);

                    prod2su3alg_gpu(wd + 2, wd + 1, &X);

                    add_frc_gpu(x, n, 0, r1, frc, X);
                    add_frc_gpu(x, n, 2, -r1, frc, X);

                    su3dagxsu3(u + 2, wd + 2, wd + 2);

                    prod2su3alg_gpu(wd + 2, wd, &X);
                    add_frc_gpu(x, n, 3, -r1, frc, X);
                }

                set_staple0(mu, nu, x, lks, bstap, vd);

                if ((t < (N0 - 1)) || (bc == 3)) {
                    prod2su3alg_gpu(wd + 1, vd, &X);
                    add_frc_gpu(x, n, 1, r1, frc, X);
                }

                if ((t > 0) || (bc != 1)) {
                    prod2su3alg_gpu(vd, wd + 1, &X);
                    add_frc_gpu(x, n, 2, -r1, frc, X);
                }

                su3dagxsu3(u + 2, vd, wd + 1);
                prod2su3alg_gpu(wd + 1, wd, &X);
                add_frc_gpu(x, n, 3, -r1, frc, X);

                set_staple1(mu, nu, x, lks, bstap, vd);

                if ((t < (N0 - 2)) || ((t == (N0 - 2)) && (bc != 0)) || (bc == 3)) {
                    su3xsu3dag(u + 3, vd, wd + 1);
                    su3xsu3dag(wd + 1, u + 0, wd + 2);
                    prod2su3alg_gpu(u + 2, wd + 2, &X);
                    add_frc_gpu(x, n, 0, -r1, frc, X);

                    if ((t > 0) || (bc != 1)) { add_frc_gpu(x, n, 2, r1, frc, X); }

                    prod2su3alg_gpu(wd + 2, u + 2, &X);
                    add_frc_gpu(x, n, 3, r1, frc, X);
                }
                set_staple2(mu, nu, x, lks, bstap, vd);

                if ((t > 0) || (bc == 3)) {
                    su3xsu3dag(wd, vd, wd + 1);
                    prod2su3alg_gpu(u + 0, wd + 1, &X);
                    add_frc_gpu(x, n, 0, r1, frc, X);

                    if ((t < (N0 - 1)) || (bc == 3)) {
                        prod2su3alg_gpu(wd + 1, u + 0, &X);
                        add_frc_gpu(x, n, 1, r1, frc, X);
                    }

                    su3dagxsu3(vd, u + 0, wd + 1);
                    prod2su3alg_gpu(wd + 1, wd, &X);
                    add_frc_gpu(x, n, 3, -r1, frc, X);
                }
                set_staple3(mu, nu, x, lks, bstap, vd);

                su3xsu3dag(u + 1, vd, wd);
                su3xsu3dag(wd, u + 2, wd + 1);
                prod2su3alg_gpu(u + 0, wd + 1, &X);
                add_frc_gpu(x, n, 0, r1, frc, X);

                if ((t > 0) || (bc != 1)) { add_frc_gpu(x, n, 2, -r1, frc, X); }

                if ((t < (N0 - 1)) || (bc == 3)) {
                    prod2su3alg_gpu(wd + 1, u + 0, &X);
                    add_frc_gpu(x, n, 1, r1, frc, X);
                }
            }
        }
    }
}
static __global__ void force0_spat_gpu(int n, int ofs_pt, int time_off, links_dble_t lks, su3_field_dble *bstap, frc_t frc,
                                       double c, double c0, double c1, double cG0, double cG1, int bc) {
    int ix, t, x[4];
    double r0, r1;
    su3_alg_dble X ALIGNED16;
    su3_dble wd[3] ALIGNED16, u[4] ALIGNED16;
    su3_dble vd[1] ALIGNED16;
    constexpr int d1[6] = { 0, 0, 0, 2, 3, 1 };
    constexpr int d2[6] = { 1, 2, 3, 3, 1, 2 };
    int mu = d1[n];
    int nu = d2[n];

    for (ix = blockDim.x * blockIdx.x + threadIdx.x; ix < (VOLUME / 2); ix += gridDim.x * blockDim.x) {
        index_4d_to_lex_eo_to_4d<L0, L1, L2, L3>(ix + ofs_pt, x[0], x[1], x[2], x[3]);
        t = x[0] + time_off;

        if ((t > 0) || (bc != 1)) {
            r0 = c * c0;
            r1 = c * c1;

            if ((t == 0) && (bc != 3)) {
                r0 *= (0.5 * cG0);
                r1 *= (0.5 * cG0);
            } else if ((t == (N0 - 1)) && (bc == 0)) {
                r0 *= (0.5 * cG1);
                r1 *= (0.5 * cG1);
            }

            load_plaq(x, n, lks, u);

            su3xsu3dag(u + 1, u + 3, wd);
            su3dagxsu3(u + 2, u + 0, wd + 1);
            prod2su3alg_gpu(wd, wd + 1, &X);

            add_frc_gpu(x, n, 1, r0, frc, X);

            prod2su3alg_gpu(wd + 1, wd, &X);
            add_frc_gpu(x, n, 3, -r0, frc, X);

            su3xsu3dag(wd, u + 2, wd + 1);
            prod2su3alg_gpu(u + 0, wd + 1, &X);
            add_frc_gpu(x, n, 0, r0, frc, X);

            add_frc_gpu(x, n, 2, -r0, frc, X);

            if (c0 != 1.0) {
                set_staple0(mu, nu, x, lks, bstap, vd);

                prod2su3alg_gpu(wd + 1, vd, &X);
                add_frc_gpu(x, n, 1, r1, frc, X);

                prod2su3alg_gpu(vd, wd + 1, &X);
                add_frc_gpu(x, n, 2, -r1, frc, X);

                su3dagxsu3(u + 2, vd, wd + 1);
                prod2su3alg_gpu(wd + 1, wd, &X);
                add_frc_gpu(x, n, 3, -r1, frc, X);

                set_staple1(mu, nu, x, lks, bstap, vd);

                su3xsu3dag(u + 3, vd, wd + 1);
                su3xsu3dag(wd + 1, u + 0, wd + 2);
                prod2su3alg_gpu(u + 2, wd + 2, &X);
                add_frc_gpu(x, n, 0, -r1, frc, X);

                add_frc_gpu(x, n, 2, r1, frc, X);

                prod2su3alg_gpu(wd + 2, u + 2, &X);
                add_frc_gpu(x, n, 3, r1, frc, X);

                set_staple2(mu, nu, x, lks, bstap, vd);

                su3xsu3dag(wd, vd, wd + 1);
                prod2su3alg_gpu(u + 0, wd + 1, &X);
                add_frc_gpu(x, n, 0, r1, frc, X);

                prod2su3alg_gpu(wd + 1, u + 0, &X);
                add_frc_gpu(x, n, 1, r1, frc, X);

                su3dagxsu3(vd, u + 0, wd + 1);
                prod2su3alg_gpu(wd + 1, wd, &X);
                add_frc_gpu(x, n, 3, -r1, frc, X);

                set_staple3(mu, nu, x, lks, bstap, vd);

                su3xsu3dag(u + 1, vd, wd);
                su3xsu3dag(wd, u + 2, wd + 1);
                prod2su3alg_gpu(u + 0, wd + 1, &X);
                add_frc_gpu(x, n, 0, r1, frc, X);

                add_frc_gpu(x, n, 2, -r1, frc, X);

                prod2su3alg_gpu(wd + 1, u + 0, &X);
                add_frc_gpu(x, n, 1, r1, frc, X);
            }
        }
    }
}

void force0_gpu(double c) {
    lat_parms_t lat = lat_parms();
    bc_parms_t bcp = bc_parms();
    su3_field_dble *hdb;

    if (query_flags_gpu(UDBUF_UP2DATE_GPU) != 1) { ucom_gpu(); }

    links_dble_t lks = get_links_dble_device();
    frc_t frc = get_force_field();

    set_frc2zero_gpu();

    lat = lat_parms();

    if (lat.c0 == 1.0) {
        hdb = nullptr;
    } else {
        bstap_com_gpu();
        hdb = get_bstap_device();
    }

    for (int n = 0; n < 3; n++) {
        force0_temp_gpu<<<(VOLUME / 2 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(
            n, 0, cpr[0] * L0, lks, hdb, frc, c * lat.beta / 6, lat.c0, lat.c1, bcp.cG[0], bcp.cG[1], bcp.type);
        force0_temp_gpu<<<(VOLUME / 2 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(
            n, VOLUME / 2, cpr[0] * L0, lks, hdb, frc, c * lat.beta / 6, lat.c0, lat.c1, bcp.cG[0], bcp.cG[1], bcp.type);
    }
    for (int n = 3; n < 6; n++) {
        force0_spat_gpu<<<(VOLUME / 2 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(
            n, 0, cpr[0] * L0, lks, hdb, frc, c * lat.beta / 6, lat.c0, lat.c1, bcp.cG[0], bcp.cG[1], bcp.type);
        force0_spat_gpu<<<(VOLUME / 2 + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(
            n, VOLUME / 2, cpr[0] * L0, lks, hdb, frc, c * lat.beta / 6, lat.c0, lat.c1, bcp.cG[0], bcp.cG[1], bcp.type);
    }

    /* 
    add_bnd_frc();
*/

    add_bnd_frc_gpu();
}

template <int bc, int wstap>
__device__ __forceinline__ void wloops(int n, int x[4], int t, links_dble_t lks, su3_field_dble *bstap, double *trU) {
    su3_dble wd[2] ALIGNED16;
    su3_dble vd ALIGNED16;
    su3_dble u1 ALIGNED16, u3 ALIGNED16;

    trU[0] = 0.0;
    trU[1] = 0.0;
    trU[2] = 0.0;
    trU[3] = 0.0;

    {
        su3_dble u[4] ALIGNED16;
        load_plaq(x, n, lks, u);
        u1 = u[1];
        u3 = u[3];

        if ((n >= 3) || (t < (N0 - 1)) || (bc != 0)) {
            su3dagxsu3(u + 2, u + 0, wd);
            su3xsu3dag(u + 1, u + 3, wd + 1);
            cm3x3_retr(wd, wd + 1, trU);
            trU[0] = 3.0 - trU[0];
        }
    }

    if (wstap) {
        constexpr int d1[6] = { 0, 0, 0, 2, 3, 1 };
        constexpr int d2[6] = { 1, 2, 3, 3, 1, 2 };
        int mu = d1[n];
        int nu = d2[n];
        if ((n < 3) && (((t == 0) && (bc == 1)) || ((t == (N0 - 1)) && ((bc == 1) || (bc == 2))))) {
            su3xsu3(wd, wd + 1, wd + 1);
            cm3x3_retr(wd + 1, wd + 1, trU + 3);
            trU[3] = 3.0 - trU[3];
        }

        if ((n >= 3) || (t < (N0 - 1)) || (bc != 0)) {
            set_staple3(mu, nu, x, lks, bstap, &vd);
            su3xsu3dag(&u1, &vd, wd + 1);
            cm3x3_retr(wd, wd + 1, trU + 1);
            trU[1] = 3.0 - trU[1];
        }

        if ((n >= 3) || (t < (N0 - 2)) || ((t == (N0 - 2)) && (bc != 0)) || (bc == 3)) {
            set_staple1(mu, nu, x, lks, bstap, &vd);

            su3xsu3dag(&vd, &u3, wd + 1);
            cm3x3_retr(wd, wd + 1, trU + 2);
            trU[2] = 3.0 - trU[2];
        }
    }
}

struct sum_qflt {
    __host__ __device__ __forceinline__ qflt operator()(const qflt &a, const qflt &b) const {
        qflt c;
        add_qflt_gpu(a.q, b.q, c.q);
        return c;
    }
};

template <int bc, int wrect>
__global__ void action0_part(int vol, int tshift, double cG0, double cG1, double c0, double c1, links_dble_t lks,
                             su3_field_dble *stap, qflt *res) {
    int t, n;
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int x[4];
    double act1;
    double r0, r1, trU[4];
    qflt act0;

    typedef cub::BlockReduce<qflt, NTHREAD_GPU> BlockReduceQflt;
    __shared__ typename BlockReduceQflt::TempStorage tmp_storage;

    act0.q[0] = 0.0;
    act0.q[1] = 0.0;

    for (; ix < vol; ix += gridDim.x * blockDim.x) {
        index_lex_to_4d<L1, L2, L3>(ix, x[0], x[1], x[2], x[3]);

        t = x[0] + tshift;

        act1 = 0.0;

        if ((t < (N0 - 1)) || (bc != 0)) {
            r0 = c0;

            if ((t == 0) && (bc == 1)) {
                r0 *= cG0;
            } else if ((t == (N0 - 1)) && (bc != 3)) {
                r0 *= cG1;
            }

            for (n = 0; n < 3; n++) {
                wloops<bc, wrect>(n, x, t, lks, stap, trU);
                act1 += (r0 * trU[0] + c1 * (trU[1] + trU[2] + 0.5 * trU[3]));
            }
        }

        if ((t > 0) || (bc != 1)) {
            r0 = c0;
            r1 = c1;

            if ((t == 0) && (bc != 3)) {
                r0 *= (0.5 * cG0);
                r1 *= (0.5 * cG0);
            } else if ((t == (N0 - 1)) && (bc == 0)) {
                r0 *= (0.5 * cG1);
                r1 *= (0.5 * cG1);
            }

            for (n = 3; n < 6; n++) {
                wloops<bc, wrect>(n, x, t, lks, stap, trU);

                act1 += (r0 * trU[0] + r1 * (trU[1] + trU[2]));
            }
        }

        acc_qflt_gpu(act1, act0.q);
    }
    __syncthreads();
    qflt p = BlockReduceQflt(tmp_storage).Reduce(act0, sum_qflt());

    if (threadIdx.x == 0) { res[blockIdx.x] = p; }
}

__global__ static void sumup_qflt(int n, qflt *v) {
    int ix = threadIdx.x;
    qflt act0;
    typedef cub::BlockReduce<qflt, NTHREAD_GPU> BlockReduceQflt;
    __shared__ typename BlockReduceQflt::TempStorage tmp_storage;

    if (blockIdx.x > 0) { return; }

    act0.q[0] = act0.q[1] = 0.0;

    for (; ix < n; ix += blockDim.x) {
        add_qflt_gpu(act0.q, v[ix].q, act0.q);
    }
    __syncthreads();
    qflt p = BlockReduceQflt(tmp_storage).Reduce(act0, sum_qflt());

    if (threadIdx.x == 0) { v[0] = p; }
}

__global__ static void init_qflt(int n, qflt *v) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    for (; ix < n; ix += blockDim.x * gridDim.x) {
        v[ix].q[0] = v[ix].q[1] = 0.0;
    }
}

qflt action0_gpu(int icom) {
    double *qact[1];
    qflt *result, act0;
    lat_parms_t lat;
    bc_parms_t bcp = bc_parms();
    links_dble_t lks = get_links_dble_device();
    double c0;

    cudaError_t err;
    su3_field_dble *stap = nullptr;

    ucom_gpu();

    lat = lat_parms();
    c0 = lat.c0;

    if (c0 != 1.0) { stap = get_bstap_device(); }

    int nblock = (VOLUME + NTHREAD_GPU - 1) / (NTHREAD_GPU);
    if (nblock == 0) { nblock = 1; }
    err = cudaMalloc(&result, sizeof(qflt) * nblock);
    error_check(err);

    init_qflt<<<1, NTHREAD_GPU>>>(nblock, result);

    act0.q[0] = 0.0;
    act0.q[1] = 0.0;

    switch (bcp.type) {
    case 0:
        if (c0 == 1.0) {
            action0_part<0, 0>
                <<<nblock, NTHREAD_GPU>>>(VOLUME, cpr[0] * L0, bcp.cG[0], bcp.cG[1], lat.c0, lat.c1, lks, stap, result);
        } else {
            action0_part<0, 1>
                <<<nblock, NTHREAD_GPU>>>(VOLUME, cpr[0] * L0, bcp.cG[0], bcp.cG[1], lat.c0, lat.c1, lks, stap, result);
        }
        break;
    case 1:
        if (c0 == 1.0) {
            action0_part<1, 0>
                <<<nblock, NTHREAD_GPU>>>(VOLUME, cpr[0] * L0, bcp.cG[0], bcp.cG[1], lat.c0, lat.c1, lks, stap, result);
        } else {
            action0_part<1, 1>
                <<<nblock, NTHREAD_GPU>>>(VOLUME, cpr[0] * L0, bcp.cG[0], bcp.cG[1], lat.c0, lat.c1, lks, stap, result);
        }
        break;
    case 2:
        if (c0 == 1.0) {
            action0_part<2, 0>
                <<<nblock, NTHREAD_GPU>>>(VOLUME, cpr[0] * L0, bcp.cG[0], bcp.cG[1], lat.c0, lat.c1, lks, stap, result);
        } else {
            action0_part<2, 1>
                <<<nblock, NTHREAD_GPU>>>(VOLUME, cpr[0] * L0, bcp.cG[0], bcp.cG[1], lat.c0, lat.c1, lks, stap, result);
        }
        break;
    case 3:
        if (c0 == 1.0) {
            action0_part<3, 0>
                <<<nblock, NTHREAD_GPU>>>(VOLUME, cpr[0] * L0, bcp.cG[0], bcp.cG[1], lat.c0, lat.c1, lks, stap, result);
        } else {
            action0_part<3, 1>
                <<<nblock, NTHREAD_GPU>>>(VOLUME, cpr[0] * L0, bcp.cG[0], bcp.cG[1], lat.c0, lat.c1, lks, stap, result);
        }
        break;
    default:
        error_gpu(1, 1, "force0_gpu", "Unknown bc");
    }

    cudaDeviceSynchronize();

    err = cudaMemcpy(&act0, result, sizeof(qflt), cudaMemcpyDeviceToHost);
    error_check(err);
    sumup_qflt<<<1, NTHREAD_GPU>>>(nblock, result);

    err = cudaMemcpy(&act0, result, sizeof(qflt), cudaMemcpyDeviceToHost);
    error_check(err);

    if ((NPROC > 1) && (icom & 0x1)) {
        qact[0] = act0.q;
        global_qsum(1, qact, qact);
    }

    scl_qflt(lat.beta / 3.0, act0.q);

    return act0;
}
