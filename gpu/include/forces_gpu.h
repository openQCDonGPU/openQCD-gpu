/*******************************************************************************
*
* File forces_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Public interface of the GPU force modules (force0_gpu, xtensor, fcom_gpu)
*
* Device functions (__device__):
*
*   __device__ __forceinline__ void sum_bnd_frc(int mu, int nu, int *x, su3_alg_field_dble *buf, double c, double *Y)
*     Accumulates the boundary force contribution at site x for the (mu,nu)
*     plane, scaled by c, into the local array Y.
*
*   void add_frc_gpu(int x[4], int n, int i, double c, frc_t frc, su3_alg_dble X)
*     Adds c*X to component i of direction n of the device force field frc at
*     site x.
*
*******************************************************************************/

#ifndef FORCES_GPU_H
#define FORCES_GPU_H
#include "data_gpu.h"
#include "gpu_geometry.cuh"
#include "global.h"
typedef struct {
    su3_alg_field_dble *f[5];
} frc_t;

qflt action0_gpu(int icom);
void force0_gpu(double c);
void set_frc2zero_gpu();
frc_t get_force_field();

__device__ __forceinline__ void sum_bnd_frc(int mu, int nu, int *x, su3_alg_field_dble *buf, double c, double *Y) {
    int ff[] = { FACE0, FACE1, FACE2, FACE3 };

    for (int i = 0; i < mu; i++) {
        buf += 3 * ff[i] * sizeof(su3_alg_dble) / sizeof(*buf);
    }
    buf += (nu - (mu < nu)) * ff[mu] * sizeof(su3_alg_dble) / sizeof(*buf);
    int ix = surface_to_lex(mu, x[0], x[1], x[2], x[3]);

    for (int k = 0; k < 8; k++) {
        buf[ix + k * ff[mu]] += c * Y[k];
    }
}

__device__ __forceinline__ void add_frc_gpu(int x[4], int n, int i, double c, frc_t frc, su3_alg_dble X) {
    constexpr int d1[6] = { 0, 0, 0, 2, 3, 1 };
    constexpr int d2[6] = { 1, 2, 3, 3, 1, 2 };
    constexpr int LL[] = { L0, L1, L2, L3 };
    constexpr int NP[] = { NPROC0, NPROC1, NPROC2, NPROC3 };
    int mu = d1[n];
    int nu = d2[n];
    double *Y = &(X.c1);
    if (i == 0) {
        int s = index_global(x[0], x[1], x[2], x[3]);
        for (int k = 0; k < 8; k++) {
            frc.f[mu][s + k * VOLUME] += c * Y[k];
        }
    } else if (i == 2) {
        int s = index_global(x[0], x[1], x[2], x[3]);

        for (int k = 0; k < 8; k++) {
            frc.f[nu][s + k * VOLUME] += c * Y[k];
        }
    } else if (i == 1) {
        if ((x[mu] != LL[mu] - 1) || (NP[mu] == 1)) {
            x[mu] = (x[mu] + 1) % LL[mu];
            if (x[mu] != 0 || (NP[mu] == 1)) {
                int s = index_global(x[0], x[1], x[2], x[3]);
                for (int k = 0; k < 8; k++) {
                    frc.f[nu][s + k * VOLUME] += c * Y[k];
                }
            }
            x[mu] = (x[mu] - 1 + LL[mu]) % LL[mu];
        } else {
            sum_bnd_frc(mu, nu, x, frc.f[4], c, Y);
        }

    } else if (i == 3) {
        if ((x[nu] != LL[nu] - 1) || (NP[nu] == 1)) {
            x[nu] = (x[nu] + 1) % LL[nu];
            if (x[nu] != 0 || NP[nu] == 1) {
                int s = index_global(x[0], x[1], x[2], x[3]);
                for (int k = 0; k < 8; k++) {
                    frc.f[mu][s + k * VOLUME] += c * Y[k];
                }
            }
            x[nu] = (x[nu] - 1 + LL[nu]) % LL[nu];
        } else {
            sum_bnd_frc(nu, mu, x, frc.f[4], c, Y);
        }
    }
}

typedef struct {
    u3_alg_field_dble *x[6];
} xtensor_t;

void add_bnd_frc_gpu();

#endif
