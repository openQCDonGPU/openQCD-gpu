/*******************************************************************************
*
* File random_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef RANDOM_GPU_H
#define RANDOM_GPU_H
extern "C" {
#include "utils.h"
}

#include "data_gpu.h"
#define NDOUBLE 48
#define NRANLUX 2048

typedef struct {
    int pr, ir;
    stdlong_t state[14][4];
} rlx_state_t;

typedef struct {
    int *pr, *ir;
    stdlong_t *state;
} rlx_state_field;

typedef int (*int16_array)[16];
typedef double (*doubleN_array)[NDOUBLE];
void ranlxd_gpu(double *r, int n, int *is_all, double *rd_all, rlx_state_t *state);
void start_ranlux_gpu(int level, int seed);
rlx_state_field *get_state_d(void);
int *get_is_all(void);
double *get_rd_all(void);
void random_sd_gpu(int vol, int icom, spinor_field_dble *sd, double sigma);
void rlxd_init_gpu(int level, int seed, int seed_shift);
void random_slice_gpu(int x0, spinor_field_dble *sd, double sigma);

#endif
