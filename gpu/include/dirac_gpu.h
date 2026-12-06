/*******************************************************************************
*
* File dirac_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef DIRAC_GPU_H
#define DIRAC_GPU_H
#include "data_gpu.h"
#include "uflds_gpu.h"

#define NSAP0 (L0 / SAPBS0)
#define NSAP1 (L1 / SAPBS1)
#define NSAP2 (L2 / SAPBS2)
#define NSAP3 (L3 / SAPBS3)

__host__ void Dw_gpu(float mu, spinor_field *s, spinor_field *r);
__host__ void Dw_dble_gpu(double mu, spinor_field_dble *s, spinor_field_dble *r);
__host__ void Dw_gpu(float mu, spinor_field *s, spinor_field *r);
__host__ void Dw_send(spinor_field *s, links_t lks);
__host__ void Dw_rcv(spinor_field *r, links_t lks);
__host__ void Dw_rcv_dble(spinor_field_dble *r, links_dble_t u);
__host__ void Dw_send_dble(spinor_field_dble *s, links_dble_t u);
__host__ void Dw_dble_gpu(double mu, spinor_field_dble *s, spinor_field_dble *r);
__host__ void Dw_blk_gpu(float mu, spinor_field *s, spinor_field *r);
__host__ void Dw_blk_dble_gpu(double mu, spinor_field_dble *s, spinor_field_dble *r);

double sap_gcr_gpu(int nkv, int nmx, int istop, double res, double mu, spinor_field_dble *eta, spinor_field_dble *psi,
                   int *ifail, int *status);
#endif
