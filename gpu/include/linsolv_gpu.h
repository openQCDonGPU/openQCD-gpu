/*******************************************************************************
*
* File linsolv_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef LINSOLV_GPU_H
#define LINSOLV_GPU_H
#include "data_gpu.h"
double fgcr_gpu(int vol, int icom, void (*Dop)(spinor_field_dble *s, spinor_field_dble *r),
                void (*Mop)(int k, spinor_field *eta, spinor_field *psi, spinor_field *chi), spinor_field **ws,
                spinor_field_dble **wsd, int nkv, int nmx, int istop, double res, spinor_field_dble *eta,
                spinor_field_dble *psi, int *status);

double cgne_gpu(int vol, void (*Dop)(spinor_field *s, spinor_field *r),
                void (*Dop_dble)(spinor_field_dble *s, spinor_field_dble *r), spinor_field **ws, spinor_field_dble **wsd,
                int nmx, int istop, double res, spinor_field_dble *eta, spinor_field_dble *psi, int *status);
double tmcg_gpu(int nmx, int istop, double res, double mu, spinor_field_dble *eta, spinor_field_dble *psi, int *ifail,
                int *status);

double fgcr4vd_gpu(int vol, void (*Dop)(complex_dble *v, complex_dble *w),
                   void (*Mop)(complex_dble *v, complex_dble *w, complex_dble *z), complex_dble **wvd, int nkv, int nmx,
                   double res, complex_dble *eta, complex_dble *psi, int *status);

float gcr4v_gpu(int vol, void (*Dop)(complex *v, complex *w), complex **wv, int nmx, float res, complex *eta, complex *psi,
                int *status);

double dfl_sap_gcr_gpu(int nkv, int nmx, int istop, double res, double mu, spinor_field_dble *eta, spinor_field_dble *psi,
                       int *ifail, int *status);

double sap_gcr_gpu(int nkv, int nmx, int istop, double res, double mu, spinor_field_dble *eta, spinor_field_dble *psi,
                   int *ifail, int *status);
#endif
