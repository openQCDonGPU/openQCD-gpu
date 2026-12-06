/*******************************************************************************
*
* File dfl_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef DFL_H_GPU
#define DFL_H_GPU

#ifndef SU3_H
#include "su3.h"
#endif

#include "data_gpu.h"

void dfl_modes_gpu(int *ifail, int *status);
void dfl_subspace_gpu(spinor_field **mds);
void dfl_modes_set_stored_mds_gpu(spinor_field **md);

void dfl_vd2s_gpu(complex_dble *v, spinor_field *rho);
void dfl_s2vd_gpu(spinor_field *rho, complex_dble *v);

spinor_field **get_dfl_subspace_spinor_gpu();

/* LTL_GCR */
double ltl_gcr_gpu(double mu, complex_dble *eta, complex_dble *psi, int *ifail, int *status);

#endif
