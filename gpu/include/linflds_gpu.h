/*******************************************************************************
*
* File linflds_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef LINFLDS_GPU_H
#define LINFLDS_GPU_H

void copy_spinor2device(spinor *s, spinor_field *r);
void copy_spinor2device_dble(spinor_dble *s, spinor_field_dble *r);
void copy_spinor2host(spinor_field *s, spinor *r);
void copy_spinor2host_dble(spinor_field_dble *s, spinor_dble *r);

void assign_sd2sap(spinor_field *s, spinor_field *r);
void assign_sap2sd(spinor_field *s, spinor_field *r);

void bnd_s2zero_gpu(spinor_field *s);
void bnd_sd2zero_gpu(spinor_field_dble *s);

#endif
