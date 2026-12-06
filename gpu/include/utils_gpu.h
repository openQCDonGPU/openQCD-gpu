/*******************************************************************************
*
* File utils_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef UTILS_GPU_H
#define UTILS_GPU_H
#include "data_gpu.h"

extern "C" {
#include "global.h"
#include "flags.h"
}
void alloc_wud_gpu(int n);
su3_dble **reserve_wud_gpu(int n);
int release_wud_gpu(void);
void alloc_wfd_gpu(int n);
su3_alg_dble **reserve_wfd_gpu(int n);
int release_wfd_gpu(void);
void alloc_ws_gpu(int n);
spinor_field **reserve_ws_gpu(int n);
int release_ws_gpu(void);
void alloc_wsd_gpu(int n);
void wsd_uses_ws_gpu(void);
spinor_field_dble **reserve_wsd_gpu(int n);
int release_wsd_gpu(void);
void alloc_wv_gpu(int n);
complex **reserve_wv_gpu(int n);
int release_wv_gpu(void);
void alloc_wvd_gpu(int n);
complex_dble **reserve_wvd_gpu(int n);
int release_wvd_gpu(void);
size_t wsp_msize_gpu(void);

void check_sap_dfl_parms_cpu_gpu(void);
void error_gpu(int test, int no, const char *name, const char *format, ...);
#endif
