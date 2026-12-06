/*******************************************************************************
*
* File Awhat_dble_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef AW_HAT_GPU_H
#define AW_HAT_GPU_H
#include "gpu.h"

int set_Awhat_dble_gpu(Aw_dble_t *Min, Aw_dble_t *Mout);
void Awhat_dble_gpu(complex_dble *vd, complex_dble *wd);
void Awhat_gpu(complex *vd, complex *wd);

#ifdef __cplusplus
extern "C" {
#endif
void set_awhat_skip_comm(int on);
extern int awhat_skip_comm_flag;
#ifdef __cplusplus
}

#endif
#endif
