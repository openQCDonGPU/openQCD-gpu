/*******************************************************************************
*
* File tcharge_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef TCHARGE_GPU_H
#define TCHARGE_GPU_H
ft_dble_t ftensor_gpu(void);
ft_dble_t get_ftensor_gpu(void);
void fcom2(int n, int tmin, int tmax, u3_alg_field_dble *ftn);
void fcom1(int n);

#endif
