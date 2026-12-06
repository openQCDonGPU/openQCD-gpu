/*******************************************************************************
*
* File su3_linalg_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef SU3_LINALG_GPU_H
#define SU3_LINALG_GPU_H

#define _vector_mul_assign(r, c) \
    (r).c1.re *= (c);            \
    (r).c1.im *= (c);            \
    (r).c2.re *= (c);            \
    (r).c2.im *= (c);            \
    (r).c3.re *= (c);            \
    (r).c3.im *= (c)

#endif