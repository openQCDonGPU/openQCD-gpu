/*******************************************************************************
*
* File data_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef DATA_H
#define DATA_H
extern "C" {
#include "su3.h"
}

#ifdef SU3_EULER_COMPRESSION
typedef float su3_field;
typedef double su3_field_dble;
#define SU3_FIELD_SIZE 8
#elif defined(SU3_3RD_ROW_COMPRESSION)
typedef complex su3_field;
typedef complex_dble su3_field_dble;
#define SU3_FIELD_SIZE 6
#else
typedef complex su3_field;
typedef complex_dble su3_field_dble;
#define SU3_FIELD_SIZE 9
#endif

typedef double u3_alg_field_dble;

typedef float pauli_field; /*each field holds  36xVOLUME floats for the upper and  36xVOLUME floats for the lower pauli*/
typedef double pauli_field_dble; /*each field holds  36xVOLUME doubles for the upper and  36xVOLUME doubless for the lower pauli*/
typedef complex spinor_field; /*each field holds 12xVOLUME complex, the 4x3 Dirac/color components of a spinor */
typedef complex_dble spinor_field_dble; /* as above, with complex_dble */
typedef double su3_alg_field_dble;

typedef struct {
    su3_alg_field_dble *f[5];
} force_field_t;

typedef struct {
    u3_alg_field_dble *f[6];
} ft_dble_t;

typedef union {
    spinor s;
    weyl w[2];
} spin_t;

typedef union {
    spinor_dble s;
    weyl_dble w[2];
} spin_dble_t;

typedef struct {
    unsigned mask;
    int sites[9];
    unsigned char x0;
} blk_nbr_lut_entry;

#define DIR0 0x1
#define DIR1 0x2
#define DIR2 0x4
#define DIR3 0x8
#define DIR4 0x10
#define DIR5 0x20
#define DIR6 0x40
#define DIR7 0x80

#if defined(__CUDACC__) && (__CUDACC_VER_MAJOR__ >= 13)
#define oqcd_double4 double4_32a
#define make_oqcd_double4 make_double4_32a
#else
#define oqcd_double4 double4
#define make_oqcd_double4 make_double4
#endif

#endif
