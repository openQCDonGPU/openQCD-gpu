/*******************************************************************************
*
* File uflds_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef UFLDS_GPU_H
#define UFLDS_GPU_H
#include "data_gpu.h"
typedef struct {
    su3_field_dble *u[8];
} links_dble_t;

typedef struct {
    su3_field *u[8];
} links_t;

links_t get_links_device(void);
links_t get_links_device2(void);
links_dble_t get_links_dble_device(void);
links_dble_t get_links_dble_host(void);
void copy_udflds2device(void);
void ucom_gpu(void);
double plaq_sum_dble_gpu(int icom);
void copy_uflds2sap(void);

su3_field_dble *get_bstap_device(void);
void bstap_com_gpu(void);
void assign_ud2u_gpu(void);

#endif
