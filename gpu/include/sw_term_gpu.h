/*******************************************************************************
*
* File sw_term_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef SW_TERM_GPU_H
#define SW_TERM_GPU_H
#include "data_gpu.h"
#include "utils.h"

int sw_term_gpu(ptset_t pt);

pauli_field_dble *swdfld_gpu(void);
pauli_field *swfld_gpu(void);
pauli_field *swfld_sap_gpu(void);
int assign_swd2sap_gpu(ptset_t set);
int assign_swd2sw_gpu(ptset_t set);
#endif
