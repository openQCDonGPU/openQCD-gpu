/*******************************************************************************
*
* File sap_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef SAP_GPU_H
#define SAP_GPU_H
#include "uflds_gpu.h"
int set_sap_fields(ptset_t pt);
void sap_gpu(float mu, int isolv, int nmr, spinor_field *psi, spinor_field *rho);
void sap_com_gpu(int ic, spinor_field *psi, spinor_field *rho, links_t lks);

#endif
