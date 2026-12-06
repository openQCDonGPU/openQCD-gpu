/*******************************************************************************
*
* File little_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef LITTLE_H_GPU
#define LITTLE_H_GPU

#ifndef SU3_H
#include "su3.h"
#endif

#ifndef BLOCK_H
#include "block.h"
#endif
#include "little.h"
#include "data_gpu.h"

/* AW_DBLE_C */
void Aweeinv_dble_gpu(complex_dble *v, complex_dble *w);
void Awooinv_dble_gpu(complex_dble *v, complex_dble *w);
void Awoe_dble_gpu(complex_dble *v, complex_dble *w);
void Aweo_dble_gpu(complex_dble *v, complex_dble *w);

/* AW_OPS_C */
extern Aw_t Awop_gpu(void);
Aw_dble_t Awop_dble_gpu(void);
extern Aw_dble_t Awophat_dble_gpu(void);
extern Aw_t Awophat_gpu(void);
void set_Aw_gpu(double mu);
int set_Awhat_gpu(double mu);

/* AW_BLK_C */
#if ((defined AW_BLK_C) || (defined AW_OPS_C_GPU))
void set_Awblk_gpu(double mu);
int update_Awblk_gpu(double mu);
#endif
complex_dble *get_P_S_mat_gpu();

/* AW_HOP_C */
#if ((defined AW_HOP_C_GPU) || (defined AW_OPS_C_GPU))
void set_Awhop_gpu(void);
#endif
/* LTL_MODES_C */
int set_ltl_modes_gpu(void);
complex_dble *ltl_matrix_gpu(void);

void Aw_hop_bulk_gpu(int dir, complex_dble **Aw, spinor_field **sl);
void Aw_hop_send_gpu(int dir, spinor_field **mds);
void Aw_hop_rcv_gpu(int dir, complex_dble **Aw, spinor_field **mds);

/* LTL_MODES_C */
void dfl_Lvd_gpu(complex_dble *vd);
void dfl_LRvd_gpu(complex_dble *vd, complex_dble *wd);
void dfl_RLvd_gpu(complex_dble *vd, complex_dble *wd);
void dfl_Lv_gpu(complex *v);

#endif
