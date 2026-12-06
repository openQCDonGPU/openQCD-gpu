
/*******************************************************************************
*
* File vfields_gpu.h
*
* Copyright (C) 2011 Martin Luescher
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef VFLDS_GPU_H
#define VFLDS_GPU_H

#ifndef SU3_H
#include "su3.h"
#endif

#define dfl_eo_vec(lvs, ll, leo) ((leo) == 0 ? lvs[ll] : lvs[ll] + DFLVOLUME / 2 * Ns_GPU)

/* VCOM_C */
/*extern void cpv_int_bnd(complex *v);
extern void cpv_ext_bnd(complex *v);*/
// extern void co4_to_idx3_dfl(int mu, int *ix, int x0, int x1, int x2, int x3);
void dfl_start_vcom_dble_gpu(int eo, complex_dble *vgpu);
void dfl_start_vcom_gpu(int eo, complex *vgpu);
complex_dble *dfl_wait_vcom_dble_gpu(void);
complex *dfl_wait_vcom_gpu(void);

/* VDCOM_C */
/*extern void cpvd_int_bnd(complex_dble *vd);
extern void cpvd_ext_bnd(complex_dble *vd);*/

/* VFLDS_C */
extern complex **vflds_gpu(void);
extern complex_dble **vdflds_gpu(void);

void copy_vflds2host(int nf, complex *v_from_gpu, complex **v_to);
void copy_vflds2device(int nf, complex **v_from, complex *v_to_gpu);
void copy_vdflds2host(int nf, complex_dble *v_from_gpu, complex_dble **v_to);
void copy_vdflds2device(int nf, complex_dble **v_from, complex_dble *v_to_gpu);

/* VINIT_C */
extern void set_v2zero_gpu(int n, complex *v);
extern void set_vd2zero_gpu(int n, complex_dble *vd);
/*extern void random_v(int n,complex *v,float sigma);
extern void random_vd(int n,complex_dble *vd,double sigma);
*/
extern void assign_v2v_gpu(int n, complex *v, complex *w);
extern void assign_v2vd_gpu(int n, complex *v, complex_dble *wd);
extern void assign_vd2v_gpu(int n, complex_dble *vd, complex *w);
extern void assign_vd2vd_gpu(int n, complex_dble *vd, complex_dble *wd);

extern void add_vd2vd_gpu(int n, complex_dble *v, complex_dble *wd);
/*extern void diff_vd2v(int n,complex_dble *vd,complex_dble *wd,complex *w);*/

#endif
