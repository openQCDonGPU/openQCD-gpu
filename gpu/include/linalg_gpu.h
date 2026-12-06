/*******************************************************************************
*
* File linalg_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef LINALG_GPU_H
#define LINALG_GPU_H
#include "data_gpu.h"

__host__ void set_sd2zero_gpu(int vol, spinor_field_dble *r);
__host__ void set_s2zero_gpu(int vol, spinor_field *r);
__host__ float normalize_gpu(int vol, int icom, spinor_field *rho);
__host__ void scale_gpu(int vol, float alpha, spinor_field *rho);
__host__ void scale_dble_gpu(int vol, double alpha, spinor_field_dble *rho);
__host__ void mulc_spinor_add_gpu(int vol, spinor_field *s, spinor_field *r, complex z);
__host__ void mulc_spinor_add_dble_gpu(int vol, spinor_field_dble *s, spinor_field_dble *r, complex_dble z);
__host__ complex spinor_prod_gpu(int vol, int icom, spinor_field *r, spinor_field *s);
__host__ complex_dble spinor_prod_dble_gpu(int vol, int icom, spinor_field_dble *r, spinor_field_dble *s);
__host__ void init_linalg_gpu(void);
__host__ void project_gpu(int vol, int icom, spinor_field *s, spinor_field *r);
__host__ float norm_square_gpu(int vol, int icom, spinor_field *rho);
__host__ double norm_square_dble_gpu(int vol, int icom, spinor_field_dble *rho);
__host__ void assign_sd2s_gpu(int vol, spinor_field_dble *r, spinor_field *s);
__host__ void assign_s2sd_gpu(int vol, spinor_field *r, spinor_field_dble *s);
__host__ void assign_sd2sd_gpu(int vol, spinor_field_dble *r, spinor_field_dble *s);
__host__ void assign_s2s_gpu(int vol, spinor_field *s, spinor_field *r);
__host__ float unorm_gpu(int vol, int icom, spinor_field *__restrict__ s);
__host__ double unorm_dble_gpu(int vol, int icom, spinor_field_dble *s);
__host__ void diff_s2s_gpu(int vol, spinor_field *__restrict__ sd, spinor_field *__restrict__ rd);
__host__ double vnorm_square_dble_gpu(int n, int icom, complex_dble *v);
__host__ float vnorm_square_gpu(int n, int icom, complex *v);
__host__ void vscale_gpu(int n, float rn, complex *v);
__host__ void vscale_dble_gpu(int n, double rn, complex_dble *v);
__host__ complex_dble vprod_gpu(int n, int icom, complex *v1, complex *v2);
__host__ complex_dble vprod_dble_gpu(int n, int icom, complex_dble *v1, complex_dble *v2);
__host__ void mulc_vadd_gpu(int n, complex *v, complex *w, complex z);
__host__ void mulc_vadd_dble_gpu(int n, complex_dble *v, complex_dble *w, complex_dble z);
__host__ void diff_vd2vd_gpu(int vol, complex_dble *__restrict__ sd, complex_dble *__restrict__ rd);
__host__ void diff_sd2s_gpu(int vol, spinor_field_dble *__restrict__ sd, spinor_field_dble *__restrict__ rd,
                            spinor_field *__restrict__ r);
__host__ void add_s2s_gpu(int vol, spinor_field *__restrict__ sd, spinor_field *__restrict__ rd);
__host__ void add_s2sd_gpu(int vol, spinor_field *__restrict__ s, spinor_field_dble *__restrict__ rd);
__host__ void *linalg_dev_scalar_gpu(void);
__host__ void spinor_prod_gpu_dev(int vol, spinor_field *r, spinor_field *s, void *d_out);
__host__ void spinor_prod_dble_gpu_dev(int vol, spinor_field_dble *r, spinor_field_dble *s, void *d_out);
__host__ void mulc_spinor_add_gpu_dev(int vol, spinor_field *s, spinor_field *r, const void *d_z);
__host__ void mulc_spinor_add_dble_gpu_dev(int vol, spinor_field_dble *s, spinor_field_dble *r, const void *d_z);
__host__ void vprod_dble_gpu_dev(int n, complex_dble *v1, complex_dble *v2, void *d_out);
__host__ void vnorm_dble_gpu_dev(int n, complex_dble *v, void *d_out);
__host__ void vprod_gpu_dev(int n, complex *v1, complex *v2, void *d_out);
__host__ void vnorm_gpu_dev(int n, complex *v, void *d_out);
__host__ void vprojN_gpu(int vol, int nvec, long ld, const complex *X, const complex *x0, complex_dble *res);

#endif
