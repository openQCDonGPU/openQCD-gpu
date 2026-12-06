/*******************************************************************************
*
* File linalg_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
* void init_linalg_gpu(void)
*       Initializes The linear algebra module
*
* __host__ complex_dble spinor_prod_dble_gpu(int vol, int icom, spinor_field_dble *r, spinor_field_dble *s)
*       Returns to CPU the scalar product of the fields s and r.
*
* __host__ complex spinor_prod_gpu(int vol, int icom, spinor_field *r, spinor_field *s)
*       Returns to CPU the scalar product of the fields s and r.
*
* __host__ void mulc_spinor_add_gpu(int vol, spinor_field *s, spinor_field *r, complex z)
*       Replaces the field s by s+z*r.
*
* __host__ void mulc_spinor_add_dble_gpu(int vol, spinor_field_dble *s, spinor_field_dble *r, complex_dble z)
*       Replaces the field s by s+z*r.
*
* __host__ void scale_gpu(int vol, float alpha, spinor_field *rho)
*       Replaces the spinor_field v by alpha*v.
*
* __host__ void scale_dble_gpu(int vol, double alpha, spinor_field_dble *rho)
*       Replaces the spinor_field_dble v by alpha*v.
*
* __host__ float normalize_gpu(int vol, int icom, spinor_field *s)
*       Replaces the field s by s/||s|| and returns to CPU the 2-norm ||s||. The
*       division is omitted if the norm vanishes and an error occurs if
*       icom!=0 (if icom=0 it is up to the calling program to check that
*       the norm was non-zero).
*
* __host__ double norm_square_dble_gpu(int vol, int icom, spinor_field_dble *rho)
*       Returns to CPU the square of the 2-norm of the field rho.
*
* __host__ float norm_square_gpu(int vol, int icom, spinor_field *rho)
*       Returns to CPU the square of the 2-norm of the field rho.
*
* static __global__ void s2zero(int vol, spinor_field *r)
*       Kernel, sets the first vol elements of the spinor field r to zero
*
* static __global__ void sd2zero(int vol, spinor_field_dble *__restrict__ r)
*       Kernel, sets the first vol elements of the spinor field r to zero
*
* __host__ void set_sd2zero_gpu(int vol, spinor_field_dble *__restrict__ r)
*       Sets the first vol elements of the spinor field r to zero
*
* __host__ void set_s2zero_gpu(int vol, spinor_field *__restrict__ r)
*       Sets the first vol elements of the spinor field r to zero
*
* template <typename T1, typename T2> static __global__ void as2s(int vol, T1 *__restrict__ r, T2 *__restrict__ s)
*       Template Kernel, assigns the field r of type T1 to the field s of type T2
*
* __host__ void assign_sd2s_gpu(int vol, spinor_field_dble *r, spinor_field *s)
*       Assigns the spinor_field_dble r to the spinor_field s
*
* __host__ void assign_s2sd_gpu(int vol, spinor_field *r, spinor_field_dble *s)
*       Assigns the spinor_field r to the spinor_field_dble s
*
* __host__ void assign_s2s_gpu(int vol, spinor_field *s, spinor_field *r)
*       Assigns the spinor_field r to the spinor_field_dble s
*
* __host__ void assign_sd2sd_gpu(int vol, spinor_field_dble *r, spinor_field_dble *s)
*       Assigns the spinor_field_dble r to the spinor_field_dble s
*
* template <typename T1, typename T2>  __global__ static void add_s2s_gpu_kernel(int vol, T1 *__restrict__ s, T2 *__restrict__ rd) {
*       Kernel, adds the spinor_field s of Type T1 to the spinor_field rd of type T2
*
* void add_s2sd_gpu(int vol, spinor_field *__restrict__ s, spinor_field_dble *__restrict__ rd)
*       Adds the spinor_field s to the spinor_field_dble field rd.
*
* void add_s2s_gpu(int vol, spinor_field *__restrict__ s, spinor_field *__restrict__ r)
*       Adds the spinor_field s to the spinor_field r.
*
* __global__ static void diff_s2s_gpu_kernel(int vol, spinor_field *__restrict__ s, spinor_field *__restrict__ r)
*       Kernel, assigns the difference s-r of the spinor_field s and r to r.
*
* void diff_s2s_gpu(int vol, spinor_field *__restrict__ s, spinor_field *__restrict__ r)
*       Assigns the difference s-r of the spinor_field s and r to r.
*
* static void __global__ diff_sd2s_gpu_kernel(int vol, spinor_field_dble *__restrict__ sd, spinor_field_dble *__restrict__ rd,
*                                            spinor_field *__restrict__ r)
*       Kernel, assigns the difference sd-rd of the spinor_field_dble sd and rd to spinor_field r.
*
* __host__ void diff_sd2s_gpu(int vol, spinor_field_dble *__restrict__ sd, spinor_field_dble *__restrict__ rd,
*       Assigns the difference sd-rd of the spinor_field_dble sd and rd to spinor_field r.
*
* __host__ float vnorm_square_gpu(int n, int icom, complex *v)
*      Returns to CPU the square of the norm of the complex vector v.
*
* __host__ double vnorm_square_dble_gpu(int n, int icom, complex_dble *v)
*      Returns to CPU the square of the norm of the complex_dble vector v.
*
* __host__ void project_gpu(int vol, int icom, spinor_field *s, spinor_field *r)
*      Replaces the spinor_field s by s-(r,s)*r.
*
* __host__ void vscale_gpu(int n, float rn, complex * v)
*      Replaces the complex vector v by rn*v
*
* __host__ void vscale_dble_gpu(int n, double rn, complex_dble * v)
*      Replaces the complex_dble vector v by rn*v
*
* __host__ complex_dble vprod_gpu(int n, int icom, complex * v1, complex * v2)
*       Returns to CPU the scalar product of the complex-vectors v and w.
*
* __host__ complex_dble vprod_dble_gpu(int n, int icom, complex_dble * v1, complex_dble * v2)
*      Returns to CPU the scalar product of the complex-vectors v and w.
*
* __host__ void mulc_vadd_gpu(int n, complex *__restrict__ v, complex *__restrict__ w, complex z)
*       Replaces the complex-vector v by v+z*w.
*
* __host__ void mulc_vadd_dble_gpu(int n, complex_dble *__restrict__ v, complex_dble *__restrict__ w, complex_dble z)
*        Replaces the complex_dble-vector v by v+z*w.
*
* static __global__ void diff_vd2vd_gpu_kernel(int vol, complex_dble *__restrict__ sd, complex_dble *__restrict__ rd)
*       Kernel, assigns the difference sd-rd of the complex_dble sd and rd to complex_dble rd (rd = sd- rd).
*
*__host__ void diff_vd2vd_gpu(int vol, complex_dble *__restrict__ sd, complex_dble *__restrict__ rd)
*       Assigns the difference sd-rd of the complex_dble sd and rd to complex_dble rd (rd = sd- rd).
*
* __host__ void spinor_prod_gpu_dev(int vol, spinor_field *r, spinor_field *s, void *d_out)
* __host__ void spinor_prod_dble_gpu_dev(int vol, spinor_field_dble *r, spinor_field_dble *s, void *d_out)
*       (r,s) written to the device scalar d_out (cuComplex / cuDoubleComplex).
*       For a squared 2-norm call with r==s and read the real part.
*
* __host__ void mulc_spinor_add_gpu_dev(int vol, spinor_field *s, spinor_field *r, const void *d_z)
* __host__ void mulc_spinor_add_dble_gpu_dev(int vol, spinor_field_dble *s, spinor_field_dble *r, const void *d_z)
*       s += (*d_z)*r, with the scalar (*d_z) read from device memory.
*
* __host__ void *linalg_dev_scalar_gpu(void)
*       Returns a persistent 16-byte device scratch scalar owned by this module
*       (convenient for chaining a single reduction into a single axpy).
*
*******************************************************************************/

#include "cublas_v2.h"
#include <cuda_runtime.h>
extern "C" {
#include "utils.h"
#include "global.h"
}
#include "gpu.h"
#include "linalg_gpu.h"
#include "access_gpu.cuh"
#include "nthread_gpu.h"
#include "utils_gpu.h"
#include <cub/block/block_reduce.cuh>

static cublasHandle_t handle; /* CUBLAS_POINTER_MODE_HOST */
static cublasHandle_t handle_dev; /* CUBLAS_POINTER_MODE_DEVICE */
static int init = 0;

static void *d_scal = nullptr;

void init_linalg_gpu(void) {
    cublasStatus_t stat;
    cudaError_t err;

    /* host pointer mode. */
    stat = cublasCreate(&handle);
    cublas_check(stat);
    stat = cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
    cublas_check(stat);

    /* Device-scalar handle. */
    stat = cublasCreate(&handle_dev);
    cublas_check(stat);
    stat = cublasSetPointerMode(handle_dev, CUBLAS_POINTER_MODE_DEVICE);
    cublas_check(stat);

    err = cudaMalloc(&d_scal, 2 * sizeof(double));
    error_check(err);

    init = 1;
}

void *linalg_dev_scalar_gpu(void) {
    if (init == 0) { init_linalg_gpu(); }
    return d_scal;
}

static __global__ void neg_cuComplex_kernel(cuComplex *z) {
    z->x = -z->x;
    z->y = -z->y;
}

/* static __global__ void neg_cuDoubleComplex_kernel(cuDoubleComplex *z) {
    z->x = -z->x;
    z->y = -z->y;
}
    */

__host__ complex_dble spinor_prod_dble_gpu(int vol, int icom, spinor_field_dble *r, spinor_field_dble *s) {
    cublasStatus_t stat;
    cuDoubleComplex c;
    complex_dble y;

    if (init == 0) { init_linalg_gpu(); }

    stat = cublasZdotc(handle, 12 * vol, (cuDoubleComplex *)r, 1, (cuDoubleComplex *)s, 1, &c);
    cublas_check(stat);

    if ((icom & 0x1) && (NPROC > 1)) { global_dsum((double *)(&c), 2); }
    y.re = c.x;
    y.im = c.y;
    return y;
}

__host__ complex spinor_prod_gpu(int vol, int icom, spinor_field *r, spinor_field *s) {
    cublasStatus_t stat;
    cuComplex c;
    complex y;

    if (init == 0) { init_linalg_gpu(); }

    stat = cublasCdotc(handle, 12 * vol, (cuComplex *)r, 1, (cuComplex *)s, 1, &c);
    cublas_check(stat);

    if ((icom & 0x1) && (NPROC > 1)) { global_fsum((float *)(&c), 2); }
    y.re = c.x;
    y.im = c.y;
    return y;
}

__host__ void spinor_prod_dble_gpu_dev(int vol, spinor_field_dble *r, spinor_field_dble *s, void *d_out) {
    cublasStatus_t stat;
    if (init == 0) { init_linalg_gpu(); }
    stat = cublasZdotc(handle_dev, 12 * vol, (cuDoubleComplex *)r, 1, (cuDoubleComplex *)s, 1, (cuDoubleComplex *)d_out);
    cublas_check(stat);
}

__host__ void spinor_prod_gpu_dev(int vol, spinor_field *r, spinor_field *s, void *d_out) {
    cublasStatus_t stat;
    if (init == 0) { init_linalg_gpu(); }
    stat = cublasCdotc(handle_dev, 12 * vol, (cuComplex *)r, 1, (cuComplex *)s, 1, (cuComplex *)d_out);
    cublas_check(stat);
}

__host__ void mulc_spinor_add_gpu(int vol, spinor_field *s, spinor_field *r, complex z) {
    cublasStatus_t stat;

    if (init == 0) { init_linalg_gpu(); }
    stat = cublasCaxpy(handle, 12 * vol, (cuComplex *)&z, (cuComplex *)r, 1, (cuComplex *)s, 1);
    cublas_check(stat);
}

__host__ void mulc_spinor_add_dble_gpu(int vol, spinor_field_dble *s, spinor_field_dble *r, complex_dble z) {
    cublasStatus_t stat;

    if (init == 0) { init_linalg_gpu(); }
    stat = cublasZaxpy(handle, 12 * vol, (cuDoubleComplex *)&z, (cuDoubleComplex *)r, 1, (cuDoubleComplex *)s, 1);
    cublas_check(stat);
}

__host__ void mulc_spinor_add_gpu_dev(int vol, spinor_field *s, spinor_field *r, const void *d_z) {
    cublasStatus_t stat;
    if (init == 0) { init_linalg_gpu(); }
    stat = cublasCaxpy(handle_dev, 12 * vol, (const cuComplex *)d_z, (cuComplex *)r, 1, (cuComplex *)s, 1);
    cublas_check(stat);
}

__host__ void mulc_spinor_add_dble_gpu_dev(int vol, spinor_field_dble *s, spinor_field_dble *r, const void *d_z) {
    cublasStatus_t stat;
    if (init == 0) { init_linalg_gpu(); }
    stat = cublasZaxpy(handle_dev, 12 * vol, (const cuDoubleComplex *)d_z, (cuDoubleComplex *)r, 1, (cuDoubleComplex *)s, 1);
    cublas_check(stat);
}

__host__ void scale_gpu(int vol, float alpha, spinor_field *rho) {
    cublasStatus_t stat;

    if (init == 0) { init_linalg_gpu(); }
    stat = cublasSscal(handle, vol * 24, &alpha, (float *)rho, 1);
    cublas_check(stat);
}

__host__ void scale_dble_gpu(int vol, double alpha, spinor_field_dble *rho) {
    cublasStatus_t stat;

    if (init == 0) { init_linalg_gpu(); }

    stat = cublasDscal(handle, vol * 24, &alpha, (double *)rho, 1);
    cublas_check(stat);
}

__host__ float normalize_gpu(int vol, int icom, spinor_field *rho) {
    float rn;
    cublasStatus_t stat;

    if (init == 0) { init_linalg_gpu(); }

    stat = cublasScnrm2(handle, 12 * vol, (cuComplex *)rho, 1, &rn);
    cublas_check(stat);

    if ((icom & 0x1) && (NPROC > 1)) {
        rn = rn * rn;
        global_fsum((float *)(&rn), 1);
        rn = sqrt(rn);
    }

    if (rn != 0.0f) {
        scale_gpu(vol, 1.0 / rn, rho);
    } else {
        error_loc(1, 1, "normalize [salg.c]", "Vector has vanishing norm");
    }

    return rn;
}

__host__ double norm_square_dble_gpu(int vol, int icom, spinor_field_dble *rho) {
    double rn;
    cublasStatus_t stat;

    if (init == 0) { init_linalg_gpu(); }

    stat = cublasDznrm2(handle, 12 * vol, (cuDoubleComplex *)rho, 1, &rn);
    cublas_check(stat);
    rn = rn * rn;

    if ((icom & 0x1) && (NPROC > 1)) { global_dsum(&rn, 1); }
    return rn;
}

float norm_square_gpu(int vol, int icom, spinor_field *rho) {
    float rn;
    cublasStatus_t stat;

    if (init == 0) { init_linalg_gpu(); }

    stat = cublasScnrm2(handle, 12 * vol, (cuComplex *)rho, 1, &rn);
    cublas_check(stat);
    rn = rn * rn;

    if ((icom & 0x1) && (NPROC > 1)) { global_fsum(&rn, 1); }

    return rn;
}

static __global__ void s2zero(int vol, spinor_field *r) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    spinor s0 = { { { 0.0, 0.0 } } };

    if (ix >= vol) { return; }

    setSpinor(ix, r, &s0);
}

static __global__ void sd2zero(int vol, spinor_field_dble *__restrict__ r) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    if (ix >= vol) { return; }

    for (int i = 0; i < 12; i++) {
        r[ix + i * VOLUME].re = 0.0;
        r[ix + i * VOLUME].im = 0.0;
    }
}

__host__ void set_sd2zero_gpu(int vol, spinor_field_dble *__restrict__ r) {
    sd2zero<<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, r);
}

__host__ void set_s2zero_gpu(int vol, spinor_field *__restrict__ r) {
    s2zero<<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, r);
}

template <typename T1, typename T2> static __global__ void as2s(int vol, T1 *__restrict__ r, T2 *__restrict__ s) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    if (ix >= vol) { return; }

#pragma unroll
    for (int k = 0; k < 12; k++) {
        s[ix + k * VOLUME].re = r[ix + k * VOLUME].re;
        s[ix + k * VOLUME].im = r[ix + k * VOLUME].im;
    }
}

__host__ void assign_sd2s_gpu(int vol, spinor_field_dble *r, spinor_field *s) {
    as2s<spinor_field_dble, spinor_field><<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, r, s);
}

__host__ void assign_s2sd_gpu(int vol, spinor_field *r, spinor_field_dble *s) {
    as2s<spinor_field, spinor_field_dble><<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, r, s);
}

__host__ void assign_s2s_gpu(int vol, spinor_field *s, spinor_field *r) {
    cudaMemcpy(r, s, vol * sizeof(spinor), cudaMemcpyDeviceToDevice);
}

__host__ void assign_sd2sd_gpu(int vol, spinor_field_dble *s, spinor_field_dble *r) {
    cudaMemcpy(r, s, VOLUME * sizeof(spinor_dble), cudaMemcpyDeviceToDevice);
}

template <typename T1, typename T2> __global__ static void add_s2s_gpu_kernel(int vol, T1 *__restrict__ s, T2 *__restrict__ r) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    if (ix >= vol) { return; }

#pragma unroll
    for (int i = 0; i < 12; i++) {
        r[i * VOLUME + ix].re = s[i * VOLUME + ix].re + r[i * VOLUME + ix].re;
        r[i * VOLUME + ix].im = s[i * VOLUME + ix].im + r[i * VOLUME + ix].im;
    }
}

__host__ void add_s2sd_gpu(int vol, spinor_field *__restrict__ s, spinor_field_dble *__restrict__ rd) {
    add_s2s_gpu_kernel<spinor_field, spinor_field_dble><<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, s, rd);
}

__host__ void add_s2s_gpu(int vol, spinor_field *__restrict__ sd, spinor_field *__restrict__ rd) {
    add_s2s_gpu_kernel<spinor_field, spinor_field><<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, sd, rd);
}

__global__ static void diff_s2s_gpu_kernel(int vol, spinor_field *__restrict__ s, spinor_field *__restrict__ r) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    if (ix >= vol) { return; }

#pragma unroll
    for (int i = 0; i < 12; i++) {
        r[i * VOLUME + ix].re = s[i * VOLUME + ix].re - r[i * VOLUME + ix].re;
        r[i * VOLUME + ix].im = s[i * VOLUME + ix].im - r[i * VOLUME + ix].im;
    }
}

__host__ void diff_s2s_gpu(int vol, spinor_field *__restrict__ s, spinor_field *__restrict__ r) {
    diff_s2s_gpu_kernel<<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, s, r);
}

static void __global__ diff_sd2s_gpu_kernel(int vol, spinor_field_dble *__restrict__ sd, spinor_field_dble *__restrict__ rd,
                                            spinor_field *__restrict__ r) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;

    if (ix >= vol) { return; }

#pragma unroll
    for (int i = 0; i < 12; i++) {
        r[i * VOLUME + ix].re = sd[i * VOLUME + ix].re - rd[i * VOLUME + ix].re;
        r[i * VOLUME + ix].im = sd[i * VOLUME + ix].im - rd[i * VOLUME + ix].im;
    }
}

__host__ void diff_sd2s_gpu(int vol, spinor_field_dble *__restrict__ sd, spinor_field_dble *__restrict__ rd,
                            spinor_field *__restrict__ r) {
    diff_sd2s_gpu_kernel<<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, sd, rd, r);
}

__host__ float vnorm_square_gpu(int n, int icom, complex *v) {
    cublasStatus_t stat;
    float rn;

    if (init == 0) { init_linalg_gpu(); }

    stat = cublasScnrm2(handle, n, (cuComplex *)v, 1, &rn);

    cublas_check(stat);

    rn = rn * rn;
    if ((icom & 0x1) && (NPROC > 1)) { global_fsum(&rn, 1); }
    return rn;
}

__host__ double vnorm_square_dble_gpu(int n, int icom, complex_dble *v) {
    cublasStatus_t stat;
    double rn;

    if (init == 0) { init_linalg_gpu(); }

    stat = cublasDznrm2(handle, n, (cuDoubleComplex *)v, 1, &rn);

    cublas_check(stat);

    rn = rn * rn;
    if ((icom & 0x1) && (NPROC > 1)) { global_dsum(&rn, 1); }
    return rn;
}

__host__ void project_gpu(int vol, int icom, spinor_field *s, spinor_field *r) {
    cublasStatus_t stat;
    cuComplex *z = (cuComplex *)d_scal;

    if (init == 0) {
        init_linalg_gpu();
        z = (cuComplex *)d_scal;
    }

    /* z = (r,s) on the device. */
    stat = cublasCdotc(handle_dev, 12 * vol, (cuComplex *)r, 1, (cuComplex *)s, 1, z);
    cublas_check(stat);

    if ((icom & 0x1) && (NPROC > 1)) {
        cuComplex hz;
        cudaError_t err = cudaMemcpy(&hz, z, sizeof(cuComplex), cudaMemcpyDeviceToHost);
        error_check(err);
        global_fsum((float *)(&hz), 2);
        hz.x = -hz.x;
        hz.y = -hz.y;
        err = cudaMemcpy(z, &hz, sizeof(cuComplex), cudaMemcpyHostToDevice);
        error_check(err);
    } else {
        neg_cuComplex_kernel<<<1, 1>>>(z);
    }

    /* s += z * r, from device memory. */
    stat = cublasCaxpy(handle_dev, 12 * vol, z, (cuComplex *)r, 1, (cuComplex *)s, 1);
    cublas_check(stat);
}

__host__ void vscale_gpu(int n, float rn, complex *v) {
    cublasStatus_t stat;
    if (init == 0) { init_linalg_gpu(); }
    stat = cublasCsscal(handle, n, &rn, (cuComplex *)v, 1);
    cublas_check(stat);
}

__host__ void vscale_dble_gpu(int n, double rn, complex_dble *v) {
    cublasStatus_t stat;
    if (init == 0) { init_linalg_gpu(); }

    stat = cublasZdscal(handle, n, &rn, (cuDoubleComplex *)v, 1);
    cublas_check(stat);
}

__host__ complex_dble vprod_gpu(int n, int icom, complex *v1, complex *v2) {
    cublasStatus_t stat;
    cuComplex rnt;

    complex_dble rn_ret;

    if (init == 0) { init_linalg_gpu(); }

    stat = cublasCdotc(handle, n, (cuComplex *)v1, 1, (cuComplex *)v2, 1, &rnt);
    cublas_check(stat);

    rn_ret.re = rnt.x;
    rn_ret.im = rnt.y;

    if ((icom & 0x1) && (NPROC > 1)) { global_dsum((double *)(&rn_ret), 2); }

    return rn_ret;
}

__host__ complex_dble vprod_dble_gpu(int n, int icom, complex_dble *v1, complex_dble *v2) {
    cublasStatus_t stat;
    cuDoubleComplex rnt;

    complex_dble rn;

    if (init == 0) { init_linalg_gpu(); }

    stat = cublasZdotc(handle, n, (cuDoubleComplex *)v1, 1, (cuDoubleComplex *)v2, 1, &rnt);
    cublas_check(stat);

    rn.re = rnt.x;
    rn.im = rnt.y;

    if ((icom & 0x1) && (NPROC > 1)) { global_dsum((double *)(&rn), 2); }
    return rn;
}

__host__ void vprod_dble_gpu_dev(int n, complex_dble *v1, complex_dble *v2, void *d_out) {
    cublasStatus_t stat;
    if (init == 0) { init_linalg_gpu(); }
    stat = cublasZdotc(handle_dev, n, (cuDoubleComplex *)v1, 1, (cuDoubleComplex *)v2, 1, (cuDoubleComplex *)d_out);
    cublas_check(stat);
}

__host__ void vnorm_dble_gpu_dev(int n, complex_dble *v, void *d_out) {
    cublasStatus_t stat;
    if (init == 0) { init_linalg_gpu(); }
    stat = cublasDznrm2(handle_dev, n, (cuDoubleComplex *)v, 1, (double *)d_out);
    cublas_check(stat);
}

__host__ void vprod_gpu_dev(int n, complex *v1, complex *v2, void *d_out) {
    cublasStatus_t stat;
    if (init == 0) { init_linalg_gpu(); }
    stat = cublasCdotc(handle_dev, n, (cuComplex *)v1, 1, (cuComplex *)v2, 1, (cuComplex *)d_out);
    cublas_check(stat);
}

__host__ void vnorm_gpu_dev(int n, complex *v, void *d_out) {
    cublasStatus_t stat;
    if (init == 0) { init_linalg_gpu(); }
    stat = cublasScnrm2(handle_dev, n, (cuComplex *)v, 1, (float *)d_out);
    cublas_check(stat);
}

__host__ void mulc_vadd_gpu(int n, complex *v, complex *w, complex z) {
    cublasStatus_t stat;

    if (init == 0) { init_linalg_gpu(); }

    stat = cublasCaxpy(handle, n, (cuComplex *)&z, (cuComplex *)w, 1, (cuComplex *)v, 1);
    cublas_check(stat);
}

__host__ void mulc_vadd_dble_gpu(int n, complex_dble *v, complex_dble *w, complex_dble z) {
    cublasStatus_t stat;

    if (init == 0) { init_linalg_gpu(); }
    stat = cublasZaxpy(handle, n, (cuDoubleComplex *)&z, (cuDoubleComplex *)w, 1, (cuDoubleComplex *)v, 1);
    cublas_check(stat);
}

static __global__ void diff_vd2vd_gpu_kernel(int vol, complex_dble *__restrict__ sd, complex_dble *__restrict__ rd) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    if (ix >= vol) { return; }

    for (; ix < vol; ix += blockDim.x * gridDim.x) {
        rd[ix].re = sd[ix].re - rd[ix].re;
        rd[ix].im = sd[ix].im - rd[ix].im;
    }
}

__host__ void diff_vd2vd_gpu(int vol, complex_dble *__restrict__ sd, complex_dble *__restrict__ rd) {
    diff_vd2vd_gpu_kernel<<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, sd, rd);
}

#define VPROJN_NT 128
#define VPROJN_CHUNK 4096
#define VPROJN_KMAX 64

struct vproj_dsum2 {
    __host__ __device__ __forceinline__ double2 operator()(const double2 &a, const double2 &b) const {
        double2 c;
        c.x = a.x + b.x;
        c.y = a.y + b.y;
        return c;
    }
};

static complex_dble *vproj_partial = nullptr;
static long vproj_partial_n = 0;

static __global__ void vprojN_partial_kernel(int vol, long ld, int K, const complex *__restrict__ X,
                                             const complex *__restrict__ x0, complex_dble *__restrict__ partial) {
    int j = blockIdx.x;
    int kb = blockIdx.y;
    typedef cub::BlockReduce<double2, VPROJN_NT> BlockReduce;
    __shared__ typename BlockReduce::TempStorage tmp_storage;

    const complex *xc = X + (long)j * ld;
    double2 acc;
    acc.x = 0.0;
    acc.y = 0.0;

    for (long ix = (long)kb * blockDim.x + threadIdx.x; ix < vol; ix += (long)K * blockDim.x) {
        complex vm = x0[ix];
        complex vi = xc[ix];
        acc.x += (double)vi.re * (double)vm.re + (double)vi.im * (double)vm.im;
        acc.y += (double)vi.re * (double)vm.im - (double)vi.im * (double)vm.re;
    }

    acc = BlockReduce(tmp_storage).Reduce(acc, vproj_dsum2());

    if (threadIdx.x == 0) {
        partial[(long)j * K + kb].re = acc.x;
        partial[(long)j * K + kb].im = acc.y;
    }
}

static __global__ void vprojN_combine_kernel(int nvec, int K, const complex_dble *__restrict__ partial,
                                             complex_dble *__restrict__ res) {
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    if (j >= nvec) { return; }

    double sr = 0.0, si = 0.0;
    for (int kb = 0; kb < K; kb++) {
        sr += partial[(long)j * K + kb].re;
        si += partial[(long)j * K + kb].im;
    }
    res[j].re = sr;
    res[j].im = si;
}

__host__ void vprojN_gpu(int vol, int nvec, long ld, const complex *X, const complex *x0, complex_dble *res) {
    cudaError_t err;
    int K;
    long need;

    if (init == 0) { init_linalg_gpu(); }
    if (nvec <= 0) { return; }

    K = (vol + VPROJN_CHUNK - 1) / VPROJN_CHUNK;
    if (K < 1) { K = 1; }
    if (K > VPROJN_KMAX) { K = VPROJN_KMAX; }

    need = (long)nvec * K;
    if (vproj_partial_n < need) {
        if (vproj_partial != nullptr) { cudaFree(vproj_partial); }
        err = cudaMalloc(&vproj_partial, need * sizeof(complex_dble));
        error_check(err);
        vproj_partial_n = need;
    }

    dim3 grid(nvec, K, 1);
    vprojN_partial_kernel<<<grid, VPROJN_NT>>>(vol, ld, K, X, x0, vproj_partial);
    vprojN_combine_kernel<<<(nvec + VPROJN_NT - 1) / VPROJN_NT, VPROJN_NT>>>(nvec, K, vproj_partial, res);
}
