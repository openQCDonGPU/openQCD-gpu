
/*******************************************************************************
*
* File gcr4v_gpu.cu
*
* Copyright (C) 2020, 2021 Martin Luescher
                2024 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Generic one-pass GCR solver program for the single-precision little Dirac
* equation.
*
*   float gcr4v_gpu(int vol,void (*Dop)(complex *v,complex *w),complex **wv,
*               int nmx,float res,complex *eta,complex *psi,int *status)
*     Obtains an approximate solution psi of the equation Dop*psi=eta
*     for given source eta using the GCR algorithm w/o restarting.
*
* This program is intended to be used as preconditioner in another solver
* program such as fgcr4vd().
*
* The program Dop() is assumed to have the following properties:
*
*   void Dop(complex *v,complex *w)
*     Implementation of a (global) linear operator Dop: v->w acting on
*     single-precision complex fields. On exit v is unchanged.
*
* The other parameters of the program gcr4v_gpu() are:
*
*   vol     Length per OpenMP thread of the complex fields on which
*           Dop() acts.
*
*   wv      Workspace of at least 2*nmx+1 complex fields of the type
*           on which Dop() can act.
*
*   nmx     Maximal number of Krylov vectors that may be generated
*           (a minimal value of 2 is required).
*
*   res     Desired maximal relative residue |eta-Dop*psi|/|eta| of
*           the calculated solution.
*
*   eta     Source field (unchanged on exit).
*
*   psi     Calculated approximate solution.
*
*   status  If the program is able to solve the equation to the specified
*           precision, status reports the total number of Krylov vectors
*           that were required. Otherwise status is set to -1.
*
* Independently of whether the program succeeds in solving the equation to
* the desired accuracy, the program assigns the last calculated approximate
* solution to psi and returns the norm of the residue of that field.
*
* The fields eta and psi are assumed to be such that the operator Dop()
* can act on them.
*
* Some debugging output is printed to stdout on process 0 if the macro
* GCR4V_DBG is defined at compilation time.
*
* The program gcr4v_gpu() is assumed to be called
* on all MPI processes simultaneously.
*
* If SSE or AVX instructions are used, the field arrays must be aligned to
* a 16 byte boundary.
*
*
*******************************************************************************/

#define GCR4V_C

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <float.h>
extern "C" {
#include "utils.h"
}
#include "vfields_gpu.h"
#include "linalg_gpu.h"
#include "linsolv_gpu.h"
#include "global.h"
#include "sums_gpu.h"
#include "gpu.h"
#include "nthread_gpu.h"
#include <cub/block/block_reduce.cuh>
#include "utils_gpu.h"
#include "cublas_v2.h"

#define PRECISION_LIMIT ((float)(100.0 * FLT_EPSILON))

static int nkm = 0;
static double rn;
static double *rdsm0, *b;
static complex *rho, **phi, **chi;
static complex_dble *cdsm0, *a, *c;
static complex_dble *aT_gpu;
static complex **chis_gpu = nullptr, **phis_gpu = nullptr;

static complex_dble *res_gpu;
#ifdef INNER_DEV_SCALARS
static float *fscal_dev = nullptr; /* device scratch for the per-step scalar reductions */
#endif

static void alloc_arrays(int nmx) {
    cudaError_t err;
    error_gpu(nmx < 2, 1, "alloc_arrays [gcr4v_gpu.c]", "nmx must be at least 2");

    if (nkm > 0) {
        free(a);
        free(b);
        free(cdsm0);
        cudaFree(chis_gpu);
        cudaFree(phis_gpu);
        cudaFree(res_gpu);
        cudaFree(aT_gpu);
#ifdef INNER_DEV_SCALARS
        cudaFree(fscal_dev);
#endif
    }

    a = (complex_dble *)malloc(nmx * (nmx + 1) * sizeof(*a));
    b = (double *)malloc(nmx * sizeof(*b));
    cdsm0 = (complex_dble *)malloc(nmx * sizeof(*cdsm0));

    error_gpu((a == nullptr) || (b == nullptr) || (cdsm0 == nullptr), 1, "Alloc_arrays [gcr4v_gpu.c]",
              "Unable to allocate auxiliary arrays");

    c = a + nmx * nmx;
    rdsm0 = (double *)(cdsm0);
    nkm = nmx;

    err = cudaMalloc(&chis_gpu, (nmx + 1) * sizeof(complex *));
    error_check(err);
    err = cudaMalloc(&phis_gpu, (nmx + 1) * sizeof(complex *));
    error_check(err);
    err = cudaMalloc(&res_gpu, (nmx + 1) * sizeof(double2));
    error_check(err);
    err = cudaMalloc(&aT_gpu, nmx * (nmx + 1) * sizeof(*aT_gpu));
    error_check(err);
#ifdef INNER_DEV_SCALARS
    err = cudaMalloc(&fscal_dev, 3 * sizeof(float));
    error_check(err);
#endif
}

static void gcr_init(int vol, int nmx, complex **wv, complex *eta, complex *psi) {
    double rd;
    cudaError_t err;

    rho = wv[0];
    phi = wv + 1;
    chi = wv + nmx + 1;
    rd = 0.0;

    err = cudaMemcpy(chis_gpu, chi, (nmx + 1) * sizeof(complex *), cudaMemcpyHostToDevice);
    error_check(err);

    err = cudaMemcpy(phis_gpu, phi, (nmx + 1) * sizeof(complex *), cudaMemcpyHostToDevice);
    error_check(err);

    set_v2zero_gpu(vol, psi);
    assign_v2v_gpu(vol, eta, rho);
    rd = vnorm_square_gpu(vol, 0, eta);

    rdsm0[0] = rd;
    global_dsum(rdsm0, 1);
    rn = sqrt(rdsm0[0]);
}

template <typename T> static __global__ void vprodN_kernel_gcr(int vol, int nvec, T **chi, complex_dble *res) {
    T vm;

    int ivec = blockIdx.x;
    typedef cub::BlockReduce<double2, NTHREAD_GPU> BlockReduce;
    __shared__ typename BlockReduce::TempStorage tmp_storage;
    double2 tmp;

    tmp.x = tmp.y = 0;

    for (int ix = threadIdx.x; ix < vol; ix += blockDim.x) {
        vm = chi[nvec][ix];
        T vi = chi[ivec][ix];
        tmp.x += vi.re * vm.re + vi.im * vm.im;
        tmp.y += vi.re * vm.im - vi.im * vm.re;
    }
    tmp = BlockReduce(tmp_storage).Reduce(tmp, sum_d2());
    __syncthreads();

    if (threadIdx.x == 0) {
        res[ivec].re = tmp.x;
        res[ivec].im = tmp.y;
    }
}

static void vprodN_gpu(int vol, int nvec, complex_dble *res) {
    vprojN_gpu(vol, nvec, (long)DFLVOLUME * Ns_GPU, chi[0], chi[nvec], res);
}

static __global__ void mulcN_kernel_gpu_minus(int vol, int n, complex *y, complex **x, complex_dble *a) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= vol) { return; }

    for (; ix < vol; ix += blockDim.x * gridDim.x) {
        complex yy = y[ix];
        for (int i = 0; i < n; i++) {
            complex_dble z = a[i];
            complex_dble w;
            w.re = x[i][ix].re;
            w.im = x[i][ix].im;

            yy.re -= (z.re * w.re - z.im * w.im);
            yy.im -= (z.re * w.im + z.im * w.re);
        }
        y[ix] = yy;
    }
}

static __global__ void mulcN_kernel_gpu_plus(int vol, int n, complex *y, complex **x, complex_dble *a) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= vol) { return; }

    for (; ix < vol; ix += blockDim.x * gridDim.x) {
        complex yy = y[ix];
        for (int i = n - 1; i >= 0; i--) {
            complex_dble z = a[i];
            complex_dble w;
            w.re = x[i][ix].re;
            w.im = x[i][ix].im;

            yy.re += (z.re * w.re - z.im * w.im);
            yy.im += (z.re * w.im + z.im * w.re);
        }
        y[ix] = yy;
    }
}

static void mulcN_gpu(int vol, int nvec, complex *r, complex **s, complex_dble *coeff, int sign) {
    cudaMemcpy(res_gpu, coeff, nvec * sizeof(complex_dble), cudaMemcpyHostToDevice);

    if (sign == 1) {
        mulcN_kernel_gpu_plus<<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, nvec, r, s, res_gpu);
    } else {
        mulcN_kernel_gpu_minus<<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, nvec, r, s, res_gpu);
    }
}

static void mulcN_gpu2(int vol, int nvec, complex *r, complex **s, complex_dble *coeff, int sign) {
    if (sign == 1) {
        mulcN_kernel_gpu_plus<<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, nvec, r, s, coeff);
    } else {
        mulcN_kernel_gpu_minus<<<(vol + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(vol, nvec, r, s, coeff);
    }
}

static int gcr_step(int vol, int n, int nmx, void (*Dop)(complex *v, complex *w)) {
    double r, s;
    complex z;

    (*Dop)(rho, chi[n]);

    if (n > 0) {
        vprodN_gpu(DFLVOLUME * Ns_GPU / 2, n, (aT_gpu + n * nmx));

        global_dsum_gpu((double *)(aT_gpu + n * nmx), 2 * n);
    }

    mulcN_gpu2(vol, n, chi[n], chis_gpu, aT_gpu + n * nmx, -1);

    assign_v2v_gpu(vol, rho, phi[n]);
#ifdef INNER_DEV_SCALARS
    {
        float fbuf[3];
        vprod_gpu_dev(vol, chi[n], rho, fscal_dev);
        vnorm_gpu_dev(vol, chi[n], fscal_dev + 2);
        cudaMemcpy(fbuf, fscal_dev, 3 * sizeof(float), cudaMemcpyDeviceToHost);
        cdsm0[0].re = (double)fbuf[0];
        cdsm0[0].im = (double)fbuf[1];
        cdsm0[1].re = (double)(fbuf[2] * fbuf[2]);
    }
#else
    cdsm0[0] = vprod_gpu(vol, 0, chi[n], rho);
    cdsm0[1].re = vnorm_square_gpu(vol, 0, chi[n]);
#endif

    global_dsum((double *)cdsm0, 3);

    b[n] = sqrt(cdsm0[1].re);

    if (b[n] != 0.0) {
        r = 1.0 / b[n];
        c[n].re = r * cdsm0[0].re;
        c[n].im = r * cdsm0[0].im;
        s = 0.0;

        vscale_gpu(vol, (float)(r), chi[n]);

        z.re = -(float)(c[n].re);
        z.im = -(float)(c[n].im);
        mulc_vadd_gpu(vol, rho, chi[n], z);

#ifdef INNER_DEV_SCALARS
        {
            float sf;
            vnorm_gpu_dev(vol, rho, fscal_dev);
            cudaMemcpy(&sf, fscal_dev, sizeof(float), cudaMemcpyDeviceToHost);
            s = (double)(sf * sf);
        }
#else
        s = vnorm_square_gpu(vol, 0, rho);
#endif

        global_dsum(&s, 1);
        rn = (float)(sqrt(s));

        return 0;
    } else {
        return 1;
    }
}

static void set_psi(int vol, int n, int nmx, complex *psi) {
    int l, j;
    double r;
    complex_dble w;

    if (b[n] == 0.0) { n -= 1; }
    cudaError_t err = cudaMemcpy(a, aT_gpu, nmx * nmx * sizeof(complex_dble), cudaMemcpyDeviceToHost);
    error_check(err);

    for (l = n; l >= 0; l--) {
        w.re = c[l].re;
        w.im = c[l].im;

        for (j = (l + 1); j <= n; j++) {
            w.re -= (a[j * nmx + l].re * c[j].re - a[j * nmx + l].im * c[j].im);
            w.im -= (a[j * nmx + l].re * c[j].im + a[j * nmx + l].im * c[j].re);
        }

        r = 1.0 / b[l];
        c[l].re = w.re * r;
        c[l].im = w.im * r;
    }

    mulcN_gpu(vol, n + 1, psi, phis_gpu, c, +1);
}

float gcr4v_gpu(int vol, void (*Dop)(complex *v, complex *w), complex **wv, int nmx, float res, complex *eta, complex *psi,
                int *status) {
    int n, is;
    double rn_old, tol;

    if (nmx > nkm) { alloc_arrays(nmx); }

    gcr_init(vol, nmx, wv, eta, psi);
    tol = res * rn;
    n = 0;

#ifdef GCR4V_DBG
    message("[gcr4v_gpu]: New cycle, ||rho|| = %.2e\n", rn);
#endif

    if (rn != 0.0f) {
        while (n < nmx) {
            rn_old = rn;
            is = gcr_step(vol, n, nmx, Dop);
            n += 1;

#ifdef GCR4V_DBG
            message("[gcr4v_gpu]: Status = %3d,  ||rho|| = %.2e\n", n, rn);
            if (is == 1) { message("[gcr4v_gpu]: Awhat is singular\n"); }
#endif

            if ((rn <= tol) || (rn <= (PRECISION_LIMIT * rn_old)) || (is == 1)) { break; }
        }

        set_psi(vol, n - 1, nmx, psi);
    }

    if (rn <= tol) {
        status[0] = n;
    } else {
        status[0] = -1;
    }

#ifdef GCR4V_DBG
    message("[gcr4v_gpu]: All done (status = %d)\n\n", status[0]);
#endif

    return rn;
}
