
/*******************************************************************************
*
* File vfields_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2021-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* complex **vflds_gpu(void)
*  Returns array of pointers to 2*Ns_GPU single-precision device deflation vector fields (allocates/initialize on first call).
*
* complex_dble **vdflds_gpu(void)
*  Returns array of pointers to 2*Ns_GPU double-precision device deflation vector fields (allocates/initialize on first call).
*
* void set_v2zero_gpu(int n, complex *v)
*  Zeros n single-precision complex entries on the device.
*
* void set_vd2zero_gpu(int n, complex_dble *vd)
*  Zeros n double-precision complex entries on the device.
*
* void assign_v2vd_gpu(int n, complex *v, complex_dble *wd)
*  Converts n single-precision complex entries v to double-precision wd on the device.
*
* void assign_v2v_gpu(int n, complex *v, complex *w)
*  Copies n single-precision complex entries v to w on the device.
*
* void assign_vd2v_gpu(int n, complex_dble *vd, complex *w)
*  Converts n double-precision complex entries vd to single-precision w on the device.
*
* void assign_vd2vd_gpu(int n, complex_dble *vd, complex_dble *wd)
*  Copies n double-precision complex entries v to w on the device.
*
* void copy_vflds2host(int nf, complex *v_from_gpu, complex **v_to)
*  Copies nf double-precision vectors from device to host and shuffles to CPU ordering.
*
* void copy_vflds2device(int nf, complex **v_from, complex *v_to_gpu)
*  Shuffles nf double-precision vectors from CPU ordering and uploads them to device.
*
* void copy_vdflds2host(int nf, complex_dble *v_from_gpu, complex_dble **v_to)
*  Copies nf single-precision vectors from device to host and shuffles to CPU ordering.
*
* void copy_vdflds2device(int nf, complex_dble **v_from, complex_dble *v_to_gpu)
*  Shuffles nf single-precision vectors from CPU ordering and uploads them to device.
*
* void add_vd2vd_gpu(int n, complex_dble *vd, complex_dble *wd)
*  Adds n double-precision complex entries vd into wd on the device (wd += vd).
*
* static int oqcd_dfl_idx(int aa)
*  Maps openQCD lexicographic deflation-site index aa to its even/odd-aware id within the DFL block (GPU indexing).
*
* static void init_vfld_gpu_cpu_map(void)
*  Builds GPU to CPU shuffle map dflidx_gpu2cpu for deflation vectors (handles even/odd and block lexicography).
*
* static void alloc_vflds_gpu(void)
*  Allocates 2*Ns_GPU single-precision deflation vector fields on the device and initializes them to zero.
*
* static void alloc_vdflds_gpu(void)
*  Allocates 2*Ns_GPU double-precision deflation vector fields on the device and initializes them to zero.
*
* template <typename T1> static void vector_shuffle_gpu_to_cpu(int nf, T1 **v_to, T1 *v_gpu_from)
*  Reorders nf fields from device packed layout into CPU layout using dflidx_gpu2cpu (handles even/odd halves).
*
* template <typename T1> static void vector_shuffle_cpu_to_gpu(int nf, T1 *v_gpu_to, T1 **v_from)
*  Reorders nf fields from CPU layout into device packed layout using dflidx_gpu2cpu (handles even/odd halves).
*
* template <typename T1, typename T2> static void __global__ complex_type_convert_gpu(int size, T1 *w1, T2 *w2)
*  Kernel: converts size complex elements from type T1 to T2 (copy re/im components).
*
* template <typename T1, typename T2> static void __global__ addx2y_gpu(int size, T1 *w1, T2 *w2)
*  Kernel: accumulates w1 into w2 for size complex elements (w2 += w1 component-wise).
*
*
* The vector fields made available through the programs in this module
* are arrays of complex numbers. Eventually they contain the global modes
* used to deflate the little Dirac operator that represents the action
* of the Wilson-Dirac operator in the deflation subspace.
*
* Each vector field has Ns_GPU*DFLVOLUME elements, where Ns is the number of local
* deflation modes and DFLVOLUME the number blocks in the DFL_BLOCKS grid. The
* elements of the fields are interpreted as the components of a spinor
* field along the deflation subspace.
*
* The programs vflds_gpu() and vdflds_gpu() return arrays of 2*Ns and Ns global
* vector fields, respectively. They may involve global communications and
* must therefore be called simultaneously on all processes.
*
*******************************************************************************/

#define VFLDS_GPU

#include <cuda_runtime.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
extern "C" {
#include "utils.h"
#include "dfl.h"
#include "flags.h"
#include "su3.h"
#include "global.h"
}
#include "vfields_gpu.h"
#include "gpu.h"
#include "gpu_geometry.cuh"
#include "utils_gpu.h"
#include "nthread_gpu.h"

static int init_vfldgpucpumap = 0, *dflidx_gpu2cpu;
static complex **vs_gpu = nullptr, **v_gpu;
static complex_dble **vds_gpu = nullptr, **vd_gpu;

static int oqcd_dfl_idx(int aa) {
    int nb, isw;

    int in, ic[2], n0, n1, n2, n3;
    static int *lex2id = nullptr;

    if (lex2id == nullptr) {
        nb = DFLVOLUME;
        in = 0;
        ic[0] = 0;
        ic[1] = nb / 2;

        isw = (DFLB0 * cpr[0] + DFLB1 * cpr[1] + DFLB2 * cpr[2] + DFLB3 * cpr[3]) & 0x1;

        lex2id = (int *)malloc(sizeof(int) * nb);
        for (n0 = 0; n0 < DFLB0; n0++) {
            for (n1 = 0; n1 < DFLB1; n1++) {
                for (n2 = 0; n2 < DFLB2; n2++) {
                    for (n3 = 0; n3 < DFLB3; n3++) {
                        if (((n0 + n1 + n2 + n3) & 0x1) == isw) {
                            lex2id[in] = ic[0];
                            ic[0] += 1;
                        } else {
                            lex2id[in] = ic[1];
                            ic[1] += 1;
                        }
                        in += 1;
                    }
                }
            }
        }
    }
    return lex2id[aa];
}

void set_v2zero_gpu(int n, complex *v) {
    cudaMemset(v, 0, n * sizeof(complex));
};
void set_vd2zero_gpu(int n, complex_dble *vd) {
    cudaMemset(vd, 0, n * sizeof(complex_dble));
};

static void init_vfld_gpu_cpu_map(void) {
    int ib, ix, iy, n0, n1, n2, n3;
    init_vfldgpucpumap = 1;

    dflidx_gpu2cpu = (int *)malloc(DFLVOLUME * sizeof(int));

    for (n0 = 0; n0 < DFLB0; n0++) {
        for (n1 = 0; n1 < DFLB1; n1++) {
            for (n2 = 0; n2 < DFLB2; n2++) {
                for (n3 = 0; n3 < DFLB3; n3++) {
                    ib = n0 * DFLB1 * DFLB2 * DFLB3 + n1 * DFLB2 * DFLB3 + n2 * DFLB3 + n3;

                    ix = oqcd_dfl_idx(ib);

                    if ((n0 + n1 + n2 + n3) % 2 == 0) {
                        iy = ib / 2;
                    } else {
                        iy = ib / 2 + DFLVOLUME / 2;
                    }

                    dflidx_gpu2cpu[iy] = ix;
                }
            }
        }
    }
}
static void alloc_vflds_gpu(void) {
    cudaError_t err;
    complex *w;
    int n;

    if (init_vfldgpucpumap == 0) { init_vfld_gpu_cpu_map(); }

    check_sap_dfl_parms_cpu_gpu();

    err = cudaMalloc(&w, 2 * Ns_GPU * DFLVOLUME * Ns_GPU * sizeof(*w));
    error_check(err);

    set_v2zero_gpu(2 * Ns_GPU * DFLVOLUME * Ns_GPU, w);

    vs_gpu = (complex **)malloc(4 * Ns_GPU * sizeof(*vs_gpu));

    error_gpu((vs_gpu == nullptr), 1, "alloc_vflds_gpu [vflds_gpu.c]", "Unable to allocate vector fields");

    v_gpu = vs_gpu + 2 * Ns_GPU;

    for (n = 0; n < 2 * Ns_GPU; n++) {
        v_gpu[n] = nullptr;
        vs_gpu[n] = w;
        w += DFLVOLUME * Ns_GPU;
    }
}

static void alloc_vdflds_gpu(void) {
    cudaError_t err;
    int n;
    complex_dble *w;

    if (init_vfldgpucpumap == 0) { init_vfld_gpu_cpu_map(); }

    err = cudaMalloc(&w, Ns_GPU * DFLVOLUME * Ns_GPU * sizeof(*w));
    error_check(err);

    set_vd2zero_gpu(Ns_GPU * DFLVOLUME * Ns_GPU, w);

    vds_gpu = (complex_dble **)malloc(2 * Ns_GPU * sizeof(*vds_gpu));

    error_gpu((vds_gpu == nullptr), 1, "alloc_vdflds_gpu [vflds_gpu.c]", "Unable to allocate vector fields");

    vd_gpu = vds_gpu + Ns_GPU;

    for (n = 0; n < Ns_GPU; n++) {
        vd_gpu[n] = nullptr;
        vds_gpu[n] = w;
        w += DFLVOLUME * Ns_GPU;
    }
}

complex **vflds_gpu(void) {
    int n;

    if (vs_gpu == nullptr) { alloc_vflds_gpu(); }

    for (n = 0; n < 2 * Ns_GPU; n++) {
        v_gpu[n] = vs_gpu[n];
    }

    return v_gpu;
}

complex_dble **vdflds_gpu(void) {
    int n;

    if (vds_gpu == nullptr) { alloc_vdflds_gpu(); }

    for (n = 0; n < Ns_GPU; n++) {
        vd_gpu[n] = vds_gpu[n];
    }

    return vd_gpu;
}

template <typename T1> static void vector_shuffle_gpu_to_cpu(int nf, T1 **v_to, T1 *v_gpu_from) {
    int i, j, k;
    for (k = 0; k < nf; k++) {
        for (i = 0; i < Ns_GPU; i++) {
            for (j = 0; j < DFLVOLUME / 2; j++) {
                v_to[k][dflidx_gpu2cpu[j] * Ns_GPU + i] = v_gpu_from[DFLVOLUME * Ns_GPU * k + DFLVOLUME / 2 * i + j];
                v_to[k][dflidx_gpu2cpu[j + DFLVOLUME / 2] * Ns_GPU + i] =
                    v_gpu_from[DFLVOLUME * Ns_GPU * k + DFLVOLUME / 2 * (i + Ns_GPU) + j];
            }
        }
    }
}

template <typename T1> static void vector_shuffle_cpu_to_gpu(int nf, T1 *v_gpu_to, T1 **v_from) {
    int i, j, k;
    for (k = 0; k < nf; k++) {
        for (i = 0; i < Ns_GPU; i++) {
            for (j = 0; j < DFLVOLUME / 2; j++) {
                v_gpu_to[DFLVOLUME * Ns_GPU * k + DFLVOLUME / 2 * i + j] = v_from[k][dflidx_gpu2cpu[j] * Ns_GPU + i];
                v_gpu_to[DFLVOLUME * Ns_GPU * k + DFLVOLUME / 2 * (i + Ns_GPU) + j] =
                    v_from[k][dflidx_gpu2cpu[j + DFLVOLUME / 2] * Ns_GPU + i];
            }
        }
    }
}

void copy_vflds2host(int nf, complex *v_from_gpu, complex **v_to) {
    cudaError_t err;

    complex *tmp = (complex *)malloc(DFLVOLUME * nf * Ns_GPU * sizeof(complex));

    err = cudaMemcpy(tmp, v_from_gpu, DFLVOLUME * nf * Ns_GPU * sizeof(*v_from_gpu), cudaMemcpyDeviceToHost);
    error_check(err);

    vector_shuffle_gpu_to_cpu<complex>(nf, v_to, tmp);
    free(tmp);
}

void copy_vflds2device(int nf, complex **v_from, complex *v_to_gpu) {
    cudaError_t err;
    complex *tmp = (complex *)malloc(DFLVOLUME * nf * Ns_GPU * sizeof(complex));

    vector_shuffle_cpu_to_gpu<complex>(nf, tmp, v_from);

    err = cudaMemcpy(v_to_gpu, tmp, DFLVOLUME * nf * Ns_GPU * sizeof(*v_to_gpu), cudaMemcpyHostToDevice);
    error_check(err);
    free(tmp);
}

void copy_vdflds2host(int nf, complex_dble *v_from_gpu, complex_dble **v_to) {
    cudaError_t err;

    complex_dble *tmp = (complex_dble *)malloc(DFLVOLUME * nf * Ns_GPU * sizeof(complex_dble));

    err = cudaMemcpy(tmp, v_from_gpu, DFLVOLUME * nf * Ns_GPU * sizeof(*v_from_gpu), cudaMemcpyDeviceToHost);
    error_check(err);

    vector_shuffle_gpu_to_cpu<complex_dble>(nf, v_to, tmp);

    free(tmp);
}

void copy_vdflds2device(int nf, complex_dble **v_from, complex_dble *v_to_gpu) {
    cudaError_t err;

    complex_dble *tmp = (complex_dble *)malloc(DFLVOLUME * nf * Ns_GPU * sizeof(complex_dble));

    vector_shuffle_cpu_to_gpu<complex_dble>(nf, tmp, v_from);

    err = cudaMemcpy(v_to_gpu, tmp, DFLVOLUME * nf * Ns_GPU * sizeof(*v_to_gpu), cudaMemcpyHostToDevice);
    error_check(err);
    free(tmp);
}

template <typename T1, typename T2> static void __global__ complex_type_convert_gpu(int size, T1 *w1, T2 *w2) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    if (ix >= size) { return; }

    w2[ix].re = w1[ix].re;
    w2[ix].im = w1[ix].im;
}

void assign_v2vd_gpu(int n, complex *v, complex_dble *wd) {
    complex_type_convert_gpu<complex, complex_dble><<<(n + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(n, v, wd);
};
void assign_v2v_gpu(int n, complex *v, complex *w) {
    complex_type_convert_gpu<complex, complex><<<(n + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(n, v, w);
};
void assign_vd2v_gpu(int n, complex_dble *vd, complex *w) {
    complex_type_convert_gpu<complex_dble, complex><<<(n + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(n, vd, w);
};
void assign_vd2vd_gpu(int n, complex_dble *vd, complex_dble *wd) {
    complex_type_convert_gpu<complex_dble, complex_dble><<<(n + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(n, vd, wd);
};

template <typename T1, typename T2> static void __global__ addx2y_gpu(int size, T1 *w1, T2 *w2) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    if (ix >= size) { return; }

    w2[ix].re += w1[ix].re;
    w2[ix].im += w1[ix].im;
}

void add_vd2vd_gpu(int n, complex_dble *vd, complex_dble *wd) {
    addx2y_gpu<complex_dble, complex_dble><<<(n + NTHREAD_GPU - 1) / NTHREAD_GPU, NTHREAD_GPU>>>(n, vd, wd);
};
