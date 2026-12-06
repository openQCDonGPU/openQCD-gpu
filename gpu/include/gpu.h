/*******************************************************************************
*
* File gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* GPU error-reporting helpers and MPI topology declarations.
*
* inline void cudaCheck(cudaError_t code, const char *file, int line)
*     Terminates through mpi_finalize_gpu after reporting a CUDA error.
*
* inline void cudaCheckLast(const char *file, const int line)
*     Obtains the last CUDA error and passes it to cudaCheck.
*
* static const char *_cudaGetErrorEnum(cublasStatus_t error)
*     Returns the symbolic name of a cuBLAS status code.
*
*******************************************************************************/
#ifndef GPU_H
#define GPU_H
#include <stdio.h>
#include "data_gpu.h"
#include "cuda.h"
#include "mpi.h"
#if defined(OPEN_MPI)
#include "mpi-ext.h" /* Needed for CUDA-aware check */
#endif
#include "cublas_v2.h"

#if defined MAIN_PROGRAM
int my_rank_gpu, gpu_id;
#else
extern int my_rank_gpu, gpu_id;
#endif

void mpi_finalize_gpu();

#define error_check(ans)                      \
    {                                         \
        cudaDeviceSynchronize();              \
        cudaCheck((ans), __FILE__, __LINE__); \
    }
inline void cudaCheck(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        fprintf(stderr, "cudaCheck: %s %s %d\n", cudaGetErrorString(code), file, line);
        mpi_finalize_gpu();
        exit(code);
    }
}

#define last_error_check() cudaCheckLast(__FILE__, __LINE__);
inline void cudaCheckLast(const char *file, const int line) {
    cudaError_t err = cudaGetLastError();
    cudaCheck(err, file, line);
}

static const char *_cudaGetErrorEnum(cublasStatus_t error) {
    switch (error) {
    case CUBLAS_STATUS_SUCCESS:
        return "CUBLAS_STATUS_SUCCESS";

    case CUBLAS_STATUS_NOT_INITIALIZED:
        return "CUBLAS_STATUS_NOT_INITIALIZED";

    case CUBLAS_STATUS_ALLOC_FAILED:
        return "CUBLAS_STATUS_ALLOC_FAILED";

    case CUBLAS_STATUS_INVALID_VALUE:
        return "CUBLAS_STATUS_INVALID_VALUE";

    case CUBLAS_STATUS_ARCH_MISMATCH:
        return "CUBLAS_STATUS_ARCH_MISMATCH";

    case CUBLAS_STATUS_MAPPING_ERROR:
        return "CUBLAS_STATUS_MAPPING_ERROR";

    case CUBLAS_STATUS_EXECUTION_FAILED:
        return "CUBLAS_STATUS_EXECUTION_FAILED";

    case CUBLAS_STATUS_INTERNAL_ERROR:
        return "CUBLAS_STATUS_INTERNAL_ERROR";

    default:
        return "Unknown error";
    }

    return "<unknown>";
}

#define cublas_check(stat)                                                                           \
    do {                                                                                             \
        if ((stat) != CUBLAS_STATUS_SUCCESS) {                                                       \
            fprintf(stderr, "cuBLAS error new %s:%d: status %d\n", __FILE__, __LINE__, (int)(stat)); \
        }                                                                                            \
        error_gpu((stat) != CUBLAS_STATUS_SUCCESS, EXIT_FAILURE, __FILE__, "Cublas error\n");        \
    } while (0)

void mpi_init_gpu(int argc, char *argv[]);
void geometry_gpu();
void init_gpu_communication(void);

typedef struct {
    MPI_Comm comm;
    int dirs[8];
    void *snd_buf, *rcv_buf;
    unsigned long int maxsize;
} mpi_topo_t;

mpi_topo_t get_mpi_topo(void);
void set_topo_buffers(void *snd, void *rcv, unsigned long int maxsize);

typedef enum {
    EXCH_WEYL_FLT,
    EXCH_WEYL_HALF_FLT,
    EXCH_WEYL_DBLE,
    EXCH_SU3_FIELD_HALF_DBLE,
    EXCH_DFL_VEC_HALF_DBLE,
    EXCH_DFL_VEC_HALF_FLT,
    EXCH_DFL_WEYL_DIR_FLT,
    EXCH_DFL_WEYL_DIR_DBLE,
    EXCH_STAP_FIELD_DBLE,
    EXCH_FRC_FIELD_HALF_DBLE,
    EXCH_FTENSOR1_DBLE,
    EXCH_FTENSOR2_DBLE,
    LAST_NN_exchange
} mpi_NN_exchange;

void bcast(double *d, int n);
void bcast_int(int *d, int n);
void bcast_char(char *d, int n);
void global_fsum(float *d, int n);
void global_dsum(double *d, int n);
void global_fsum_gpu(float *d, int n);
void global_dsum_gpu(double *d, int n);
void mpi_HaloExc_start(mpi_NN_exchange ntype);
void mpi_HaloExc_wait(mpi_NN_exchange ntype);
void mpi_barrier();
void mpi_HaloExc_start_dir(mpi_NN_exchange ntype, int ifc);
void mpi_HaloExc_wait_dir(mpi_NN_exchange ntype, int ifc);
void *mpi_HaloExc_sndbuffer(mpi_NN_exchange ntype);
void *mpi_HaloExc_rcvbuffer(mpi_NN_exchange ntype);
void *mpi_HaloExc_sndbuffer_dir(mpi_NN_exchange ntype, int ifc);
void *mpi_HaloExc_rcvbuffer_dir(mpi_NN_exchange ntype, int ifc);
unsigned long mpi_HaloExc_payload_bytes(mpi_NN_exchange ntype);

#ifdef SCOPED_GPU_MPI_SYNC
#define GPU_MPI_PRESYNC() cudaStreamSynchronize(0)
#define GPU_MPI_POSTSYNC() ((void)0)
#else
#define GPU_MPI_PRESYNC() cudaDeviceSynchronize()
#define GPU_MPI_POSTSYNC() cudaDeviceSynchronize()
#endif

#endif
