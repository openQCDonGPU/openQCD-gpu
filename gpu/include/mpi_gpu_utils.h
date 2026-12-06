/*******************************************************************************
*
* File mpi_gpu_utils.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef MPI_GPU_UTILS_H
#define MPI_GPU_UTILS_H
#include "gpu.h"

void buffer_store(MPI_Request *mpireq, char *startbuf, char *endbuf);
void buffer_lock(MPI_Request *mpireq);
void buffer_release(MPI_Request *mpireq);
void *buffer_get(MPI_Request *mpireq);

#endif
