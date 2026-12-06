/*******************************************************************************
*
* File nthread_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef NTHREAD_GPU_H
#define NTHREAD_GPU_H

#include "global.h"

#define NTHREAD_GPU 128

#define NTHREAD_SAP0 ((SAPBS0) * (SAPBS1) * (SAPBS2) * (SAPBS3) / 2)
#define NTHREAD_SAP1 ((SAPBS1) * (SAPBS2) * (SAPBS3) / 2)
#define NTHREAD_SAP2 ((SAPBS2) * (SAPBS3) / 2)
#define NTHREAD_SAP3 ((SAPBS3) / 2)

#if (NTHREAD_SAP0 <= 256)
#define NTHREAD_SAP NTHREAD_SAP0
#elif (NTHREAD_SAP1 <= 256)
#define NTHREAD_SAP NTHREAD_SAP1
#elif (NTHREAD_SAP2 <= 256)
#define NTHREAD_SAP NTHREAD_SAP2
#elif (NTHREAD_SAP3 <= 256)
#define NTHREAD_SAP NTHREAD_SAP3
#else
#error "Need to define adequate choice of SAP block size"
#endif
/* 
#if (DFLVOLUME / 4 <= (MAX_THREADS_PER_BLOCK))
#define NTHREAD_DFL (DFLVOLUME / 4)
#elif ((DFLVOLUME / (4 * DFLBS0)) <= MAX_THREADS_PER_BLOCK)
#define NTHREAD_DFL ((DFLVOLUME) / (4 * DFLBS0))
#elif ((DFLVOLUME / (4 * DFLBS0 * DFLBS1)) <= MAX_THREADS_PER_BLOCK)
#define NTHREAD_DFL ((DFLVOLUME) / (4 * (DFLBS0) * (DFLBS1)))
#else
#define NTHREAD_DFL (MAX_THREADS_PER_BLOCK)
#endif
*/

#define NTHREAD_DFL 64

#define NTHREAD_VALG 1024
/* 
#if (DFLBNDRY >= 256)
#define NTHREAD_DFLBNDRY 256
#elif (DFLBNDRY == 0)
#define NTHREAD_DFLBNDRY 1
#else
#define NTHREAD_DFLBNDRY (DFLBNDRY)
#endif
*/
#define NTHREAD_DFLBNDRY 128

#define NTHREAD_DFL2 64

#endif
