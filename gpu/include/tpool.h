/*******************************************************************************
*
* File tpool.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef __TPOOL_H__
#define __TPOOL_H__

#include <stdbool.h>
#include <stddef.h>
#include <pthread.h>
typedef struct tpool tpool_t;

typedef void (*thread_func_t)(void *arg);

struct tpool_work {
    thread_func_t func;
    void *arg;
    struct tpool_work *next;
};
typedef struct tpool_work tpool_work_t;

struct tpool {
    tpool_work_t *work_first;
    tpool_work_t *work_last;
    pthread_mutex_t work_mutex;
    pthread_cond_t work_cond;
    pthread_cond_t working_cond;
    size_t working_cnt;
    size_t thread_cnt;
    bool stop;
    int gpudev;
    int *worker_cpu; // size = num threads; -1 leaves a worker unpinned

#ifdef AFFINITYREPORT
    pthread_mutex_t affinity_mutex;
    pthread_cond_t affinity_cond;
    size_t reported; // how many workers reported

#endif
    int *threadtocore; // size = 2 * num threads: CPU and GPU for affinity reporting
};

typedef struct {
    tpool_t *tm;
    size_t index; // per-thread logical index (0..num-1)
} worker_arg_t;

tpool_t *tpool_create(size_t num, int gpudev);
void tpool_destroy(tpool_t *tm);

bool tpool_add_work(tpool_t *tm, thread_func_t func, void *arg);
void tpool_wait(tpool_t *tm);

#endif /* __TPOOL_H__ */
