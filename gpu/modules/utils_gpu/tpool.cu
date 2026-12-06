/*******************************************************************************
*
* File tpool.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* GPU aware thread pool for overlapping communication and computation.
* A simple pthread based thread pool that is aware of the current GPU device.
* It is used to offload MPI communication (halo exchanges) to dedicated
* threads when THREAD_NONBLOCKINGCOMMS is
* enabled.
*
* static tpool_work_t *tpool_work_create(thread_func_t func, void *arg)
*   Allocate and initialize a single work item for the thread pool.
*
* static void tpool_work_destroy(tpool_work_t *work)
*   Free a single work item.
*
* static tpool_work_t *tpool_work_get(tpool_t *tm)
*   Dequeue the next work item from the thread pool queue.
*
* static void tpool_bind_worker(tpool_t *tm, size_t index)
*   Bind a worker to its planned CPU and verify the resulting singleton mask.
*
* static int tpool_cpu_candidates(const cpu_set_t *allowed, int *cpus, int *cores)
*   On Linux, select one allowed PU per physical core with WITHHWLOC, or one
*   logical CPU otherwise. Return the number selected. The cores array holds
*   canonical core CPU IDs for checking same-host rank collisions.
*
* static void tpool_check_assignment(size_t count, const int *cores)
*   On Linux, allgather host names and planned main/worker core IDs. Abort if
*   ranks on the same host select the same core. No shared-memory communicator
*   is required. All ranks must create their pools collectively with equal num.
*
* static void tpool_bind_cpu(int cpu)
*   On Linux, bind the calling thread to one CPU and read back its affinity.
*   Abort the MPI job if setting or verifying the affinity fails.
*
* static void *tpool_worker(void *arg)
*   Bind the worker, select the rank GPU, and execute queued work items.
*
* tpool_t *tpool_create(size_t num, int gpudev)
*   Create and start a GPU aware thread pool with the requested number of
*   worker threads. On Linux, reserve the first allowed core for the calling
*   main thread and one distinct core per worker. Honor the rank's incoming
*   CPU mask; require at least num plus one cores with WITHHWLOC (logical CPUs
*   otherwise). Reject cross-rank overlap rather than silently oversubscribe.
*   Runtime helper threads retain their rank allocation; they are not assigned
*   individual CPUs here. GPU selection, work ordering and MPI halos are unchanged.
*
* void tpool_destroy(tpool_t *tm)
*   Destroy a thread pool and stop all worker threads.
*
* bool tpool_add_work(tpool_t *tm, thread_func_t func, void *arg)
*   Enqueue a new work item into the thread pool.
*
* void tpool_wait(tpool_t *tm)
*   Block until all queued work has been processed and all worker threads are
*   idle (or have exited if the pool is being destroyed).
*
*******************************************************************************/

#include "tpool.h"
#include <stdlib.h>
#include <sched.h>
#include <errno.h>
#include <string.h>
#include <vector>
#if defined(__linux__) && defined(WITHHWLOC)
#include <hwloc.h>
#endif
#include "gpu.h"
#include "utils_gpu.h"
extern "C" {
#include "utils.h"
#include "global.h"
}
static tpool_work_t *tpool_work_create(thread_func_t func, void *arg) {
    tpool_work_t *work;

    if (func == nullptr) { return nullptr; }

    work = (tpool_work_t *)(malloc(sizeof(*work)));
    work->func = func;
    work->arg = arg;
    work->next = nullptr;
    return work;
}

static void tpool_work_destroy(tpool_work_t *work) {
    if (work == nullptr) { return; }
    free(work);
}

static tpool_work_t *tpool_work_get(tpool_t *tm) {
    tpool_work_t *work;

    if (tm == nullptr) { return nullptr; }

    work = tm->work_first;
    if (work == nullptr) { return nullptr; }

    if (work->next == nullptr) {
        tm->work_first = nullptr;
        tm->work_last = nullptr;
    } else {
        tm->work_first = work->next;
    }

    return work;
}

#if defined(__linux__)
static int tpool_cpu_candidates(const cpu_set_t *allowed, int *cpus, int *cores) {
    int count = 0;
#ifdef WITHHWLOC
    hwloc_topology_t topology;
    int status = hwloc_topology_init(&topology);
    error_gpu(status != 0, 1, "tpool_cpu_candidates [tpool.cu]", "Cannot initialize CPU topology");
    status = hwloc_topology_load(topology);
    error_gpu(status != 0, 1, "tpool_cpu_candidates [tpool.cu]", "Cannot load CPU topology");
    hwloc_bitmap_t selected = hwloc_bitmap_alloc();
    error_gpu(selected == nullptr, 1, "tpool_cpu_candidates [tpool.cu]", "Cannot allocate CPU bitmap");
#endif
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (!CPU_ISSET(cpu, allowed)) { continue; }
#ifdef WITHHWLOC
        hwloc_obj_t pu = hwloc_get_pu_obj_by_os_index(topology, cpu);
        hwloc_obj_t core = pu == nullptr ? nullptr : hwloc_get_ancestor_obj_by_type(topology, HWLOC_OBJ_CORE, pu);
        error_gpu(core == nullptr, 1, "tpool_cpu_candidates [tpool.cu]", "No physical-core topology for CPU %d", cpu);
        if (hwloc_bitmap_intersects(core->cpuset, selected)) { continue; }
        cores[count] = hwloc_bitmap_first(core->complete_cpuset);
        hwloc_bitmap_set(selected, cpu);
#else
        cores[count] = cpu;
#endif
        cpus[count++] = cpu;
    }
#ifdef WITHHWLOC
    hwloc_bitmap_free(selected);
    hwloc_topology_destroy(topology);
#endif
    return count;
}

static void tpool_check_assignment(size_t count, const int *cores) {
    int nranks, rank, length;
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    char host[MPI_MAX_PROCESSOR_NAME] = { 0 };
    MPI_Get_processor_name(host, &length);
    std::vector<char> hosts((size_t)nranks * MPI_MAX_PROCESSOR_NAME);
    std::vector<int> assignments((size_t)nranks * count);
    int status =
        MPI_Allgather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR, MPI_COMM_WORLD);
    error_gpu(status != MPI_SUCCESS, 1, "tpool_check_assignment [tpool.cu]", "Cannot gather rank host names");
    status = MPI_Allgather(cores, (int)count, MPI_INT, assignments.data(), (int)count, MPI_INT, MPI_COMM_WORLD);
    error_gpu(status != MPI_SUCCESS, 1, "tpool_check_assignment [tpool.cu]", "Cannot gather thread core assignments");
    for (int other = 0; other < nranks; other++) {
        if (other == rank || strcmp(host, &hosts[(size_t)other * MPI_MAX_PROCESSOR_NAME]) != 0) { continue; }
        for (size_t i = 0; i < count; i++) {
            for (size_t j = 0; j < count; j++) {
                error_gpu(cores[i] == assignments[(size_t)other * count + j], 1, "tpool_check_assignment [tpool.cu]",
                          "Ranks %d and %d share core CPU %d; allocate disjoint physical cores with the MPI launcher", rank,
                          other, cores[i]);
            }
        }
    }
}

static void tpool_bind_cpu(int cpu) {
    cpu_set_t requested, actual;
    CPU_ZERO(&requested);
    CPU_SET(cpu, &requested);
    int status = sched_setaffinity(0, sizeof(requested), &requested);
    error_gpu(status != 0, 1, "tpool_bind_cpu [tpool.cu]", "Cannot bind to CPU %d: %s", cpu, strerror(errno));
    status = sched_getaffinity(0, sizeof(actual), &actual);
    error_gpu(status != 0, 1, "tpool_bind_cpu [tpool.cu]", "Cannot read affinity for CPU %d: %s", cpu, strerror(errno));
    error_gpu(!CPU_EQUAL(&requested, &actual), 1, "tpool_bind_cpu [tpool.cu]", "Affinity readback differs for CPU %d", cpu);
}
#endif

static void tpool_bind_worker(tpool_t *tm, size_t index) {
#if defined(__linux__)
    tpool_bind_cpu(tm->worker_cpu[index]);
#else
    (void)tm;
    (void)index;
#endif
}

static void *tpool_worker(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)(arg);
    tpool_t *tm = wa->tm;
    tpool_work_t *work;
    tpool_bind_worker(tm, wa->index);
    cudaSetDevice(tm->gpudev);

#ifdef AFFINITYREPORT
    int cudarank;
    cudaGetDevice(&cudarank);
    pthread_mutex_lock(&(tm->affinity_mutex));
    tm->threadtocore[2 * wa->index] = sched_getcpu();
    tm->threadtocore[2 * wa->index + 1] = cudarank;
    tm->reported++;

    pthread_cond_broadcast(&(tm->affinity_cond));
    pthread_mutex_unlock(&(tm->affinity_mutex));

#endif
    free(wa);

    while (1) {
        pthread_mutex_lock(&(tm->work_mutex));

        while (tm->work_first == nullptr && !tm->stop) {
            pthread_cond_wait(&(tm->work_cond), &(tm->work_mutex));
        }

        if (tm->stop) {
            pthread_mutex_unlock(&(tm->work_mutex));
            break;
        }

        work = tpool_work_get(tm);
        tm->working_cnt++;
        pthread_mutex_unlock(&(tm->work_mutex));

        if (work != nullptr) {
            work->func(work->arg);
            tpool_work_destroy(work);
        }
        pthread_mutex_lock(&(tm->work_mutex));

        tm->working_cnt--;
        if (!tm->stop && tm->working_cnt == 0 && tm->work_first == nullptr) { pthread_cond_signal(&(tm->working_cond)); }
        pthread_mutex_unlock(&(tm->work_mutex));
    }
    pthread_mutex_lock(&(tm->work_mutex));
    tm->thread_cnt--;
    pthread_cond_signal(&(tm->working_cond));
    pthread_mutex_unlock(&(tm->work_mutex));
    return nullptr;
}

tpool_t *tpool_create(size_t num, int gpudev) {
    tpool_t *tm;
    pthread_t thread;
    size_t i;

    if (num == 0) { num = 2; }

    tm = (tpool_t *)(calloc(1, sizeof(*tm)));
    tm->thread_cnt = num;
    tm->gpudev = gpudev;

    pthread_mutex_init(&(tm->work_mutex), nullptr);
    pthread_cond_init(&(tm->work_cond), nullptr);
    pthread_cond_init(&(tm->working_cond), nullptr);
#ifdef AFFINITYREPORT
    pthread_mutex_init(&(tm->affinity_mutex), nullptr);
    pthread_cond_init(&(tm->affinity_cond), nullptr);
#endif

    tm->work_first = nullptr;
    tm->work_last = nullptr;
    tm->worker_cpu = (int *)malloc(num * sizeof(int));
    tm->threadtocore = (int *)malloc(2 * num * sizeof(int));

    for (i = 0; i < num; i++) {
        tm->worker_cpu[i] = -1;
    }

    int main_cpu = -1;
#if defined(__linux__)
    cpu_set_t allowed_cpus;
    int status = sched_getaffinity(0, sizeof(allowed_cpus), &allowed_cpus);
    error_gpu(status != 0, 1, "tpool_create [tpool.cu]", "Cannot read rank CPU allocation: %s", strerror(errno));
    int available_cpus[CPU_SETSIZE], core_ids[CPU_SETSIZE];
    int available_count = tpool_cpu_candidates(&allowed_cpus, available_cpus, core_ids);
    error_gpu(
        num >= (size_t)available_count, 1, "tpool_create [tpool.cu]",
        "Need %zu CPU cores including the main thread; rank allocation offers %d. Reduce worker count or enlarge allocation",
        num + 1, available_count);
    main_cpu = available_cpus[0];
    for (i = 0; i < num; i++) {
        tm->worker_cpu[i] = available_cpus[i + 1];
    }
    tpool_check_assignment(num + 1, core_ids);
#endif

    for (i = 0; i < num; i++) {
        worker_arg_t *wa = (worker_arg_t *)malloc(sizeof(worker_arg_t));
        wa->tm = tm;
        wa->index = i;
        pthread_create(&thread, nullptr, tpool_worker, wa);
        pthread_detach(thread);
    }

#if defined(__linux__)
    tpool_bind_cpu(main_cpu);
#endif
#ifdef AFFINITYREPORT
    pthread_mutex_lock(&tm->affinity_mutex);
    while (tm->reported < num) {
        pthread_cond_wait(&tm->affinity_cond, &tm->affinity_mutex);
    }
    pthread_mutex_unlock(&tm->affinity_mutex);
    int *thread_details = (int *)malloc(2 * num * NPROC * sizeof(int));
    int *main_details = (int *)malloc(NPROC * sizeof(int));
    MPI_Gather(&main_cpu, 1, MPI_INT, main_details, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(tm->threadtocore, 2 * num, MPI_INT, thread_details, 2 * num, MPI_INT, 0, MPI_COMM_WORLD);
    if (my_rank_gpu == 0) {
        for (int j = 0; j < NPROC; j++) {
            message("Pthreads: MPI Global rank %d main thread CPU %d\n", j, main_details[j]);
            message("Pthreads: MPI Global rank %d additional IO cores over pthreads (core(gpu)): ", j);
            for (i = 0; i < num; i++) {
                message(" %d(%d)", thread_details[2 * (num * j + i)], thread_details[2 * (num * j + i) + 1]);
            }
            message("\n");
        }
    }
    free(thread_details);
    free(main_details);

#endif

    return tm;
}

void tpool_destroy(tpool_t *tm) {
    tpool_work_t *work;
    tpool_work_t *work2;

    if (tm == nullptr) { return; }

    pthread_mutex_lock(&(tm->work_mutex));
    work = tm->work_first;
    while (work != nullptr) {
        work2 = work->next;
        tpool_work_destroy(work);
        work = work2;
    }
    tm->work_first = nullptr;
    tm->stop = true;
    pthread_cond_broadcast(&(tm->work_cond));
    pthread_mutex_unlock(&(tm->work_mutex));

    tpool_wait(tm);

    pthread_mutex_destroy(&(tm->work_mutex));
    pthread_cond_destroy(&(tm->work_cond));
    pthread_cond_destroy(&(tm->working_cond));
#ifdef AFFINITYREPORT
    pthread_mutex_destroy(&(tm->affinity_mutex));
    pthread_cond_destroy(&(tm->affinity_cond));
#endif

    free(tm->worker_cpu);
    free(tm->threadtocore);
    free(tm);
}

bool tpool_add_work(tpool_t *tm, thread_func_t func, void *arg) {
    tpool_work_t *work;
    if (tm == nullptr) { return false; }
    work = tpool_work_create(func, arg);
    if (work == nullptr) { return false; }
    pthread_mutex_lock(&(tm->work_mutex));

    if (tm->work_first == nullptr) {
        tm->work_first = work;
        tm->work_last = tm->work_first;
    } else {
        tm->work_last->next = work;
        tm->work_last = work;
    }
    pthread_cond_broadcast(&(tm->work_cond));
    pthread_mutex_unlock(&(tm->work_mutex));
    return true;
}
void tpool_wait(tpool_t *tm) {
    if (tm == nullptr) { return; }
    pthread_mutex_lock(&(tm->work_mutex));
    while (tm->work_first != nullptr || (!tm->stop && tm->working_cnt != 0) || (tm->stop && tm->thread_cnt != 0)) {
        pthread_cond_wait(&(tm->working_cond), &(tm->work_mutex));
    }
    pthread_mutex_unlock(&(tm->work_mutex));
}
