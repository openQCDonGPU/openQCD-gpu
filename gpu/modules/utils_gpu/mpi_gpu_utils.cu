/*******************************************************************************
*
* File mpi_gpu_utils.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Buffer reservations for GPU halo communication.
*
* void buffer_store(MPI_Request *mpireq, char *startbuf, char *endbuf)
*   Registers the buffer range associated with mpireq. The range starts at
*   startbuf and ends just before endbuf. Register requests before use.
*
* void *buffer_get(MPI_Request *mpireq)
*   Returns the start address of the buffer registered for mpireq.
*
* static inline bool inside(char *a, char *b, char *x, char *y)
*   Tests whether the byte range from x to y lies inside the range from
*   a to b. End addresses are excluded from both ranges.
*
* static inline bool overlap(char *a, char *b, char *c, char *d)
*   Tests whether the two byte ranges overlap. End addresses are excluded;
*   touching endpoints do not overlap. The ranges are assumed nonempty.
*
* void buffer_lock(MPI_Request *req_id)
*   Reserves the request's range in the shared send or receive buffer before
*   starting communication. Reports conflicting reservations. Separate
*   buffers outside the shared pools are not reserved.
*
* void buffer_release(MPI_Request *req_id)
*   Releases the request's buffer reservation. Call after the associated
*   communication has completed.
*
*********************************************************************************/

#include <map>
#include <vector>
extern "C" {
#include "utils.h"
}
#include "gpu.h"
#include "utils_gpu.h"
#ifdef THREAD_NONBLOCKINGCOMMS
#include <mutex>
#endif
#include <iostream>

typedef struct {
    char *startb;
    char *endb;
} buffer_boundaries;

static std::map<MPI_Request *, buffer_boundaries> buffers;
static std::vector<buffer_boundaries> snd_buffers_lock;
static std::vector<buffer_boundaries> rcv_buffers_lock;
#ifdef THREAD_NONBLOCKINGCOMMS
static std::mutex buffer_mutex;
#endif

void buffer_store(MPI_Request *mpireq, char *startbuf, char *endbuf) {
#ifdef THREAD_NONBLOCKINGCOMMS
    std::lock_guard<std::mutex> guard(buffer_mutex);
#endif
    buffers[mpireq].startb = startbuf;
    buffers[mpireq].endb = endbuf;
}

void *buffer_get(MPI_Request *mpireq) {
#ifdef THREAD_NONBLOCKINGCOMMS
    std::lock_guard<std::mutex> guard(buffer_mutex);
#endif
    return (void *)buffers[mpireq].startb;
}

static inline bool inside(char *a, char *b, char *x, char *y) {
    // [x,y) inside [a,b)
    return x >= a && y <= b;
}

static inline bool overlap(char *a, char *b, char *c, char *d) {
    // [a,b] overlaps [c,d]
    return a < d && c < b;
}

void buffer_lock(MPI_Request *req_id) {
#ifdef THREAD_NONBLOCKINGCOMMS
    std::lock_guard<std::mutex> guard(buffer_mutex);
#endif
    mpi_topo_t topo = get_mpi_topo();
    auto &b = buffers[req_id];

    char *snd0 = (char *)topo.snd_buf;
    char *snd1 = snd0 + topo.maxsize;
    char *rcv0 = (char *)topo.rcv_buf;
    char *rcv1 = rcv0 + topo.maxsize;

    std::vector<buffer_boundaries> *lock = nullptr;

    if (inside(snd0, snd1, b.startb, b.endb)) {
        lock = &snd_buffers_lock;

    } else if (inside(rcv0, rcv1, b.startb, b.endb)) {
        lock = &rcv_buffers_lock;

    } else {
        error_gpu(overlap(rcv0, rcv1, b.startb, b.endb), 1, "buffer_lock", "buffer overlapping recv buffers");
        error_gpu(overlap(snd0, snd1, b.startb, b.endb), 1, "buffer_lock", "buffer overlapping send buffers");

        return;
    }

    // overlap check
    std::vector<buffer_boundaries>::iterator it = lock->begin();
    for (; it != lock->end(); ++it) {
        if (overlap(b.startb, b.endb, it->startb, it->endb)) {
            error_gpu(1, 1, "buffer_lock", "Locking a send/receive buffer already in use");
        }
    }

    // keep sorted by startb
    it = lock->begin();
    for (; it != lock->end(); ++it) {
        if (b.startb < it->startb) { break; }
    }
    lock->insert(it, b);
}

void buffer_release(MPI_Request *req_id) {
#ifdef THREAD_NONBLOCKINGCOMMS
    std::lock_guard<std::mutex> guard(buffer_mutex);
#endif
    mpi_topo_t topo = get_mpi_topo();
    auto &b = buffers[req_id];

    char *snd0 = (char *)topo.snd_buf;
    char *snd1 = snd0 + topo.maxsize;
    char *rcv0 = (char *)topo.rcv_buf;
    char *rcv1 = rcv0 + topo.maxsize;

    std::vector<buffer_boundaries> *lock = nullptr;

    if (inside(snd0, snd1, b.startb, b.endb)) {
        lock = &snd_buffers_lock;

    } else if (inside(rcv0, rcv1, b.startb, b.endb)) {
        lock = &rcv_buffers_lock;

    } else {
        error_gpu(overlap(rcv0, rcv1, b.startb, b.endb), 1, "buffer_lock", "buffer overlapping recv buffers");
        error_gpu(overlap(snd0, snd1, b.startb, b.endb), 1, "buffer_lock", "buffer overlapping send buffers");
        return;
    }

    std::vector<buffer_boundaries>::iterator it = lock->begin();
    for (; it != lock->end(); ++it) {
        if (it->startb == b.startb && it->endb == b.endb) {
            lock->erase(it);
            return;
        }
    }
    error_gpu(1, 1, "buffer_release", "Unable to find the request lock");
}
