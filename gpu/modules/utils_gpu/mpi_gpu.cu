/*******************************************************************************
*
* File mpi_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* MPI based nearest neighbour communication for GPU resident fields.
* This module implements collective operations and nearest neighbour halo
* exchange for GPU resident data. It builds on the mpi_topo_t communicator
* and topology established in geometry_gpu() and uses persistent MPI
* requests to exchange boundary data between MPI ranks.
*
* The module Allocates two shared device buffers that form the default communication
*   interface for all nearest neighbour exchanges:
*     topo.snd_buf : shared send buffer
*     topo.rcv_buf : shared receive buffer
*   registered in mpi_topo_t via set_topo_buffers().
*   Unless explicitly stated otherwise for a given exchange type, all send
*   and receive buffers described in this file are understood to refer to
*   subregions of these shared buffers.
*
*  The module constructs a set of exchange descriptors (exch_descriptor) and persistent
*    MPI send and receive requests (mpi_exchange_type) for various communication patterns:
*
*     EXCH_WEYL_FLT, EXCH_WEYL_HALF_FLT, EXCH_WEYL_DBLE
*       Nearest neighbour exchange of Weyl spinors in single or double
*       precision over all faces
*
*     EXCH_SU3_FIELD_HALF_DBLE
*       Half volume exchange of boundary gauge links in double precision.
*       The receive buffer is directly mapped to the
*       link container get_links_dble_device().u[4]
*
*     EXCH_DFL_VEC_HALF_DBLE, EXCH_DFL_VEC_HALF_FLT
*       Half volume exchange of deflation vectors in single or double
*       precision.
*
*     EXCH_DFL_WEYL_DIR_FLT, EXCH_DFL_WEYL_DIR_DBLE
*       Directional deflation vector exchange in single or double
*       precision.
*
*     EXCH_STAP_FIELD_DBLE
*       Exchange of staple fields in double precision. The receive buffer
*       is mapped directly onto the device staple storage returned by
*       get_bstap_device().
*
*     EXCH_FRC_FIELD_HALF_DBLE
*       Half volume exchange of the gauge force field in double precision.
*       The send buffer is mapped directly onto the force field component
*       get_force_field().f[4]
*
*     EXCH_FTENSOR1_DBLE, EXCH_FTENSOR2_DBLE
*       Two stage exchange patterns for the field tensor through a two stage exchange.
*
* The module provides high level routines to start and wait for halo exchanges:
*   - mpi_HaloExc_start and mpi_HaloExc_wait operate on all faces of a given
*     exchange type.
*   - mpi_HaloExc_start_dir and mpi_HaloExc_wait_dir operate on a single
*     direction.
*   These routines handle the three communication modes selected at compile
*   time:
*     NONBLOCKINGCOMMS       : nonblocking starts and separate waits,
*     BLOCKINGCOMMS          : start followed immediately by wait,
*     THREAD_NONBLOCKINGCOMMS: offload nonblocking communication to a small
*                              thread pool that synchronises GPU and MPI.
*
*   All GPU communication routines call cudaDeviceSynchronize before
*   starting MPI operations, and again after waits, to ensure that previous
*   kernels have completed writing to the send buffers and that subsequent
*   kernels see only fully received data.
*
* void bcast(double *d, int n)
*   Broadcast an array of double precision values from rank zero to all MPI
*   ranks.
*
* void bcast_int(int *d, int n)
*   Broadcast an array of integer values from rank zero to all MPI ranks.
*
* void bcast_char(char *d, int n)
*   Broadcast an array of characters from rank zero to all MPI ranks.
*
* void global_dsum(double *d, int n)
*   Compute a global sum over all MPI ranks for an array of double precision
*   values and broadcast the result back to all ranks.
*
* void global_fsum(float *d, int n)
*   Compute a global sum over all MPI ranks for an array of single precision
*   values and broadcast the result back to all ranks.
*
*
*
* void global_dsum_gpu(double *d, int n)
*   Reduce GPU-resident double precision values over the topology communicator
*   and distribute the sum to all ranks. Uses the existing GPU/MPI synchronization.
*
* void global_fsum_gpu(float *d, int n)
*   Reduce GPU-resident single precision values over the topology communicator
*   and distribute the sum to all ranks using the existing collective path.
*
* unsigned long mpi_HaloExc_payload_bytes(mpi_NN_exchange ntype)
*   Return the one-way payload byte count for a valid initialized exchange,
*   or zero if the exchange index is invalid or requests are not initialized.
*
* void init_gpu_communication(void)
*   Initialise the GPU nearest neighbour communication infrastructure.
*   Build, for each nearest neighbour exchange type, the descriptor of
*   buffer layout and neighbour ranks, allocate shared device send and
*   receive buffers, and create persistent MPI requests for all active
*   directions.
*
* void mpi_HaloExc_start(mpi_NN_exchange ntype)
*   Start halo exchange in all directions for the specified exchange type.
*
* void mpi_HaloExc_start_dir(mpi_NN_exchange ntype, int id)
*   Start halo exchange in a single direction for the specified exchange type.
*
* void mpi_HaloExc_wait(mpi_NN_exchange ntype)
*   Wait for completion of halo exchange in all directions for the specified
*   exchange type.
*
* void mpi_HaloExc_wait_dir(mpi_NN_exchange ntype, int id)
*   Wait for completion of halo exchange in a single direction for the
*   specified exchange type.
*
* void *mpi_HaloExc_sndbuffer(mpi_NN_exchange ntype)
*   Return the base address of the send buffer for the given exchange type.
*
* void *mpi_HaloExc_rcvbuffer(mpi_NN_exchange ntype)
*   Return the base address of the receive buffer for the given exchange
*   type.
*
* void *mpi_HaloExc_sndbuffer_dir(mpi_NN_exchange ntype, int id)
*   Return the base address of the send buffer for a specific direction and
*   exchange type.
*
* void *mpi_HaloExc_rcvbuffer_dir(mpi_NN_exchange ntype, int id)
*   Return the base address of the receive buffer for a specific direction
*   and exchange type.
*
* void mpi_finalize_gpu()
*   Finalise MPI communication resources for the GPU layer.
*
* void mpi_barrier()
*   Issue a global MPI barrier across MPI_COMM_WORLD.
*
* static void worker_thread_sendrecv(void *arg)
*   Worker function executed by communication threads to start and progress a
*   contiguous batch of persistent receive and send request pairs. All faces
*   in the batch are started before MPI_Waitsome marks each completed face
*   independently. Completed request handles are removed from the worker's
*   private active-request list, so a completed direction can be safely
*   restarted.
*
* static void init_thread_sendrecv()
*   Initialise the per-face state and communication thread pool for threaded
*   nonblocking halo exchange.
*
* static void start_thread_sendrecv(mpi_NN_exchange ntype)
*   Partition all active face request pairs for exchange type ntype among the
*   available communication workers and submit one batch per worker.
*
* static void start_thread_sendrecv_dir(mpi_NN_exchange ntype, int id)
*   Submit one active face request pair for exchange type ntype and direction id.
*
* static void wait_thread_sendrecv(mpi_NN_exchange ntype)
*   Wait for every active face of exchange type ntype to complete.
*
* static void wait_thread_sendrecv_dir(mpi_NN_exchange ntype, int id)
*   Wait for one active face of exchange type ntype and direction id to complete.
*
* static void finalize_thread_sendrecv()
*   Wait for all communication tasks and finalise the communication thread pool.
*
*
* static void mark_thread_dir_done(mpi_NN_exchange ntype, int id)
*   Marks the communication task for exchange type ntype and direction id as
*   completed. Sets thread_dir_done[ntype][id] to true with release ordering and wakes all
*   threads waiting on thread_done_cv.  Called by the worker thread after the
*   MPI send/receive sequence has completed.
*
* static void wait_thread_dir_done(mpi_NN_exchange ntype, int id)
*   Waits until the communication task for exchange type ntype and direction id
*   has completed. Inactive directions are skipped.  The routine blocks on thread_done_cv until
*   thread_dir_done[ntype][id] becomes true.  After completion,
*   thread_dir_started[ntype][id] is reset to false, allowing the direction to
*   be reused.
*
* static void enqueue_thread_range(mpi_NN_exchange ntype, int first_pair, int npairs)
*   Enqueues one threaded MPI halo exchange task containing a contiguous range
*   of active persistent request pairs. The per-face state flags are updated
*   before the task is submitted. Each face is marked complete independently
*   when its receive and send requests have completed.
*
* static void enqueue_thread_dir(mpi_NN_exchange ntype, int id)
*   Enqueues the single persistent request pair for direction id. This is used
*   by directional halo-exchange callers, which preserve per-direction
*   readiness rather than forming an all-face batch.
*
* struct exch_descriptor { ... };
*   Description:
*   Helper structure used internally by init_gpu_communication() to
*     describe a particular nearest neighbour exchange pattern.
*
*   Elements:
*   mpi_datatype   : MPI datatype used for the exchange (MPI_FLOAT, MPI_DOUBLE).
*   buf_displ[8]   : Byte displacements for each of the eight directions
*                    within the shared send and receive buffers. These are
*                    computed from face counts and per site data sizes.
*   count[8]       : Number of MPI elements to send or receive for each
*                    direction, expressed in units of mpi_datatype.
*   snd_buf, rcv_buf:
*                    Optional persistent send or receive buffer pointers
*                    specific to this exchange type. If nullptr, the shared
*                    buffers topo.snd_buf and topo.rcv_buf are used.
*   c_datasize     : Size in bytes of one mpi_datatype element.
*   snd_to[8]      : MPI ranks to which data are sent for each direction.
*   rcv_from[8]    : MPI ranks from which data are received for each
*                      direction.
*
*  struct mpi_exchange_type { ... };
*   Holds the persistent MPI requests associated with a specific nearest
*   neighbour exchange type.
*
*   Elements:
*   req[16]        : Array of MPI_Request objects. Each exchange type uses
*                    up to eight pairs of receive and send requests (one
*                    pair per direction with non zero count).
*   snd_id_req[8]  : For each direction, pointer to the corresponding send
*                    request in req[], or nullptr if no send is needed.
*   rcv_id_req[8]  : For each direction, pointer to the corresponding
*                    receive request in req[], or nullptr if no receive is
*                    needed.
*   id_for_pair[8] : Direction id for each compact receive/send request pair
*                    in req[]. This maps batched worker completions back to
*                    the per-direction halo readiness state.
*   nreq           : Number of active send/receive pairs (each pair uses
*                    two entries in req[]).
*********************************************************************************/

extern "C" {
#include "utils.h"
#include "global.h"
}
#include "gpu.h"
#include "forces_gpu.h"
#include "uflds_gpu.h"
#include "mpi_gpu_utils.h"
#include "utils_gpu.h"
#ifdef THREAD_NONBLOCKINGCOMMS
#include <atomic>
#include <condition_variable>
#include <mutex>
#ifndef OQCD_NUM_COM_THREADS
#define OQCD_NUM_COM_THREADS 4
#endif
#if OQCD_NUM_COM_THREADS < 1
#error "OQCD_NUM_COM_THREADS must be at least one"
#endif
static const size_t num_com_threads = OQCD_NUM_COM_THREADS;
static void worker_thread_sendrecv(void *arg);
static void init_thread_sendrecv();
static void start_thread_sendrecv(mpi_NN_exchange ntype);
static void start_thread_sendrecv_dir(mpi_NN_exchange ntype, int id);
static void wait_thread_sendrecv(mpi_NN_exchange ntype);
static void wait_thread_sendrecv_dir(mpi_NN_exchange ntype, int id);

static void finalize_thread_sendrecv();
#endif

typedef struct {
    MPI_Datatype mpi_datatype;
    int buf_displ[8];
    int count[8];
    void *snd_buf, *rcv_buf;
    unsigned long int c_datasize;
    int snd_to[8];
    int rcv_from[8];
} exch_descriptor;

typedef struct {
    MPI_Request req[16];
    MPI_Request *snd_id_req[8];
    MPI_Request *rcv_id_req[8];
    int id_for_pair[8];
    int nreq;
    unsigned long payload_bytes; /* one-way payload (bytes, all active faces) */
} mpi_exchange_type;
static mpi_exchange_type *mpireq = nullptr;

void bcast(double *d, int n) {
#if NPROC > 1

#ifdef MPI_TIMING
    clock_t start, end;
    double etime;
    start = clock();
#endif

    MPI_Bcast(d, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

#ifdef MPI_TIMING
    end = clock();
    etime = ((double)(end - start)) / (CLOCKS_PER_SEC);
    message("Bcast time of %d double: %.8e sec\n", n, etime);
#endif

#else
    /* for non mpi do nothing */
    return;
#endif
}

void bcast_int(int *d, int n) {
#if NPROC > 1

#ifdef MPI_TIMING
    clock_t start, end;
    double etime;
    start = clock();
#endif

    MPI_Bcast(d, n, MPI_INT, 0, MPI_COMM_WORLD);

#ifdef MPI_TIMING
    end = clock();
    etime = ((double)(end - start)) / (CLOCKS_PER_SEC);
    message("Bcast time of %d int: %.8e sec\n", n, etime);
#endif

#else
    /* for non mpi do nothing */
    return;
#endif
}

void bcast_char(char *d, int n) {
#if NPROC > 1

#ifdef MPI_TIMING
    clock_t start, end;
    double etime;
    start = clock();
#endif

    MPI_Bcast(d, n, MPI_CHAR, 0, MPI_COMM_WORLD);

#ifdef MPI_TIMING
    end = clock();
    etime = ((double)(end - start)) / (CLOCKS_PER_SEC);
    message("Bcast time of %d char: %.8e sec\n", n, etime);
#endif

#else
    /* for non mpi do nothing */
    return;
#endif
}

void global_dsum(double *d, int n) {
#if NPROC > 1
    static MPI_Comm comm = get_mpi_topo().comm;

#ifdef MPI_TIMING
    clock_t start, end;
    double etime;
    start = clock();
#endif

#ifdef USE_ALLREDUCE
    MPI_Allreduce(MPI_IN_PLACE, d, n, MPI_DOUBLE, MPI_SUM, comm);
#else
    if (my_rank_gpu == 0) {
        MPI_Reduce(MPI_IN_PLACE, d, n, MPI_DOUBLE, MPI_SUM, 0, comm);
    } else {
        MPI_Reduce(d, NULL, n, MPI_DOUBLE, MPI_SUM, 0, comm);
    }
    MPI_Bcast(d, n, MPI_DOUBLE, 0, comm);
#endif

#ifdef MPI_TIMING
    end = clock();
    etime = ((double)(end - start)) / (CLOCKS_PER_SEC);
    message("Reduce (Sum) time of %d double: %.8e sec\n", n, etime);
#endif

#else

    /* for non mpi do nothing */
    return;
#endif
}

void global_fsum(float *d, int n) {
#if NPROC > 1
    static MPI_Comm comm = get_mpi_topo().comm;

#ifdef MPI_TIMING
    clock_t start, end;
    double etime;
    start = clock();
#endif
    GPU_MPI_PRESYNC();

#ifdef USE_ALLREDUCE
    MPI_Allreduce(MPI_IN_PLACE, d, n, MPI_FLOAT, MPI_SUM, comm);
#else
    if (my_rank_gpu == 0) {
        MPI_Reduce(MPI_IN_PLACE, d, n, MPI_FLOAT, MPI_SUM, 0, comm);
    } else {
        MPI_Reduce(d, NULL, n, MPI_FLOAT, MPI_SUM, 0, comm);
    }
    MPI_Bcast(d, n, MPI_FLOAT, 0, comm);
#endif

#else

    /* for non mpi do nothing */
    return;
#endif
}

void global_dsum_gpu(double *d, int n) {
#if NPROC > 1
    static MPI_Comm comm = get_mpi_topo().comm;

#ifdef MPI_TIMING
    clock_t start, end;
    double etime;
    start = clock();
#endif
    GPU_MPI_PRESYNC();

#ifdef USE_ALLREDUCE
    MPI_Allreduce(MPI_IN_PLACE, d, n, MPI_DOUBLE, MPI_SUM, comm);
#else
    if (my_rank_gpu == 0) {
        MPI_Reduce(MPI_IN_PLACE, d, n, MPI_DOUBLE, MPI_SUM, 0, comm);
    } else {
        MPI_Reduce(d, NULL, n, MPI_DOUBLE, MPI_SUM, 0, comm);
    }
    MPI_Bcast(d, n, MPI_DOUBLE, 0, comm);
#endif

    GPU_MPI_POSTSYNC();

#ifdef MPI_TIMING
    end = clock();
    etime = ((double)(end - start)) / (CLOCKS_PER_SEC);
    message("Reduce (Sum) time of %d double: %.8e sec\n", n, etime);
#endif

#else

    /* for non mpi do nothing */
    return;
#endif
}

void global_fsum_gpu(float *d, int n) {
#if NPROC > 1
    static MPI_Comm comm = get_mpi_topo().comm;

#ifdef MPI_TIMING
    clock_t start, end;
    double etime;
    start = clock();
#endif

#ifdef USE_ALLREDUCE
    MPI_Allreduce(MPI_IN_PLACE, d, n, MPI_FLOAT, MPI_SUM, comm);
#else
    if (my_rank_gpu == 0) {
        MPI_Reduce(MPI_IN_PLACE, d, n, MPI_FLOAT, MPI_SUM, 0, comm);
    } else {
        MPI_Reduce(d, NULL, n, MPI_FLOAT, MPI_SUM, 0, comm);
    }
    MPI_Bcast(d, n, MPI_FLOAT, 0, comm);
#endif

#ifdef MPI_TIMING
    end = clock();
    etime = ((double)(end - start)) / (CLOCKS_PER_SEC);
    message("Reduce (Sum) time of %d float: %.8e sec\n", n, etime);
#endif

#else

    /* for non mpi do nothing */
    return;
#endif
}

unsigned long mpi_HaloExc_payload_bytes(mpi_NN_exchange ntype) {
    return ((int)ntype >= 0 && (int)ntype < LAST_NN_exchange && mpireq != nullptr) ? mpireq[ntype].payload_bytes : 0UL;
}

void init_gpu_communication(void) {
    static int init_buffer = 0;
    if (init_buffer == 0) {
        init_buffer = 1;
        int stat;
        unsigned int loc_buff_size;

        /* Full Volume comms */
        unsigned int counts[8] = { FACE0, FACE0, FACE1, FACE1, FACE2, FACE2, FACE3, FACE3 };
        unsigned int displs[8];

        /* DFL comms */
        unsigned int counts_dfl[8] = { DFLFACE0, DFLFACE0, DFLFACE1, DFLFACE1, DFLFACE2, DFLFACE2, DFLFACE3, DFLFACE3 };
        unsigned int displs_dfl[8];
        unsigned int displs_dfl_half[8];

        /*Field Tensor comms*/
        int mus[] = { 0, 0, 0, 2, 3, 1 };
        int nus[] = { 1, 2, 3, 3, 1, 2 };
        int np[] = { NPROC0, NPROC1, NPROC2, NPROC3 };
        int ll[] = { L0, L1, L2, L3 };
        int nbf1[6];
        int nbf1c[6];
        int nbf2[6];

        displs[0] = 0;
        displs_dfl[0] = 0;
        displs_dfl_half[0] = 0;

        for (int n = 0; n < 6; n++) {
            int mu = mus[n];
            int nu = nus[n];

            if (np[mu] > 1) {
                nbf1[n] = VOLUME / ll[mu];
                if (np[nu] > 1) {
                    nbf1c[n] = VOLUME / ll[mu] / ll[nu];
                } else {
                    nbf1c[n] = 0;
                }
                nbf1[n] += nbf1c[n];
            } else {
                nbf1[n] = 0;
            }

            if (np[nu] > 1) {
                nbf2[n] = VOLUME / ll[nu];
            } else {
                nbf2[n] = 0;
            }
        }

        for (int i = 1; i < 8; i++) {
            displs[i] = displs[i - 1] + counts[i - 1];
            displs_dfl[i] = displs_dfl[i - 1] + counts_dfl[i - 1];
            displs_dfl_half[i] = displs_dfl_half[i - 1] + counts_dfl[i - 1] / 2;
        }

        mpi_topo_t topo = get_mpi_topo();
        void *snd_buf;
        void *rcv_buf;
        cudaError_t err;

        int nreq, exch_datasize_per_count;
        unsigned long int max_buffer_size = 0, shared_buffer_size;

        mpireq = (mpi_exchange_type *)malloc((LAST_NN_exchange) * sizeof(mpi_exchange_type));
        for (int exch_type_int = 0; exch_type_int < LAST_NN_exchange; exch_type_int++) {
            for (nreq = 0; nreq < 8; nreq++) {
                mpireq[exch_type_int].req[2 * nreq] = MPI_REQUEST_NULL;
                mpireq[exch_type_int].req[2 * nreq + 1] = MPI_REQUEST_NULL;
                mpireq[exch_type_int].snd_id_req[nreq] = nullptr;
                mpireq[exch_type_int].rcv_id_req[nreq] = nullptr;
                mpireq[exch_type_int].id_for_pair[nreq] = -1;
            }
        }

        exch_descriptor *desc = (exch_descriptor *)malloc((LAST_NN_exchange) * sizeof(exch_descriptor));

        for (int exch_type_int = 0; exch_type_int < LAST_NN_exchange; exch_type_int++) {
            mpi_NN_exchange exch_type = static_cast<mpi_NN_exchange>(exch_type_int);
            desc[exch_type_int].rcv_buf = desc[exch_type_int].snd_buf = nullptr;

            switch (exch_type) {
            case EXCH_WEYL_FLT:
                desc[exch_type_int].mpi_datatype = MPI_FLOAT;
                desc[exch_type_int].c_datasize = sizeof(float);
                exch_datasize_per_count = 12;
                for (int ifc = 0; ifc < 8; ifc++) {
                    desc[exch_type_int].buf_displ[ifc] = displs[ifc] * exch_datasize_per_count * desc[exch_type_int].c_datasize;
                    desc[exch_type_int].count[ifc] = counts[ifc] * exch_datasize_per_count;
                    desc[exch_type_int].snd_to[ifc] = topo.dirs[ifc];
                    desc[exch_type_int].rcv_from[ifc] = topo.dirs[ifc ^ 0x1];
                }
                shared_buffer_size =
                    (desc[exch_type_int].count[7] * desc[exch_type_int].c_datasize + desc[exch_type_int].buf_displ[7]);
                break;
            case EXCH_WEYL_HALF_FLT:
                desc[exch_type_int].mpi_datatype = MPI_FLOAT;
                desc[exch_type_int].c_datasize = sizeof(float);
                exch_datasize_per_count = 12;
                for (int ifc = 0; ifc < 8; ifc++) {
                    desc[exch_type_int].buf_displ[ifc] =
                        displs[ifc] / 2 * exch_datasize_per_count * desc[exch_type_int].c_datasize;
                    desc[exch_type_int].count[ifc] = counts[ifc] / 2 * exch_datasize_per_count;
                    desc[exch_type_int].snd_to[ifc] = topo.dirs[ifc];
                    desc[exch_type_int].rcv_from[ifc] = topo.dirs[ifc ^ 0x1];
                }
                shared_buffer_size =
                    (desc[exch_type_int].count[7] * desc[exch_type_int].c_datasize + desc[exch_type_int].buf_displ[7]);
                break;
            case EXCH_WEYL_DBLE:
                desc[exch_type_int].mpi_datatype = MPI_DOUBLE;
                desc[exch_type_int].c_datasize = sizeof(double);
                exch_datasize_per_count = 12;
                for (int ifc = 0; ifc < 8; ifc++) {
                    desc[exch_type_int].buf_displ[ifc] = displs[ifc] * exch_datasize_per_count * desc[exch_type_int].c_datasize;
                    desc[exch_type_int].count[ifc] = counts[ifc] * exch_datasize_per_count;
                    desc[exch_type_int].snd_to[ifc] = topo.dirs[ifc];
                    desc[exch_type_int].rcv_from[ifc] = topo.dirs[ifc ^ 0x1];
                }
                shared_buffer_size =
                    (desc[exch_type_int].count[7] * desc[exch_type_int].c_datasize + desc[exch_type_int].buf_displ[7]);
                break;
            case EXCH_SU3_FIELD_HALF_DBLE:
                desc[exch_type_int].mpi_datatype = MPI_DOUBLE;
                desc[exch_type_int].c_datasize = sizeof(double);
                exch_datasize_per_count = 3 * SU3_FIELD_SIZE * sizeof(su3_field_dble) / sizeof(double);
                for (int ifc = 0; ifc < 8; ifc++) {
                    if (ifc % 2 == 0) {
                        desc[exch_type_int].buf_displ[ifc] =
                            displs[ifc] / 2 * exch_datasize_per_count * desc[exch_type_int].c_datasize;
                        desc[exch_type_int].count[ifc] = 0;
                    } else {
                        desc[exch_type_int].buf_displ[ifc] = desc[exch_type_int].buf_displ[ifc - 1];
                        desc[exch_type_int].count[ifc] = counts[ifc] * exch_datasize_per_count;
                    }
                    desc[exch_type_int].snd_to[ifc] = topo.dirs[ifc];
                    desc[exch_type_int].rcv_from[ifc] = topo.dirs[ifc ^ 0x1];
                }
                shared_buffer_size =
                    (desc[exch_type_int].count[7] * desc[exch_type_int].c_datasize + desc[exch_type_int].buf_displ[7]);
                desc[exch_type_int].rcv_buf = (void *)(get_links_dble_device().u[4]);
                break;
            case EXCH_DFL_VEC_HALF_DBLE:
                desc[exch_type_int].mpi_datatype = MPI_DOUBLE;
                desc[exch_type_int].c_datasize = sizeof(double);
                exch_datasize_per_count = 2 * Ns_GPU;
                for (int ifc = 0; ifc < 8; ifc++) {
                    desc[exch_type_int].buf_displ[ifc] =
                        displs_dfl_half[ifc] * exch_datasize_per_count * desc[exch_type_int].c_datasize;
                    desc[exch_type_int].count[ifc] = counts_dfl[ifc] / 2 * exch_datasize_per_count;
                    desc[exch_type_int].snd_to[ifc] = topo.dirs[ifc];
                    desc[exch_type_int].rcv_from[ifc] = topo.dirs[ifc ^ 0x1];
                }
                shared_buffer_size =
                    (desc[exch_type_int].count[7] * desc[exch_type_int].c_datasize + desc[exch_type_int].buf_displ[7]);
                break;
            case EXCH_DFL_VEC_HALF_FLT:
                desc[exch_type_int].mpi_datatype = MPI_FLOAT;
                desc[exch_type_int].c_datasize = sizeof(float);
                exch_datasize_per_count = 2 * Ns_GPU;
                for (int ifc = 0; ifc < 8; ifc++) {
                    desc[exch_type_int].buf_displ[ifc] =
                        displs_dfl_half[ifc] * exch_datasize_per_count * desc[exch_type_int].c_datasize;
                    desc[exch_type_int].count[ifc] = counts_dfl[ifc] / 2 * exch_datasize_per_count;
                    desc[exch_type_int].snd_to[ifc] = topo.dirs[ifc];
                    desc[exch_type_int].rcv_from[ifc] = topo.dirs[ifc ^ 0x1];
                }
                shared_buffer_size =
                    (desc[exch_type_int].count[7] * desc[exch_type_int].c_datasize + desc[exch_type_int].buf_displ[7]);
                break;
            case EXCH_DFL_WEYL_DIR_FLT:
                desc[exch_type_int].mpi_datatype = MPI_FLOAT;
                desc[exch_type_int].c_datasize = sizeof(float);
                exch_datasize_per_count = 12 * Ns_GPU;
                shared_buffer_size = 0;
                for (int ifc = 0; ifc < 8; ifc++) {
                    if (ifc % 2 == 0) {
                        desc[exch_type_int].buf_displ[ifc] = 0;
                        desc[exch_type_int].count[ifc] = counts[ifc] * exch_datasize_per_count;
                    } else {
                        desc[exch_type_int].buf_displ[ifc] =
                            counts[ifc - 1] * exch_datasize_per_count * desc[exch_type_int].c_datasize;
                        desc[exch_type_int].count[ifc] = counts[ifc] * exch_datasize_per_count;

                        loc_buff_size =
                            (counts[ifc] + counts[ifc - 1]) * exch_datasize_per_count * desc[exch_type_int].c_datasize;
                        if (loc_buff_size > shared_buffer_size) { shared_buffer_size = loc_buff_size; }
                    }

                    desc[exch_type_int].snd_to[ifc] = topo.dirs[ifc];
                    desc[exch_type_int].rcv_from[ifc] = topo.dirs[ifc ^ 0x1];
                }
                break;
            case EXCH_DFL_WEYL_DIR_DBLE:
                desc[exch_type_int].mpi_datatype = MPI_DOUBLE;
                desc[exch_type_int].c_datasize = sizeof(double);
                exch_datasize_per_count = 12 * Ns_GPU;
                shared_buffer_size = 0;
                for (int ifc = 0; ifc < 8; ifc++) {
                    if (ifc % 2 == 0) {
                        desc[exch_type_int].buf_displ[ifc] = 0;
                        desc[exch_type_int].count[ifc] = counts[ifc] * exch_datasize_per_count;
                    } else {
                        desc[exch_type_int].buf_displ[ifc] =
                            counts[ifc - 1] * exch_datasize_per_count * desc[exch_type_int].c_datasize;
                        desc[exch_type_int].count[ifc] = counts[ifc] * exch_datasize_per_count;
                        loc_buff_size =
                            (counts[ifc] + counts[ifc - 1]) * exch_datasize_per_count * desc[exch_type_int].c_datasize;
                        if (loc_buff_size > shared_buffer_size) { shared_buffer_size = loc_buff_size; }
                    }
                    desc[exch_type_int].snd_to[ifc] = topo.dirs[ifc];
                    desc[exch_type_int].rcv_from[ifc] = topo.dirs[ifc ^ 0x1];
                }
                break;
            case EXCH_STAP_FIELD_DBLE:
                desc[exch_type_int].mpi_datatype = MPI_DOUBLE;
                desc[exch_type_int].c_datasize = sizeof(double);
                exch_datasize_per_count = 3 * SU3_FIELD_SIZE * sizeof(su3_field_dble) / sizeof(double);
                for (int ifc = 0; ifc < 8; ifc++) {
                    desc[exch_type_int].buf_displ[ifc] = displs[ifc] * exch_datasize_per_count * desc[exch_type_int].c_datasize;
                    desc[exch_type_int].count[ifc] = counts[ifc] * exch_datasize_per_count;
                    desc[exch_type_int].snd_to[ifc] = topo.dirs[ifc];
                    desc[exch_type_int].rcv_from[ifc] = topo.dirs[ifc ^ 0x1];
                }

                desc[exch_type_int].rcv_buf = (void *)(get_bstap_device());

                shared_buffer_size =
                    (desc[exch_type_int].count[7] * desc[exch_type_int].c_datasize + desc[exch_type_int].buf_displ[7]);

                break;
            case EXCH_FRC_FIELD_HALF_DBLE:
                desc[exch_type_int].mpi_datatype = MPI_DOUBLE;
                desc[exch_type_int].c_datasize = sizeof(double);
                exch_datasize_per_count = 3 * 8;
                for (int ifc = 0; ifc < 8; ifc++) {
                    if (ifc % 2 == 0) {
                        desc[exch_type_int].buf_displ[ifc] =
                            displs[ifc] / 2 * exch_datasize_per_count * desc[exch_type_int].c_datasize;
                        desc[exch_type_int].count[ifc] = counts[ifc] * exch_datasize_per_count;
                    } else {
                        desc[exch_type_int].buf_displ[ifc] =
                            desc[exch_type_int].buf_displ[ifc - 1] +
                            desc[exch_type_int].count[ifc - 1] * desc[exch_type_int].c_datasize;
                        desc[exch_type_int].count[ifc] = 0;
                    }

                    desc[exch_type_int].snd_to[ifc] = topo.dirs[ifc];
                    desc[exch_type_int].rcv_from[ifc] = topo.dirs[ifc ^ 0x1];
                }
                shared_buffer_size =
                    (desc[exch_type_int].count[7] * desc[exch_type_int].c_datasize + desc[exch_type_int].buf_displ[7]);

                desc[exch_type_int].snd_buf = (void *)(get_force_field().f[4]);
                break;
            case EXCH_FTENSOR1_DBLE:
                desc[exch_type_int].mpi_datatype = MPI_DOUBLE;
                desc[exch_type_int].c_datasize = sizeof(double);
                exch_datasize_per_count = 2 * 9;

                shared_buffer_size = 0;
                for (int n = 0; n < 8; n++) {
                    if (n < 6) {
                        desc[exch_type_int].buf_displ[n] = 0;
                        desc[exch_type_int].count[n] = nbf1[n] * exch_datasize_per_count;
                        desc[exch_type_int].snd_to[n] = topo.dirs[2 * mus[n]];
                        desc[exch_type_int].rcv_from[n] = topo.dirs[2 * mus[n] + 1];
                        loc_buff_size = nbf1[n] * exch_datasize_per_count * desc[exch_type_int].c_datasize;

                        if (shared_buffer_size < loc_buff_size) { shared_buffer_size = loc_buff_size; }

                    } else {
                        desc[exch_type_int].buf_displ[n] = 0;
                        desc[exch_type_int].count[n] = 0;
                    }
                }
                break;
            case EXCH_FTENSOR2_DBLE:
                desc[exch_type_int].mpi_datatype = MPI_DOUBLE;
                desc[exch_type_int].c_datasize = sizeof(double);
                exch_datasize_per_count = 9;

                shared_buffer_size = 0;
                for (int n = 0; n < 8; n++) {
                    if (n < 6) {
                        desc[exch_type_int].buf_displ[n] = nbf1[n] * exch_datasize_per_count * desc[exch_type_int].c_datasize;
                        desc[exch_type_int].count[n] = nbf2[n] * exch_datasize_per_count;
                        desc[exch_type_int].snd_to[n] = topo.dirs[2 * nus[n]];
                        desc[exch_type_int].rcv_from[n] = topo.dirs[2 * nus[n] + 1];
                        loc_buff_size = (nbf1[n] + nbf2[n]) * exch_datasize_per_count * desc[exch_type_int].c_datasize;

                        if (shared_buffer_size < loc_buff_size) { shared_buffer_size = loc_buff_size; }

                    } else {
                        desc[exch_type_int].buf_displ[n] = 0;
                        desc[exch_type_int].count[n] = 0;
                    }
                }
                break;
            default:
                error_gpu(1 == 1, 1, "init_gpu_communication() [mpi_gpu.cu] ",
                          "Invalid or unimplemented mpi_NN_exchange enum value");
            }

            if (max_buffer_size < shared_buffer_size) { max_buffer_size = shared_buffer_size; }
        }

        err = cudaMalloc((void **)(&topo.snd_buf), max_buffer_size);
        error_check(err);

        err = cudaMalloc((void **)(&topo.rcv_buf), max_buffer_size);
        error_check(err);

        set_topo_buffers(topo.snd_buf, topo.rcv_buf, max_buffer_size);

        for (int exch_type_int = 0; exch_type_int < LAST_NN_exchange; exch_type_int++) {
            nreq = 0;
            unsigned long payload_bytes = 0;
            for (int id = 0; id < 8; id++) {
                mpireq[exch_type_int].snd_id_req[id] = nullptr;
                mpireq[exch_type_int].rcv_id_req[id] = nullptr;

                /*Set the receive buffer as shared or persistent*/
                if (desc[exch_type_int].rcv_buf == nullptr) {
                    rcv_buf = (void *)((char *)(topo.rcv_buf) + desc[exch_type_int].buf_displ[id]);
                } else {
                    rcv_buf = (void *)((char *)(desc[exch_type_int].rcv_buf) + desc[exch_type_int].buf_displ[id]);
                }

                /*Set the send buffer as shared or persistent*/
                if (desc[exch_type_int].snd_buf == nullptr) {
                    snd_buf = (void *)((char *)(topo.snd_buf) + desc[exch_type_int].buf_displ[id]);
                } else {
                    snd_buf = (void *)((char *)(desc[exch_type_int].snd_buf) + desc[exch_type_int].buf_displ[id]);
                }

                if ((desc[exch_type_int].count[id] > 0)) {
                    /*Pair the send receive communicators*/
                    stat = MPI_Recv_init(rcv_buf, desc[exch_type_int].count[id], desc[exch_type_int].mpi_datatype,
                                         desc[exch_type_int].rcv_from[id], LAST_NN_exchange * nreq + exch_type_int, topo.comm,
                                         &(mpireq[exch_type_int].req[2 * nreq]));
                    error_gpu(stat != MPI_SUCCESS, 1, "init_gpu_communication() [mpi_gpu.cu]", "Recv init failed");

                    stat = MPI_Send_init(snd_buf, desc[exch_type_int].count[id], desc[exch_type_int].mpi_datatype,
                                         desc[exch_type_int].snd_to[id], LAST_NN_exchange * nreq + exch_type_int, topo.comm,
                                         &(mpireq[exch_type_int].req[2 * nreq + 1]));
                    error_gpu(stat != MPI_SUCCESS, 1, "init_gpu_communication() [mpi_gpu.cu]", "Send init failed");

                    /*Store the request communicators and their buffer sizes*/
                    mpireq[exch_type_int].rcv_id_req[id] = &(mpireq[exch_type_int].req[2 * nreq]);

                    buffer_store(mpireq[exch_type_int].rcv_id_req[id], (char *)rcv_buf,
                                 (char *)rcv_buf + desc[exch_type_int].count[id] * desc[exch_type_int].c_datasize);

                    mpireq[exch_type_int].snd_id_req[id] = &(mpireq[exch_type_int].req[2 * nreq + 1]);
                    mpireq[exch_type_int].id_for_pair[nreq] = id;

                    buffer_store(mpireq[exch_type_int].snd_id_req[id], (char *)snd_buf,
                                 (char *)snd_buf + desc[exch_type_int].count[id] * desc[exch_type_int].c_datasize);

                    /*Each req identifies a pair of send/receive, We assume through the code that rec/send are always consecutive in mpireq.req*/
                    payload_bytes += (unsigned long)desc[exch_type_int].count[id] * desc[exch_type_int].c_datasize;
                    (nreq)++;
                }
            }
            mpireq[exch_type_int].nreq = nreq;
            mpireq[exch_type_int].payload_bytes = payload_bytes;
        }
        free(desc);
#ifdef THREAD_NONBLOCKINGCOMMS
        init_thread_sendrecv();
#endif
    }
}
#ifdef CHECK_MPI_BUFFER
#define MPI_Start_gpu(req) \
    {                      \
        buffer_lock(req);  \
        MPI_Start(req);    \
    }

#define MPI_Wait_gpu(req, stat) \
    {                           \
        MPI_Wait(req, (stat));  \
        buffer_release(req);    \
    }
#else
#define MPI_Start_gpu(req) MPI_Start(req)
#define MPI_Wait_gpu(req, stat) MPI_Wait(req, (stat))
#endif

void mpi_HaloExc_start(mpi_NN_exchange ntype) {
    if (NPROC > 1) {
        GPU_MPI_PRESYNC();

#ifdef NONBLOCKINGCOMMS
#ifdef CHECK_MPI_BUFFER
        for (int i = 0; i < mpireq[ntype].nreq; i++) {
            MPI_Start_gpu(&(mpireq[ntype].req[2 * i])); //rcv
            MPI_Start_gpu(&(mpireq[ntype].req[2 * i + 1])); //snd
        }
#else
        if (mpireq[ntype].nreq > 0) { MPI_Startall(2 * mpireq[ntype].nreq, mpireq[ntype].req); }
#endif

#elif defined(BLOCKINGCOMMS)
        for (int i = 0; i < mpireq[ntype].nreq; i++) {
            MPI_Start_gpu(&(mpireq[ntype].req[2 * i])); //rcv
            MPI_Start_gpu(&(mpireq[ntype].req[2 * i + 1])); //snd
            MPI_Wait_gpu(&(mpireq[ntype].req[2 * i]), MPI_STATUS_IGNORE); //rcv wait
            MPI_Wait_gpu(&(mpireq[ntype].req[2 * i + 1]), MPI_STATUS_IGNORE); //snd wait
        }

#elif defined(THREAD_NONBLOCKINGCOMMS)
        start_thread_sendrecv(ntype);
#endif
    }
}

void mpi_HaloExc_start_dir(mpi_NN_exchange ntype, int id) {
#ifdef NONBLOCKINGCOMMS
    if (mpireq[ntype].rcv_id_req[id] != nullptr) {
        MPI_Start_gpu(mpireq[ntype].rcv_id_req[id]);
        MPI_Start_gpu(mpireq[ntype].snd_id_req[id]);
    }

#elif defined(BLOCKINGCOMMS)
    if (mpireq[ntype].rcv_id_req[id] != nullptr) {
        MPI_Start_gpu(mpireq[ntype].rcv_id_req[id]);
        MPI_Start_gpu(mpireq[ntype].snd_id_req[id]);

        MPI_Wait_gpu(mpireq[ntype].rcv_id_req[id], MPI_STATUS_IGNORE);
        MPI_Wait_gpu(mpireq[ntype].snd_id_req[id], MPI_STATUS_IGNORE);
    }

#elif defined(THREAD_NONBLOCKINGCOMMS)
    if (mpireq[ntype].rcv_id_req[id] != nullptr) { start_thread_sendrecv_dir(ntype, id); }
#endif
}

void mpi_HaloExc_wait(mpi_NN_exchange ntype) {
#ifdef NONBLOCKINGCOMMS
    if (NPROC > 1) {
#ifdef CHECK_MPI_BUFFER
        for (int i = 0; i < mpireq[ntype].nreq; i++) {
            MPI_Wait_gpu(&(mpireq[ntype].req[2 * i]), MPI_STATUS_IGNORE);
            MPI_Wait_gpu(&(mpireq[ntype].req[2 * i + 1]), MPI_STATUS_IGNORE);
        }
#else
        if (mpireq[ntype].nreq > 0) { MPI_Waitall(2 * mpireq[ntype].nreq, mpireq[ntype].req, MPI_STATUSES_IGNORE); }
#endif
    }
#elif defined(THREAD_NONBLOCKINGCOMMS)
    if (NPROC > 1) { wait_thread_sendrecv(ntype); }
#endif

    GPU_MPI_POSTSYNC();
}

void mpi_HaloExc_wait_dir(mpi_NN_exchange ntype, int id) {
#ifdef NONBLOCKINGCOMMS
    if (NPROC > 1) {
        if (mpireq[ntype].rcv_id_req[id] != nullptr) {
            MPI_Wait_gpu(mpireq[ntype].rcv_id_req[id], MPI_STATUS_IGNORE);
            MPI_Wait_gpu(mpireq[ntype].snd_id_req[id], MPI_STATUS_IGNORE);
        }
    }
#elif defined(THREAD_NONBLOCKINGCOMMS)
    if (NPROC > 1) { wait_thread_sendrecv_dir(ntype, id); }
#endif

    GPU_MPI_POSTSYNC();
}

void *mpi_HaloExc_sndbuffer(mpi_NN_exchange ntype) {
    if (mpireq[ntype].nreq > 0) { return buffer_get(&mpireq[ntype].req[1]); }
    return nullptr;
}

void *mpi_HaloExc_rcvbuffer(mpi_NN_exchange ntype) {
    if (mpireq[ntype].nreq > 0) { return buffer_get(&mpireq[ntype].req[0]); }
    return nullptr;
}

void *mpi_HaloExc_sndbuffer_dir(mpi_NN_exchange ntype, int id) {
    if (mpireq[ntype].snd_id_req[id] != nullptr) { return buffer_get(mpireq[ntype].snd_id_req[id]); }
    return nullptr;
}

void *mpi_HaloExc_rcvbuffer_dir(mpi_NN_exchange ntype, int id) {
    if (mpireq[ntype].rcv_id_req[id] != nullptr) { return buffer_get(mpireq[ntype].rcv_id_req[id]); }
    return nullptr;
}

void mpi_finalize_gpu() {
#ifdef THREAD_NONBLOCKINGCOMMS
    finalize_thread_sendrecv();
#endif

#if NPROC > 1
    if (mpireq != nullptr) {
        for (int exch_type_int = 0; exch_type_int < LAST_NN_exchange; exch_type_int++) {
            for (int i = 0; i < 2 * mpireq[exch_type_int].nreq; i++) {
                if (mpireq[exch_type_int].req[i] != MPI_REQUEST_NULL) { MPI_Request_free(&(mpireq[exch_type_int].req[i])); }
            }
        }
    }
#endif
    MPI_Finalize();
}

void mpi_barrier() {
    MPI_Barrier(MPI_COMM_WORLD);
}

#ifdef THREAD_NONBLOCKINGCOMMS
#include "tpool.h"

static tpool_t *tm;

typedef struct {
    mpi_NN_exchange ntype;
    int first_pair;
    int npairs;
} mpi_thread_task_t;

static mpi_thread_task_t thread_tasks[LAST_NN_exchange][8];
static std::atomic_bool thread_dir_started[LAST_NN_exchange][8];
static std::atomic_bool thread_dir_done[LAST_NN_exchange][8];
static std::mutex thread_done_mutex;
static std::condition_variable thread_done_cv;

static void mark_thread_dir_done(mpi_NN_exchange ntype, int id) {
    std::lock_guard<std::mutex> lock(thread_done_mutex);

    thread_dir_done[ntype][id].store(true, std::memory_order_release);

    thread_done_cv.notify_all();
}

static void wait_thread_dir_done(mpi_NN_exchange ntype, int id) {
    if (mpireq[ntype].rcv_id_req[id] == nullptr) { return; }

    std::unique_lock<std::mutex> lock(thread_done_mutex);
    thread_done_cv.wait(lock, [ntype, id] { return thread_dir_done[ntype][id].load(std::memory_order_acquire); });
    thread_dir_started[ntype][id].store(false, std::memory_order_release);
}

static void enqueue_thread_range(mpi_NN_exchange ntype, int first_pair, int npairs) {
    error_gpu(npairs < 1 || first_pair < 0 || first_pair + npairs > mpireq[ntype].nreq, 1, "enqueue_thread_range [mpi_gpu.cu]",
              "Invalid request range ntype=%d first=%d count=%d on rank %d", ntype, first_pair, npairs, my_rank_gpu);

    for (int pair = first_pair; pair < first_pair + npairs; pair++) {
        int id = mpireq[ntype].id_for_pair[pair];
        error_gpu(id < 0 || thread_dir_started[ntype][id].load(std::memory_order_acquire), 1,
                  "enqueue_thread_range [mpi_gpu.cu]", "ntype=%d id=%d already in flight on rank %d", ntype, id, my_rank_gpu);
    }

    mpi_thread_task_t *task = &(thread_tasks[ntype][first_pair]);
    task->ntype = ntype;
    task->first_pair = first_pair;
    task->npairs = npairs;

    for (int pair = first_pair; pair < first_pair + npairs; pair++) {
        int id = mpireq[ntype].id_for_pair[pair];
        thread_dir_done[ntype][id].store(false, std::memory_order_release);
        thread_dir_started[ntype][id].store(true, std::memory_order_release);
    }

    bool submitted = tpool_add_work(tm, worker_thread_sendrecv, task);
    error_gpu(!submitted, 1, "enqueue_thread_range [mpi_gpu.cu]", "Unable to enqueue ntype=%d first=%d count=%d on rank %d",
              ntype, first_pair, npairs, my_rank_gpu);
}

static void enqueue_thread_dir(mpi_NN_exchange ntype, int id) {
    if (mpireq[ntype].rcv_id_req[id] == nullptr) { return; }

    int first_pair = (int)((mpireq[ntype].rcv_id_req[id] - mpireq[ntype].req) / 2);
    enqueue_thread_range(ntype, first_pair, 1);
}

static void worker_thread_sendrecv(void *arg) {
    mpi_thread_task_t task = *(mpi_thread_task_t *)(arg);
    MPI_Request *req = &(mpireq[task.ntype].req[2 * task.first_pair]);
    int request_count = 2 * task.npairs;
    MPI_Request active_req[16];

#ifdef CHECK_MPI_BUFFER
    for (int i = 0; i < request_count; i++) {
        buffer_lock(req + i);
    }
#endif

    {
        int start_status = MPI_Startall(request_count, req);
        error_gpu(start_status != MPI_SUCCESS, 1, "worker_thread_sendrecv [mpi_gpu.cu]",
                  "MPI_Startall failed for ntype=%d first=%d count=%d on rank %d (status=%d)", task.ntype, task.first_pair,
                  task.npairs, my_rank_gpu, start_status);

        /*
         * MPI_Waitsome makes completed persistent requests inactive but retains
         * their handles.  Keep a private list and null completed entries there:
         * a wait_dir caller can subsequently restart the original request without
         * this task testing the new exchange generation.
         */
        for (int i = 0; i < request_count; i++) {
            active_req[i] = req[i];
        }
    }

    int requests_done[8] = { 0 };
    int completed_pairs = 0;
    while (completed_pairs < task.npairs) {
        int completed_requests = 0;
        int completed_indices[16];
        int wait_status = MPI_Waitsome(request_count, active_req, &completed_requests, completed_indices, MPI_STATUSES_IGNORE);
        error_gpu(wait_status != MPI_SUCCESS, 1, "worker_thread_sendrecv [mpi_gpu.cu]",
                  "MPI_Waitsome failed for ntype=%d first=%d count=%d on rank %d (status=%d)", task.ntype, task.first_pair,
                  task.npairs, my_rank_gpu, wait_status);

        if (completed_requests == MPI_UNDEFINED) { break; }

        for (int i = 0; i < completed_requests; i++) {
            int request_index = completed_indices[i];
            int local_pair = request_index / 2;
            active_req[request_index] = MPI_REQUEST_NULL;
#ifdef CHECK_MPI_BUFFER
            buffer_release(req + request_index);
#endif
            requests_done[local_pair]++;
            if (requests_done[local_pair] == 2) {
                int id = mpireq[task.ntype].id_for_pair[task.first_pair + local_pair];
                mark_thread_dir_done(task.ntype, id);
                completed_pairs++;
            }
        }
    }

    error_gpu(completed_pairs != task.npairs, 1, "worker_thread_sendrecv [mpi_gpu.cu]",
              "MPI_Waitsome ended before all requests completed for ntype=%d first=%d count=%d on rank %d", task.ntype,
              task.first_pair, task.npairs, my_rank_gpu);
}

static void init_thread_sendrecv() {
    int gpu_id;
    cudaGetDevice(&gpu_id);

    for (int ntype = 0; ntype < LAST_NN_exchange; ntype++) {
        for (int id = 0; id < 8; id++) {
            thread_tasks[ntype][id].ntype = static_cast<mpi_NN_exchange>(ntype);
            thread_tasks[ntype][id].first_pair = -1;
            thread_tasks[ntype][id].npairs = 0;
            thread_dir_started[ntype][id].store(false, std::memory_order_relaxed);
            thread_dir_done[ntype][id].store(true, std::memory_order_relaxed);
        }
    }

    tm = tpool_create(num_com_threads, gpu_id);
    message("THREAD_NONBLOCKINGCOMMS: %zu pool workers; concurrent MPI face tasks enabled\n", num_com_threads);
}

static void start_thread_sendrecv(mpi_NN_exchange ntype) {
    int npairs = mpireq[ntype].nreq;
    int ngroups = npairs;
    if ((size_t)ngroups > num_com_threads) { ngroups = (int)num_com_threads; }
    if (ngroups == 0) { return; }

    int first_pair = 0;
    for (int group = 0; group < ngroups; group++) {
        int group_size = npairs / ngroups;
        if (group < npairs % ngroups) { group_size++; }
        enqueue_thread_range(ntype, first_pair, group_size);
        first_pair += group_size;
    }
}

static void start_thread_sendrecv_dir(mpi_NN_exchange ntype, int id) {
    enqueue_thread_dir(ntype, id);
}

static void wait_thread_sendrecv(mpi_NN_exchange ntype) {
    for (int id = 0; id < 8; id++) {
        wait_thread_dir_done(ntype, id);
    }
    GPU_MPI_POSTSYNC();
}
static void wait_thread_sendrecv_dir(mpi_NN_exchange ntype, int id) {
    wait_thread_dir_done(ntype, id);
    GPU_MPI_POSTSYNC();
}

static void finalize_thread_sendrecv() {
    tpool_wait(tm);
    tpool_destroy(tm);
}

#endif
