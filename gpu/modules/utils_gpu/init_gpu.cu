/*******************************************************************************
*
* File init_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* GPU and MPI initialization, device selection, and communication topology.
*
* This module initializes and setup the MPI process topology used for nearest
* neighbor communications,and binds MPI ranks to GPU devices (and optionally
* to NUMA domains and CPU cores) in a way that preserves locality.
*
* All initialization is collective over MPI_COMM_WORLD. The geometry_gpu()
* function must be called on all ranks before any GPU kernels are launched
* or GPU based halo exchanges are used.
*
* static double comm_selftest_bw(char *s, char *r, size_t S, int partner, int ok, int tag, int warm, int meas)
*   Under COMM_SELFTEST, measure synchronized MPI_Sendrecv bandwidth for a
*   participating peer; report zero for a nonparticipant or invalid duration.
*
* static double comm_selftest_ib_linerate_GBs(void)
*   Under COMM_SELFTEST, read the largest InfiniBand port rate from sysfs.
*
* extern "C" void set_blk_nbr_lut_ptr(const blk_nbr_lut_entry *dptr)
*   Copy the device block-neighbor lookup-table pointer to its device symbol.
*
* template <int B0, int B1, int B2, int B3, int ic> static blk_nbr_lut_entry *build_and_copy_lut()
*   Build block-neighbor entries on the host and return the allocated device
*   table after a synchronous host-to-device copy. No MPI exchange occurs.
*
* mpi_topo_t get_mpi_topo(void)
*   Return the global MPI topology descriptor for GPU communication.
*   On success, returns the static mpi_topo_t structure 'topo', which holds:
*     topo.comm   : MPI_COMM_WORLD, used for nearest neighbor exchanges.
*     topo.dirs[] : neighbor ranks in the eight directions (+/- in each of
*                   the four lattice directions), indexed in the usual
*                   openQCD convention.
*     topo.snd_buf, topo.rcv_buf, topo.maxsize:
*                   pointers and buffer size for generic send and receive
*                   buffers used by GPU communication routines.
*
* void set_topo_buffers(void *snd, void *rcv, unsigned long int maxs)
*   Configure the generic send and receive buffers attached to the MPI topology
*   descriptor.
*
* hwloc_topology_t init_topology()
*   Initialize the hwloc topology object describing the hardware layout of
*   the current system (requires to be compile WITHHWLOC).
*
* static hwloc_bitmap_t physically_close_cpuset(hwloc_topology_t top, int lgpu_id)
*   Return the intersection of the calling thread's incoming CPU allocation
*   with the GPU-local CPU set. If locality is unavailable or the intersection
*   is empty, retain the incoming allocation. Never widen launcher binding.
*
* struct mpidet (mpi details)
*   This structure is used only when AFFINITYREPORT is defined. It stores
*   per-rank information for reporting CPU and GPU affinity:
*   - name       : processor name of the node.
*   - gpuid      : local GPU index assigned to the MPI rank on the node.
*   - cudagpuid  : CUDA device index as seen by the CUDA runtime.
*   - coreid     : CPU core on which the rank is running.
*   - match_cpu  : flag or core index indicating whether the rank is bound to
*                  a CPU that is part of the physically close cpuset for the
*                  chosen GPU.
*
* static void print_smt_per_numa(hwloc_topology_t ltopo)
*   For each NUMA node, prints one line per physical core:
*     core: pus=[...]
*   If a core has more than one PU, those PUs are SMT/hyperthread siblings.
*
* static void print_pus(hwloc_topology_t ltopo, hwloc_const_bitmap_t cpuset)
*   Prints OS indices of all PUs in cpuset.
*
* void mpi_init_gpu(int argc, char **argv)
*   Initialize MPI and basic thread settings for the GPU enabled simulation.
*   OpenMP parallelism is currently not used in the GPU enabled parts of
*   the code; therefore the number of OpenMP threads is forced to one.
*
* void geometry_gpu()
*   Initialize the GPU aware lattice geometry, communication topology, GPU
*   device selection, and optional CPU affinity, and print GPU device
*   properties. GPU-local process binding is limited to the incoming CPU mask
*   and checked. The thread pool subsequently pins its main and worker threads.
*
* mpi_init_gpu() must have been called previously on all ranks so that
* MPI is initialized and my_rank_gpu is set.
*
* geometry_gpu() requires CUDA-aware MPI. MPICH is checked with its runtime
* GPU-support query; Open MPI is checked with its extension support macro.
* An unsupported or unrecognized MPI configuration aborts before halo setup.
*
* All ranks must call geometry_gpu() collectively, since it performs
* collective MPI operations and global logging.
*******************************************************************************/

extern "C" {
#include "utils.h"
#include "flags.h"
#include "lattice.h"
}
#include "gpu.h"
#include "global.h"
#include "omp.h"
#include "banner.h"
#include <vector>
#include "gpu_geometry.cuh"
#include "utils_gpu.h"

#ifdef COMM_SELFTEST
#include <stdlib.h>
#include <stdio.h>
#include <dirent.h>

static double comm_selftest_bw(char *s, char *r, size_t S, int partner, int ok, int tag, int warm, int meas) {
    if (ok) {
        for (int i = 0; i < warm; i++) {
            MPI_Sendrecv(s, S, MPI_BYTE, partner, tag, r, S, MPI_BYTE, partner, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }
    cudaDeviceSynchronize();
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    if (ok) {
        for (int i = 0; i < meas; i++) {
            MPI_Sendrecv(s, S, MPI_BYTE, partner, tag, r, S, MPI_BYTE, partner, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }
    cudaDeviceSynchronize();
    double dt = MPI_Wtime() - t0;
    return (ok && dt > 0.0) ? (double)S * meas / dt / 1e9 : 0.0;
}
/* Here we try to get an hardware reference: max active InfiniBand port line rate from
 * /sys/class/infiniband/<dev>/ports/<p>/rate (one-way GB/s), 0 if unknown. */
static double comm_selftest_ib_linerate_GBs(void) {
    const char *base = "/sys/class/infiniband";
    DIR *d = opendir(base);
    if (d == nullptr) { return 0.0; }
    double best = 0.0;
    struct dirent *e;
    char path[512];
    while ((e = readdir(d)) != nullptr) {
        if (e->d_name[0] == '.') { continue; }
        for (int p = 1; p <= 2; p++) {
            snprintf(path, sizeof(path), "%s/%s/ports/%d/rate", base, e->d_name, p);
            FILE *f = fopen(path, "r");
            if (f == nullptr) { continue; }
            double gbps = 0.0;
            if (fscanf(f, "%lf", &gbps) == 1) {
                double gBs = gbps / 8.0;
                if (gBs > best) { best = gBs; }
            }
            fclose(f);
        }
    }
    closedir(d);
    return best;
}
#endif

static mpi_topo_t topo;
static int geometry_init = 0;

mpi_topo_t get_mpi_topo(void) {
    error_loc(geometry_init == 0, 1, "get_mpi_topo()", "Topology not initialized");
    return topo;
}

void set_topo_buffers(void *snd, void *rcv, unsigned long int maxs) {
    topo.snd_buf = snd;
    topo.rcv_buf = rcv;
    topo.maxsize = maxs;
}
extern "C" {
__device__ const blk_nbr_lut_entry *d_blk_nbr_lut = nullptr;
}
extern "C" void set_blk_nbr_lut_ptr(const blk_nbr_lut_entry *dptr) {
    cudaMemcpyToSymbol(d_blk_nbr_lut, &dptr, sizeof(dptr));
}

template <int B0, int B1, int B2, int B3, int ic> static blk_nbr_lut_entry *build_and_copy_lut() {
    constexpr int VBLK = B0 * B1 * B2 * B3;
    constexpr int VOL = VBLK / 2;

    std::vector<blk_nbr_lut_entry> h(VOL);

    for (int ix = 0; ix < VOL; ++ix) {
        unsigned m;
        int sites[9], x0;
        x0 = neighbor_blk_lex_eo<B0, B1, B2, B3, ic>(ix, sites, &m);

        h[ix].mask = m;
        for (int i = 0; i < 9; ++i) {
            h[ix].sites[i] = sites[i];
        }
        h[ix].x0 = (unsigned char)x0;
    }

    blk_nbr_lut_entry *dptr = nullptr;
    cudaMalloc(&dptr, VOL * sizeof(blk_nbr_lut_entry));
    cudaMemcpy(dptr, h.data(), VOL * sizeof(blk_nbr_lut_entry), cudaMemcpyHostToDevice);

    return dptr;
}

#ifdef WITHHWLOC
#include <hwloc.h>
#include <hwloc/cudart.h>
#include <utmpx.h>

static hwloc_topology_t topology = nullptr;

hwloc_topology_t init_topology() {
    int status = hwloc_topology_init(&topology);
    error_loc(status != 0, 1, "init_topology [init_gpu.cu]", "Cannot initialize CPU topology");
    status = hwloc_topology_set_flags(topology, HWLOC_TOPOLOGY_FLAG_IS_THISSYSTEM);
    error_loc(status != 0, 1, "init_topology [init_gpu.cu]", "Cannot configure CPU topology");
    status = hwloc_topology_load(topology);
    error_loc(status != 0, 1, "init_topology [init_gpu.cu]", "Cannot load CPU topology");
    return topology;
}

static hwloc_bitmap_t physically_close_cpuset(hwloc_topology_t top, int lgpu_id) {
    hwloc_bitmap_t cpuset = hwloc_bitmap_alloc();
    hwloc_bitmap_t incoming = hwloc_bitmap_alloc();
    error_loc(cpuset == nullptr || incoming == nullptr, 1, "physically_close_cpuset [init_gpu.cu]",
              "Cannot allocate CPU bitmaps");
    int status = hwloc_get_cpubind(top, incoming, HWLOC_CPUBIND_THREAD);
    error_loc(status != 0, 1, "physically_close_cpuset [init_gpu.cu]", "Cannot read launcher CPU allocation");
    status = hwloc_cudart_get_device_cpuset(top, lgpu_id, cpuset);
    if (status == 0) { hwloc_bitmap_and(cpuset, cpuset, incoming); }
    if (status != 0 || hwloc_bitmap_iszero(cpuset)) { hwloc_bitmap_copy(cpuset, incoming); }
    error_loc(hwloc_bitmap_iszero(cpuset), 1, "physically_close_cpuset [init_gpu.cu]", "Empty rank CPU allocation");
    hwloc_bitmap_free(incoming);
    return cpuset;
}

static void print_pus(hwloc_topology_t ltopo, hwloc_const_bitmap_t cpuset) {
    int first = 1, pu;
    hwloc_bitmap_foreach_begin(pu, cpuset) {
        hwloc_obj_t puobj = hwloc_get_pu_obj_by_os_index(ltopo, (unsigned)pu);
        if (!puobj) {
            message("Warning: PU %d in cpuset but not in hwloc topology\n", pu);
            continue;
        }
        if (!first) { message(","); }
        message("%u", puobj->os_index);
        first = 0;
    }
    hwloc_bitmap_foreach_end();
}

static void print_smt_per_numa(hwloc_topology_t ltopo) {
    int nnodes = hwloc_get_nbobjs_by_type(ltopo, HWLOC_OBJ_NUMANODE);

    for (int i = 0; i < nnodes; i++) {
        hwloc_obj_t n = hwloc_get_obj_by_type(ltopo, HWLOC_OBJ_NUMANODE, i);
        hwloc_const_bitmap_t node_cpuset = n->cpuset;
        if (!node_cpuset || hwloc_bitmap_iszero(node_cpuset)) { node_cpuset = n->parent->cpuset; }

        message("NUMA node %d:\n", i);

        hwloc_obj_t core = nullptr;
        while ((core = hwloc_get_next_obj_by_type(ltopo, HWLOC_OBJ_CORE, core)) != nullptr) {
            if (hwloc_bitmap_isincluded(core->cpuset, node_cpuset)) {
                int smt = hwloc_bitmap_weight(core->cpuset);
                message("  core: smt=%d pus=[", smt);
                print_pus(ltopo, core->cpuset);
                message("]\n");
            }
        }
        message("\n");
    }
}

struct mpidet {
    char name[250];
    int gpuid;
    int cudagpuid;
    int coreid;
    int match_cpu;
};

#endif
void mpi_init_gpu(int argc, char **argv) {
    int nrank;

    int k;
    for (k = 1; k < argc; k++) {
        if (strcmp(argv[k], "--git-diff") == 0) {
            openqcd_git_diff_report();
            exit(0);
        }
    }

#ifdef THREAD_NONBLOCKINGCOMMS
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);

    error_root(provided < MPI_THREAD_MULTIPLE, 1, "mpi_init_thread [utils.c]",
               "MPI_THREAD_MULTIPLE is not supported, you should not use THREAD_NONBLOCKINGCOMMS");
#else
    MPI_Init(&argc, &argv);
#endif

    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank_gpu);

    MPI_Comm_size(MPI_COMM_WORLD, &nrank);
    error_gpu(nrank != NPROC, 1, "mpi_init_gpu() [init_gpu.cu]", "Number of MPI ranks does not match NPROC");

    omp_set_num_threads(1);
    omp_set_dynamic(0);
    omp_set_nested(0);
}

void geometry_gpu() {
    int ndev, local_rank, local_size, numa_id;
    MPI_Comm local_comm;
    MPI_Info info;

    error_gpu(geometry_init == 1, 1, "geometry_gpu() [init_gpu.cu]", "geometry_gpu function already been invoked.\n");
    geometry_init = 1;

    geometry();

    static_assert((L0 % CBLK0 == 0) && (L1 % CBLK1 == 0) && (L2 % CBLK2 == 0) && (L3 % CBLK3 == 0),
                  "CBLKs have to divide the lattice");

#if defined(MPIX_GPU_SUPPORT_CUDA)
    int cuda_aware = 0;
    int query_status = MPIX_GPU_query_support(MPIX_GPU_SUPPORT_CUDA, &cuda_aware);
    error_gpu(query_status != MPI_SUCCESS, 1, "geometry_gpu() [init_gpu.cu]", "MPI CUDA-awareness query failed.\n");
    error_gpu(!cuda_aware, 1, "geometry_gpu() [init_gpu.cu]", "This MPI library does not have CUDA-aware support.\n");
    message("MPICH runtime CUDA-aware support enabled.\n");
#elif defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
    message("This MPI library has CUDA-aware support.\n");
#elif defined(MPIX_CUDA_AWARE_SUPPORT) && !MPIX_CUDA_AWARE_SUPPORT
    error_gpu(1 == 1, 1, "mpi_init_gpu() [init_gpu.cu]", "This MPI library does not have CUDA-aware support.\n");
#else
    error_gpu(1 == 1, 1, "mpi_init_gpu() [init_gpu.cu]", "This MPI library cannot determine if there is CUDA-aware support.\n");
#endif

#if defined(NONBLOCKINGCOMMS)
    message("Using NONBLOCKINGCOMMS for next neighbours communications.\n");
#elif defined(BLOCKINGCOMMS)
    message("Using BLOCKINGCOMMS for next neighbours communications.\n");
#elif defined(THREAD_NONBLOCKINGCOMMS)
    message("Using THREAD_NONBLOCKINGCOMMS for next neighbours communications.\n");
#else
    message("No specific setup for neighbours communications defined.\n \
      Using BLOCKINGCOMMS for next neighbours communications.\n");
#endif
    /* determine gpu id and affinity*/
    MPI_Info_create(&info);
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, my_rank_gpu, info, &local_comm);
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_size(local_comm, &local_size);

    MPI_Comm_free(&local_comm);
    MPI_Info_free(&info);

    cudaGetDeviceCount(&ndev);

    if (ndev > 1) {
        error_loc(local_size > ndev, 1, "geometry_gpu [init_gpu.cu]",
                  "The number of mpi processes per node is greater than the available gpu devices");
        cudaSetDevice(local_rank);
    } else {
        cudaSetDevice(0);
    }
    cudaGetDevice(&gpu_id);

    cudaDeviceGetAttribute(&numa_id, cudaDevAttrNumaId, gpu_id);
#if NPROC > 1
#ifdef WITHHWLOC

    int match = -1, i;
    int coreid;
    int np, nr, len;
    /* determine global com size */
    MPI_Comm_size(MPI_COMM_WORLD, &np);
    MPI_Comm_rank(MPI_COMM_WORLD, &nr);

    topology = init_topology();
    hwloc_bitmap_t cpuset = physically_close_cpuset(topology, gpu_id);
    int bind_status = hwloc_set_cpubind(topology, cpuset, HWLOC_CPUBIND_PROCESS | HWLOC_CPUBIND_STRICT);
    error_loc(bind_status != 0, 1, "geometry_gpu [init_gpu.cu]", "Cannot bind within the rank CPU allocation");
    coreid = sched_getcpu();

#ifdef AFFINITYREPORT

    print_smt_per_numa(topology);

    hwloc_bitmap_foreach_begin(i, cpuset) if (coreid == i) {
        match = coreid;
    }
    hwloc_bitmap_foreach_end();

    struct mpidet loc_mpi_details;
    struct mpidet glb_mpi_details[NPROC];

    loc_mpi_details.gpuid = local_rank;
    loc_mpi_details.coreid = coreid;
    loc_mpi_details.match_cpu = match;
    loc_mpi_details.cudagpuid = gpu_id;
    MPI_Get_processor_name(loc_mpi_details.name, &len);
    MPI_Gather(&loc_mpi_details, sizeof(mpidet) / sizeof(char), MPI_CHAR, glb_mpi_details, sizeof(mpidet) / sizeof(char),
               MPI_CHAR, 0, MPI_COMM_WORLD);
    message("-------------------\n");
    for (i = 0; i < np; i++) {
        message("MPI Global rank %d node name %s coreid %d gpu id %d of %d (according to cuda %d) numa_affine %d \n", i,
                glb_mpi_details[i].name, glb_mpi_details[i].coreid, glb_mpi_details[i].gpuid, ndev,
                glb_mpi_details[i].cudagpuid, glb_mpi_details[i].match_cpu);
    }

#endif
    hwloc_bitmap_free(cpuset);
#endif

    for (int k = 0; k < 4; k++) {
        topo.dirs[2 * k + 1] = npr[2 * k];
        topo.dirs[2 * k] = npr[2 * k + 1];
    }
    topo.comm = MPI_COMM_WORLD;

#ifdef COMM_SELFTEST
    {
        MPI_Comm sc;
        MPI_Info si;
        int ls, wr, ws;
        MPI_Info_create(&si);
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, my_rank_gpu, si, &sc);
        MPI_Comm_size(sc, &ls);
        MPI_Comm_rank(MPI_COMM_WORLD, &wr);
        MPI_Comm_size(MPI_COMM_WORLD, &ws);
        int *lw = (int *)malloc(ls * sizeof(int));
        MPI_Allgather(&wr, 1, MPI_INT, lw, 1, MPI_INT, sc);
        MPI_Comm_free(&sc);
        MPI_Info_free(&si);

        /* neighbour map + locality */
        int on_node = 0;
        char buf[256];
        int off = 0;
        for (int d = 0; d < 8; d++) {
            int nb = topo.dirs[d];
            if (nb == wr) {
                off += snprintf(buf + off, sizeof(buf) - off, " d%d:self", d);
                continue;
            }
            int local = 0;
            for (int j = 0; j < ls; j++) {
                if (lw[j] == nb) {
                    local = 1;
                    break;
                }
            }
            on_node += local;
            off += snprintf(buf + off, sizeof(buf) - off, " d%d:%s(%d)", d, local ? "NV" : "IB", nb);
        }
        int wmin = lw[0], wmax = lw[0];
        for (int j = 1; j < ls; j++) {
            if (lw[j] < wmin) { wmin = lw[j]; }
            if (lw[j] > wmax) { wmax = lw[j]; }
        }
        int contig = (wmax - wmin == ls - 1) ? 1 : 0;
        free(lw);
        int min_on = on_node, max_on = on_node, sum_on = on_node, all_contig = contig;
        MPI_Allreduce(MPI_IN_PLACE, &min_on, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &max_on, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &sum_on, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &all_contig, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

        /* bandwidth sweep: on-node (^1) vs off-node (^ls), device buffers */
        const size_t maxb = 4u * 1024u * 1024u;
        size_t sizes[] = { 16384, 65536, 262144, 1048576, 4194304 };
        const int ns = (int)(sizeof(sizes) / sizeof(sizes[0]));
        char *dsb = nullptr, *drb = nullptr;
        cudaMalloc(&dsb, maxb);
        cudaMalloc(&drb, maxb);
        cudaMemset(dsb, 1, maxb);
        int pnv = wr ^ 1, pib = wr ^ ls;
        int ok_nv = (pnv < ws), ok_ib = (pib < ws);
        double nv_halo = 0.0, nv_big = 0.0, ib_halo = 0.0, ib_big = 0.0;

        if (my_rank_gpu == 0) {
            message("COMM SELF-TEST ----------------------------------\n");
            message("[map]       node-local=%d  rank0:%s\n", ls, buf);
            message("[bwsweep]      size(B)     NVLink(GB/s)       IB(GB/s)\n");
        }
        for (int k = 0; k < ns; k++) {
            size_t S = sizes[k];
            double bnv = comm_selftest_bw(dsb, drb, S, pnv, ok_nv, 9, 10, 50);
            double bib = comm_selftest_bw(dsb, drb, S, pib, ok_ib, 10, 10, 50);
            if (my_rank_gpu == 0) { message("[bwsweep] %12lu  %14.2f  %14.2f\n", (unsigned long)S, bnv, bib); }
            if (S == 65536u) {
                nv_halo = bnv;
                ib_halo = bib;
            }
            if (S == maxb) {
                nv_big = bnv;
                ib_big = bib;
            }
        }
        cudaFree(dsb);
        cudaFree(drb);

        if (my_rank_gpu == 0) {
            double ib_ref = comm_selftest_ib_linerate_GBs();
            const double IB_EFF_OK = 0.50, IB_EFF_FAIL = 0.20, IB_ABS_OK = 15.0, IB_ABS_FAIL = 5.0, NV_OK = 40.0;
            double ib_frac = (ib_ref > 0.0) ? ib_big / ib_ref : 0.0;
            int loc_ok = (all_contig && min_on >= 2);
            int nv_ok = (nv_big >= NV_OK);
            int ib_ok = (ib_ref > 0.0) ? (ib_frac >= IB_EFF_OK) : (ib_big >= IB_ABS_OK);
            int ib_fail = (ib_ref > 0.0) ? (ib_frac < IB_EFF_FAIL) : (ib_big < IB_ABS_FAIL);

            message("[locality]  contiguous=%s  on-node/rank avg %.2f min %d max %d (of 8)  -> %s\n", all_contig ? "yes" : "no",
                    (double)sum_on / ws, min_on, max_on, loc_ok ? "PASS" : "WARN");
            if (!loc_ok) {
                message(
                    "            ACTION: use a block rank distribution and set NPROC*_BLK so on-node dims stay in the node (4 GPUs/node => expect >=2)\n");
            }
            message("[bw NVLink] eff@64kB=%.1f  achieved@4MB=%.1f GB/s  -> %s\n", nv_halo, nv_big, nv_ok ? "PASS" : "WARN");
            if (!nv_ok) { message("            ACTION: enable GPU peer-to-peer (NVLink) and check the rank->GPU binding\n"); }
            if (ib_ref > 0.0) {
                message("[bw IB]     eff@64kB=%.1f  achieved@4MB=%.1f GB/s | line=%.1f GB/s -> %.0f%% of line  -> %s\n",
                        ib_halo, ib_big, ib_ref, 100.0 * ib_frac, ib_fail ? "FAIL" : (ib_ok ? "PASS" : "WARN"));
            } else {
                message("[bw IB]     eff@64kB=%.1f  achieved@4MB=%.1f GB/s | line unknown  -> %s\n", ib_halo, ib_big,
                        ib_fail ? "FAIL" : (ib_ok ? "PASS" : "WARN"));
            }
            if (!ib_ok) {
                message("            ACTION: enable GPUDirect RDMA for GPU-resident buffers on this MPI/transport stack\n");
            }

            const char *verdict = ib_fail ? "FAIL" : ((loc_ok && nv_ok && ib_ok) ? "PASS" : "WARN");
            message("COMM-SELFTEST OVERALL: %s\n", verdict);
            message("END COMM SELF-TEST ----------------------------------\n");
        }
    }
#endif

    int faces[4] = { FACE0, FACE1, FACE2, FACE3 };
    int max_face = 0;
    for (int j = 0; j < 4; j++) {
        if (max_face < faces[j]) { max_face = faces[j]; }
    }

    init_gpu_communication();
#ifdef AFFINITYREPORT

    message("-------------------\n");
#endif
#endif

    struct cudaDeviceProp device_prop;
    int mem_clock, mem_bus_width, l2_cache_size, driver_version, runtime_version; /*Device properties*/
    int clock_khz = 0;
    int async_engines = 0, conc_kernels = 0;
    int timeout = 0;
    int cm = 0;

    auto dptr = build_and_copy_lut<SAPBS0, SAPBS1, SAPBS2, SAPBS3, 1>();
    set_blk_nbr_lut_ptr(dptr);

    const char *sComputeMode[] = {
        "Default (multiple host threads can use ::cudaSetDevice() with device simultaneously)",
        "Exclusive (only one host thread in one process is able to use ::cudaSetDevice() with this device)",
        "Prohibited (no host thread can use ::cudaSetDevice() with this device)",
        "Exclusive Process (many threads in one process is able to use ::cudaSetDevice() with this device)",
        "Unknown",
        nullptr
    };

    //  /*Print out the device info assume CUDART >= 4000*/

    cudaGetDeviceProperties(&device_prop, gpu_id);
    cudaDriverGetVersion(&driver_version);
    cudaRuntimeGetVersion(&runtime_version);
    cuDeviceGetAttribute(&mem_clock, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, gpu_id);
    cuDeviceGetAttribute(&mem_bus_width, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, gpu_id);
    cuDeviceGetAttribute(&l2_cache_size, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, gpu_id);
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, gpu_id);
    cudaDeviceGetAttribute(&async_engines, cudaDevAttrAsyncEngineCount, gpu_id);
    cudaDeviceGetAttribute(&conc_kernels, cudaDevAttrConcurrentKernels, gpu_id);
    cudaDeviceGetAttribute(&timeout, cudaDevAttrKernelExecTimeout, gpu_id);
    cudaDeviceGetAttribute(&cm, cudaDevAttrComputeMode, gpu_id);

    message("Device: %s\n", device_prop.name);
    message("CUDA Driver Version / Runtime Version: %d.%d / %d.%d\n", driver_version / 1000, driver_version % 100,
            runtime_version / 1000, runtime_version % 100);
    message("CUDA Capability Major/Minor version number: %d.%d\n", device_prop.major, device_prop.minor);

    message("Total amount of global memory: %.0f MB (%lluB)\n", (float)device_prop.totalGlobalMem / ((float)(1 << 20)),
            (unsigned long long)device_prop.totalGlobalMem);

    message("Multiprocessors: %d\n", device_prop.multiProcessorCount);

    message("GPU Clock Speed: %.2f GHz\n", clock_khz * 1e-6f);
    message("Memory Clock rate: %.3f Mhz\n", mem_clock * 1e-3f);
    message("Memory Bus Widht: %d-bit\n", mem_bus_width);
    message("L2 Cache Size: %dB\n", l2_cache_size);

    message("Max Texture dimension size (x,y,z): 1D=(%d), 2D=(%d,%d), 3D=(%d,%d,%d)\n", device_prop.maxTexture1D,
            device_prop.maxTexture2D[0], device_prop.maxTexture2D[1], device_prop.maxTexture3D[0], device_prop.maxTexture3D[1],
            device_prop.maxTexture3D[2]);

    message("Max Layered Texture dimension size (dim) x layers: 1D=(%d) x %d, 2D=(%d,%d) x %d\n",
            device_prop.maxTexture1DLayered[0], device_prop.maxTexture1DLayered[1], device_prop.maxTexture2DLayered[0],
            device_prop.maxTexture2DLayered[1], device_prop.maxTexture2DLayered[2]);

    message("Total amount of constant memory: %luB\n", device_prop.totalConstMem);
    message("Total amount of shared memory per block: %luB\n", device_prop.sharedMemPerBlock);
    message("Total number of register per block: %dB\n", device_prop.regsPerBlock);
    message("Warp size: %dB\n", device_prop.warpSize);
    // error_gpu(device_prop.warpSize != 32, 1, "init_gpu", "Error: warp size 32 assumed in global sum\n");
    message("Maximum number of threds per block: %d\n", device_prop.maxThreadsPerBlock);
    message("Maximum size of each dimension of a block (x,y,z): (%d,%d,%d)\n", device_prop.maxThreadsDim[0],
            device_prop.maxThreadsDim[1], device_prop.maxThreadsDim[2]);
    message("Maximum size of each dimension of a grid (x,y,z): (%d,%d,%d)\n", device_prop.maxGridSize[0],
            device_prop.maxGridSize[1], device_prop.maxGridSize[2]);

    message("Maximum memory pitch: %luB\n", device_prop.memPitch);
    message("Texture alignment: %luB\n", device_prop.textureAlignment);

    message("Concurrent copy and execution: %s with %d copy engine(s)\n", (async_engines > 0) ? "Yes" : "No", async_engines);

    message("Run time limit on kernels:                     %s\n", timeout ? "Yes" : "No");
    message("Integrated GPU sharing Host Memory:            %s\n", device_prop.integrated ? "Yes" : "No");
    message("Support host page-locked memory mapping:       %s\n", device_prop.canMapHostMemory ? "Yes" : "No");
    message("Concurrent kernel execution:                   %s\n", device_prop.concurrentKernels ? "Yes" : "No");
    message("Alignment requirement for Surfaces:            %s\n", device_prop.surfaceAlignment ? "Yes" : "No");
    message("Device has ECC support enabled:                %s\n", device_prop.ECCEnabled ? "Yes" : "No");
    message("Device is using TCC driver mode:               %s\n", device_prop.tccDriver ? "Yes" : "No");
    message("Device supports Unified Addressing (UVA):      %s\n", device_prop.unifiedAddressing ? "Yes" : "No");
    message("Device PCI Bus ID / PCI location ID:           %d / %d\n", device_prop.pciBusID, device_prop.pciDeviceID);
    message("Compute Mode:\n");
    message("  < %s >\n", sComputeMode[cm]);

    static_assert(L0 % (2 * DFLBS0) == 0, "Even number of DFL blocks expected 0");
    static_assert(L1 % (2 * DFLBS1) == 0, "Even number of DFL blocks expected 1");
    static_assert(L2 % (2 * DFLBS2) == 0, "Even number of DFL blocks expected 2");
    static_assert(L3 % (2 * DFLBS3) == 0, "Even number of DFL blocks expected 3");

    static_assert(L0 % (2 * SAPBS0) == 0, "Even number of SAP blocks expected 0");
    static_assert(L1 % (2 * SAPBS1) == 0, "Even number of SAP blocks expected 1");
    static_assert(L2 % (2 * SAPBS2) == 0, "Even number of SAP blocks expected 2");
    static_assert(L3 % (2 * SAPBS3) == 0, "Even number of SAP blocks expected 3");

#ifdef SU3_EULER_COMPRESSION
    message("Using SU3_EULER_COMPRESSION flag\n");
#elif defined(SU3_3RD_ROW_COMPRESSION)
    message("Using SU3_3RD_ROW_COMPRESSION flag\n");
#else
    message("Using no SU3 compression flag\n");
#endif

#ifdef DOUBLE_AW
    message("Using DOUBLE_AW implementation\n");
#endif
}
