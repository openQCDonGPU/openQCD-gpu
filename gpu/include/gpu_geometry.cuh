/*******************************************************************************
*
* File gpu_geometry.cuh
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C)  2020-2025 Antonio Rago, Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Routines to navigate the lattice on the device.
*
* The lattice is divided in cache blocks of size CBLK0*CBLK1*CBLK2*CBLK3.
*
* The global layout is even first.
*
*
* template<int B0,int B1> void index_lex_to_3d(int ix,int &x1,int &x2, int &x3)
*       Lexicographical index to coordinates in 3d
*       B0 and B1 are the second and third dimension (faster running)
*
*
* template<int B1,int B2,int B3> 
* void index_lex_to_4d(int ix,int &x0,int &x1,int &x2,int &x3)
*      Decompose a linear lexicographical index into 4 components with sizes in 
*      the second third and fourth dimension of B1,B2,B3, respectively.
*      
*
* int perp_plane_to_lex(int mu,int nu,int x[4])
*       In the (alpha-beta) plane perpendicular to the mu-nu plane, construct
*       lexicographical index from x[alpha] and x[beta].
*       The global lattice sizes L0,L1,L2,L3 are assumed.
*
* int surface_to_lex(int mu,int x0,int x1,int x2,int x3)
*       In the three volume in the mu direction, a lexicographical index
*       is constructed from the three coordinates (excluding x_mu). The 
*       global lattice sizes L0,L1,L2,L3 are assumed
*
*
* template<int B0,int B1,int B2,int B3>
* int index_global_to_lex_cb(int x0,int x1,int x2,int x3)
*       This is the central function defining the layout of the spinor fields.
*       The global L0xL1xL2xL3 lattice is decomposed with an even-first storage
*       using cache blocks of size B0xB1xB2xB3.
*
* 
* template <int mu, int fwd>  
* void surface_point(int ix, int &x0, int &x1, int &x2, int &x3)
*       Given a 1d index, create a point on the surface of the local lattice of 
*       mu is the 4d direction. If fwd=1, the point is created on the upper surface
*       at x_mu=L_mu-1, else at x_mu=0
*
*
* template <int B0, int B1, int B2, int B3>
* __device__ __forceinline__ int index_neighbor(int ix, int sites[9], unsigned *mask_loc)
*       Maps a cache-block site index to the global site and eight nearest
*       neighbours, returns its x0 coordinate, and clears direction bits at
*       MPI process boundaries.
*
* template <int B0, int B1, int B2, int B3>  int index_4d_to_lex_eo(int x0, int x1, int x2, int x3)
*       Given Cartesian coordinates x_i in a block with extends B_i, generate lexicographic,
*       even-first 1d index.
*  
* template <int B0, int B1, int B2, int B3>  int index_4d_to_blk_lex_eo(int x0, int x1, int x2, int x3)
*       Given Cartesian coordinates x_i in a lattice of dimension L_i and  blocks with extends B_i,
*        generate lexicographic index which is even-first in the blocks and even-first locally.
*
* template <int B0, int B1, int B2, int B3> void fixparity(int &x0, int &x1, int &x2, int &x3) 
*        Helper function for the case that the x0+x1+x2+x3 has the wrong parity. Move to the next
*        point in the lattice.
*        
* template <int B0, int B1, int B2, int B3> void index_4d_to_lex_eo_to_4d(int ix, int &x0, int &x1, int &x2, int &x3)
*        Inverse function to index_4d_to_lex_eo
*
* template <int B0, int B1, int B2, int B3> void index_blk_lex_eo_to_4d(int ix, int &x0, int &x1, int &x2, int &x3)
*        Inverse function to index_4d_to_blk_lex_eo
*
* template <int B0, int B1, int B2, int B3, int ic>
*    int neighbor_blk_lex_eo(int ix, int sites[9], unsigned *mask_loc)
* SS RENAMING?
* template <int B0, int B1, int B2, int B3>
*    int neighbor_blk_lex_eo_global(ptset_t set, int iy, int ix, int sites[9], unsigned *mask_loc)
*
* template <int B0, int B1, int B2, int B3>
* int neighbor_blk_lex_eo_global0(ptset_t set, int iy, int ix, bool &even)
*    For a lattice of size L_i decomposed into blocks of size B_i, lexicographic
*    even first block index iy and in block index ix are translated into the global
*    site index 
*
* template <int B0, int B1, int B2, int B3>
*     int neighbor_blk_lex_eo_global(ptset_t set, int iy, int ix, int sites[9], unsigned *mask_loc)
*
*    Same as neighbor_blk_lex_eo_global0(), but sites[0] gives the site referred to by (iy,ix) and
*    sites[1..8] the eight neighboring sites of the 4d lattice. The bitmask mask_loc gives 
*    whether they they are within the block or not.
*
*
*  __device__ static void dfl_surface_to_lex_eo(int eo, int mu, int ix, int &iy)
*       Converts a parity-selected deflation face index ix into the
*       corresponding even-odd deflation-volume index iy.
* 
* template <int B0, int B1, int B2, int B3, int ic>
* __device__ __forceinline__ void dfl_index_neighbor(int ib, int *sites, unsigned *mask_loc)
*       Returns the block site and eight nearest neighbours, clearing mask
*       bits for neighbours across MPI boundaries.
*
* template <int B0, int B1, int B2, int B3, int ic>
* __device__ __forceinline__ void dfl_index_neighbor_ifc(int ib, int ifc, int &site0, int &site_n, bool &on_bnd)
*       Maps a parity-selected deflation-block index and face to its local
*       site and nearest neighbour, flagging an MPI process boundary.
*
* template <int B0, int B1, int B2, int B3, int ic> __device__ __forceinline__ void dfl_index_blk_lex_to_lex(int ib, int &site0)
*       Maps a parity-selected deflation-block index to its local site.
*
* Using the above function, two specializations are defined
*   index_global() specializes index_4to1 it to globally defined cache block sizes 
*           CBLK0, CBLK1, CBLK2, CBLK3
*   index_nglobal() specializes index_neighbor it to globally defined cache block sizes 
*           CBLK0, CBLK1, CBLK2, CBLK3
*
*******************************************************************************/

#ifndef GPU_GEOMETRY_H
#define GPU_GEOMETRY_H

extern "C" {
#include "utils.h"
}
#include "data_gpu.h"
#include "global.h"

template <int B0, int B1> __device__ static void index_lex_to_3d(int ix, int &x1, int &x2, int &x3) {
    x1 = ix / (B0 * B1);
    ix = ix - x1 * B0 * B1;
    x2 = ix / B1;
    x3 = ix - x2 * B1;
}

template <int B1, int B2, int B3>
__device__ __host__ __inline__ void index_lex_to_4d(int ix, int &x0, int &x1, int &x2, int &x3) {
    x0 = ix / (B1 * B2 * B3);
    ix = ix - x0 * B1 * B2 * B3;
    x1 = ix / (B2 * B3);
    ix = ix - x1 * B2 * B3;
    x2 = ix / B3;
    x3 = ix - x2 * B3;
}

__device__ __host__ __inline__ int perp_plane_to_lex(int mu, int nu, int x[4]) {
    int alpha, beta;
    for (alpha = 0; alpha < 4; alpha++) {
        if (mu != alpha && nu != alpha) { break; }
    }
    for (beta = alpha + 1; beta < 4; beta++) {
        if (mu != beta && nu != beta) { break; }
    }

    if (beta == 1) {
        return x[alpha] * L1 + x[beta];
    } else if (beta == 2) {
        return x[alpha] * L2 + x[beta];
    } else if (beta == 3) {
        return x[alpha] * L3 + x[beta];
    }
    return -1;
}

__device__ __host__ __inline__ int surface_to_lex(int mu, int x0, int x1, int x2, int x3) {
    if (mu == 0) {
        return x1 * L2 * L3 + x2 * L3 + x3;
    } else if (mu == 1) {
        return x0 * L2 * L3 + x2 * L3 + x3;
    } else if (mu == 2) {
        return x0 * L1 * L3 + x1 * L3 + x3;
    } else if (mu == 3) {
        return x0 * L1 * L2 + x1 * L2 + x2;
    }
    return -1;
}

template <int B0, int B1, int B2, int B3>
__device__ __host__ __forceinline__ int index_global_to_lex_cb(int x0, int x1, int x2, int x3) {
    // assumes L1,L2,L3,VOLUME are compile-time constants (macros)
    constexpr int NB1 = L1 / B1;
    constexpr int NB2 = L2 / B2;
    constexpr int NB3 = L3 / B3;

    // parity: eo=1 for even sites
    const int eo = (((x0 + x1 + x2 + x3) & 1) ^ 1);

    const int ib0 = x0 / B0;
    const int ib1 = x1 / B1;
    const int ib2 = x2 / B2;
    const int ib3 = x3 / B3;

    // base block offset
    int iy = (B0 * B1 * B2 * B3) * (ib0 * (NB1 * NB2 * NB3) + ib1 * (NB2 * NB3) + ib2 * NB3 + ib3);

    // intra-block coords
    x0 -= ib0 * B0;
    x1 -= ib1 * B1;
    x2 -= ib2 * B2;
    x3 -= ib3 * B3;

    iy += x0 * (B1 * B2 * B3) + x1 * (B2 * B3) + x2 * B3 + x3;

    // even/odd storage
    const int iyhalf = (iy >> 1);
    return eo ? iyhalf : (iyhalf + (VOLUME >> 1));
}

#define index_global index_global_to_lex_cb<CBLK0, CBLK1, CBLK2, CBLK3>
#define index_global_inv index_blk_lex_eo_to_4d<CBLK0, CBLK1, CBLK2, CBLK3>

template <int mu, int fwd> static __device__ void surface_point(int ix, int &x0, int &x1, int &x2, int &x3) {
    if constexpr (fwd == 1) {
        if constexpr (mu == 0) {
            x0 = L0 - 1;
            index_lex_to_3d<L2, L3>(ix, x1, x2, x3);
        } else if constexpr (mu == 1) {
            x1 = L1 - 1;
            index_lex_to_3d<L2, L3>(ix, x0, x2, x3);
        } else if constexpr (mu == 2) {
            x2 = L2 - 1;
            index_lex_to_3d<L1, L3>(ix, x0, x1, x3);
        } else {
            x3 = L3 - 1;
            index_lex_to_3d<L1, L2>(ix, x0, x1, x2);
        }
    } else {
        if constexpr (mu == 0) {
            x0 = 0;
            x1 = ix / (L2 * L3);
            ix = ix - x1 * L2 * L3;
            x2 = ix / L3;
            x3 = ix - x2 * L3;

        } else if constexpr (mu == 1) {
            x0 = ix / (L2 * L3);
            x1 = 0;
            ix = ix - x0 * L2 * L3;
            x2 = ix / L3;
            x3 = ix - x2 * L3;
        } else if constexpr (mu == 2) {
            x0 = ix / (L1 * L3);
            ix = ix - x0 * L1 * L3;
            x1 = ix / L3;
            x2 = 0;
            x3 = ix - x1 * L3;
        } else {
            x0 = ix / (L1 * L2);
            ix = ix - x0 * L1 * L2;
            x1 = ix / L2;
            x2 = ix - x1 * L2;
            x3 = 0;
        }
    }
}

template <int B0, int B1, int B2, int B3>
__device__ __forceinline__ int index_neighbor(int ix, int sites[9], unsigned *mask_loc) {
    int x0, x1, x2, x3, y0, y1, y2, y3, iy;
    *mask_loc = 511;

    iy = ix / (B0 * B1 * B2 * B3);
    ix -= iy * B0 * B1 * B2 * B3;

    index_lex_to_4d<L1 / B1, L2 / B2, L3 / B3>(iy, y0, y1, y2, y3);
    index_lex_to_4d<B1, B2, B3>(ix, x0, x1, x2, x3);

    x0 += y0 * B0;
    x1 += y1 * B1;
    x2 += y2 * B2;
    x3 += y3 * B3;

#if NPROC0 > 1
    if (x0 == L0 - 1) { *mask_loc &= ~DIR0; }
    if (x0 == 0) { *mask_loc &= ~DIR1; }
#endif
#if NPROC1 > 1
    if (x1 == L1 - 1) { *mask_loc &= ~DIR2; }
    if (x1 == 0) { *mask_loc &= ~DIR3; }
#endif
#if NPROC2 > 1
    if (x2 == L2 - 1) { *mask_loc &= ~DIR4; }
    if (x2 == 0) { *mask_loc &= ~DIR5; }
#endif
#if NPROC3 > 1
    if (x3 == L3 - 1) { *mask_loc &= ~DIR6; }
    if (x3 == 0) { *mask_loc &= ~DIR7; }
#endif

    if (!((x0 + x1 + x2 + x3) & 1)) { *mask_loc ^= (1UL << 8); /* 0 : even 1 : odd */ }

    sites[0] = index_global(x0, x1, x2, x3);
    sites[1] = index_global((x0 + 1) % L0, x1, x2, x3);
    sites[2] = index_global((x0 - 1 + L0) % L0, x1, x2, x3);
    sites[3] = index_global(x0, (x1 + 1) % L1, x2, x3);
    sites[4] = index_global(x0, (x1 - 1 + L1) % L1, x2, x3);
    sites[5] = index_global(x0, x1, (x2 + 1) % L2, x3);
    sites[6] = index_global(x0, x1, (x2 - 1 + L2) % L2, x3);
    sites[7] = index_global(x0, x1, x2, (x3 + 1) % L3);
    sites[8] = index_global(x0, x1, x2, (x3 - 1 + L3) % L3);

    return x0;
}

#define index_nglobal index_neighbor<CBLK0, CBLK1, CBLK2, CBLK3>

template <int B0, int B1, int B2, int B3>
__device__ __host__ __forceinline__ int index_4d_to_lex_eo(int x0, int x1, int x2, int x3) {
    int ix = (x0 * B1 * B2 * B3 + x1 * B2 * B3 + x2 * B3 + x3) / 2;

    if ((x0 + x1 + x2 + x3) % 2 != 0) { ix += B0 * B1 * B2 * B3 / 2; }
    return ix;
}

template <int B0, int B1, int B2, int B3>
__device__ __host__ __forceinline__ int index_4d_to_blk_lex_eo(int x0, int x1, int x2, int x3) {
    const int y0 = x0 / B0;
    const int y1 = x1 / B1;
    const int y2 = x2 / B2;
    const int y3 = x3 / B3;
    int ib = index_4d_to_lex_eo<L0 / B0, L1 / B1, L2 / B2, L3 / B3>(y0, y1, y2, y3);
    return ib * B0 * B1 * B2 * B3 + index_4d_to_lex_eo<B0, B1, B2, B3>(x0 - y0 * B0, x1 - y1 * B1, x2 - y2 * B2, x3 - y3 * B3);
}

template <int B0, int B1, int B2, int B3>
__device__ __host__ __forceinline__ void fixparity(int &x0, int &x1, int &x2, int &x3) {
    x3++;
    if (x3 == B3) {
        x3 = 0;
        x2++;
        if (x2 == B2) {
            x2 = 0;
            x1++;
            if (x1 == B1) {
                x1 = 0;
                x0++;
            }
        }
    }
}

template <int B0, int B1, int B2, int B3>
__device__ __host__ __forceinline__ void index_4d_to_lex_eo_to_4d(int ix, int &x0, int &x1, int &x2, int &x3) {
    if (ix < B0 * B1 * B2 * B3 / 2) /*even*/
    {
        ix *= 2;
        index_lex_to_4d<B1, B2, B3>(ix, x0, x1, x2, x3);
        if ((x0 + x1 + x2 + x3) % 2 == 1) { fixparity<B0, B1, B2, B3>(x0, x1, x2, x3); }
    } else {
        ix = (ix - B0 * B1 * B2 * B3 / 2) * 2;
        index_lex_to_4d<B1, B2, B3>(ix, x0, x1, x2, x3);

        if ((x0 + x1 + x2 + x3) % 2 == 0) { fixparity<B0, B1, B2, B3>(x0, x1, x2, x3); }
    }
}

template <int B0, int B1, int B2, int B3>
__device__ __host__ __forceinline__ void index_blk_lex_eo_to_4d(int ix, int &x0, int &x1, int &x2, int &x3) {
    int y0, y1, y2, y3;
    int ib = ix / (B0 * B1 * B2 * B3);

    ix -= ib * (B0 * B1 * B2 * B3);

    index_4d_to_lex_eo_to_4d<L0 / B0, L1 / B1, L2 / B2, L3 / B3>(ib, y0, y1, y2, y3);
    index_4d_to_lex_eo_to_4d<B0, B1, B2, B3>(ix, x0, x1, x2, x3);
    x0 += y0 * B0;
    x1 += y1 * B1;
    x2 += y2 * B2;
    x3 += y3 * B3;
}

template <int B0, int B1, int B2, int B3, int ic>
__device__ __host__ __forceinline__ int neighbor_blk_lex_eo(int ix, int sites[9], unsigned *mask_loc) {
    int x0, x1, x2, x3;
    *mask_loc = 511;
    int ix0 = ix;

    if (ic) {
        index_4d_to_lex_eo_to_4d<B0, B1, B2, B3>(ix + B0 * B1 * B2 * B3 / 2, x0, x1, x2, x3);
    } else {
        index_4d_to_lex_eo_to_4d<B0, B1, B2, B3>(ix, x0, x1, x2, x3);
    }

    if (x0 == B0 - 1) { *mask_loc &= ~DIR0; }
    if (x0 == 0) { *mask_loc &= ~DIR1; }
    if (x1 == B1 - 1) { *mask_loc &= ~DIR2; }
    if (x1 == 0) { *mask_loc &= ~DIR3; }
    if (x2 == B2 - 1) { *mask_loc &= ~DIR4; }
    if (x2 == 0) { *mask_loc &= ~DIR5; }
    if (x3 == B3 - 1) { *mask_loc &= ~DIR6; }
    if (x3 == 0) { *mask_loc &= ~DIR7; }

    ix0 = x0 * B1 * B2 * B3 + x1 * B2 * B3 + x2 * B3 + x3;
    sites[0] = ix0 / 2;
    sites[1] = (ix0 + B1 * B2 * B3) / 2;
    sites[2] = (ix0 - B1 * B2 * B3) / 2;
    sites[3] = (ix0 + B2 * B3) / 2;
    sites[4] = (ix0 - B2 * B3) / 2;
    sites[5] = (ix0 + B3) / 2;
    sites[6] = (ix0 - B3) / 2;
    sites[7] = (ix0 + 1) / 2;
    sites[8] = (ix0 - 1) / 2;

    if constexpr (ic == 0) {
        for (int i = 1; i < 9; i++) {
            sites[i] += B0 * B1 * B2 * B3 / 2;
        }
    } else {
        sites[0] += B0 * B1 * B2 * B3 / 2;
    }
    return x0;
}

/*
 *
 * Various index functions
 *
 



template <int B0, int B1, int B2, int B3>
__device__ __forceinline__ void index_plaq(int iy, int ix, int sites[5], unsigned *mask_loc) {
    int x[4], y[4];
    *mask_loc = 0x0;

    y[0] = iy / (L1 / B1 * L2 / B2 * L3 / B3);
    iy = iy - y[0] * (L1 / B1 * L2 / B2 * L3 / B3);
    y[1] = iy / (L2 / B2 * L3 / B3);
    iy = iy - y[1] * (L2 / B2 * L3 / B3);
    y[2] = iy / (L3 / B3);
    y[3] = iy - y[2] * (L3 / B3);

    x[0] = ix / (B1 * B2 * B3);
    ix = ix - x[0] * B1 * B2 * B3;
    x[1] = ix / (B2 * B3);
    ix = ix - x[1] * B2 * B3;
    x[2] = ix / (B3);
    x[3] = ix - x[2] * B3;

    x[0] += y[0] * B0;
    x[1] += y[1] * B1;
    x[2] += y[2] * B2;
    x[3] += y[3] * B3;

    sites[0] = index_global(x[0], x[1], x[2], x[3]);

#if NPROC0 == 1
    sites[1] = index_global((x[0] + 1) % L0, x[1], x[2], x[3]);
#else
    if (x[0] == L0 - 1) {
        *mask_loc ^= DIR0;
        sites[1] = x[1] * L2 * L3 + x[2] * L3 + x[3] + VOLUME;
    } else {
        sites[1] = index_global((x[0] + 1), x[1], x[2], x[3]);
    }
#endif

#if NPROC1 == 1
    sites[2] = index_global(x[0], (x[1] + 1) % L1, x[2], x[3]);
#else
    if (x[1] == L1 - 1) {
        sites[2] = x[0] * L2 * L3 + x[2] * L3 + x[3] + VOLUME;
    } else {
        sites[2] = index_global(x[0], (x[1] + 1) % L1, x[2], x[3]);
    }
#endif

#if NPROC2 == 1
    sites[3] = index_global(x[0], x[1], (x[2] + 1) % L2, x[3]);
#else
    if (x[2] == L2 - 1) {
        sites[3] = x[0] * L1 * L3 + x[1] * L3 + x[3] + VOLUME;
    } else {
        sites[3] = index_global(x[0], x[1], x[2] + 1, x[3]);
    }
#endif

#if NPROC3 == 1
    sites[4] = index_global(x[0], x[1], x[2], (x[3] + 1) % L3);
#else
    if (x[3] == L3 - 1) {
        sites[4] = x[0] * L1 * L2 + x[1] * L2 + x[2] + VOLUME;
    } else {
        sites[4] = index_global(x[0], x[1], x[2], x[3] + 1);
    }
#endif
}
*/

template <int B0, int B1, int B2, int B3>
__device__ __forceinline__ int neighbor_blk_lex_eo_global0(ptset_t set, int iy, int ix, bool &even) {
    int x0, x1, x2, x3, y0, y1, y2, y3;
    constexpr int NB0 = L0 / B0;
    constexpr int NB1 = L1 / B1;
    constexpr int NB2 = L2 / B2;
    constexpr int NB3 = L3 / B3;

    if (set == ODD_PTS) { iy += NB0 * NB1 * NB2 * NB3 / 2; }

    index_4d_to_lex_eo_to_4d<NB0, NB1, NB2, NB3>(iy, y0, y1, y2, y3);
    index_lex_to_4d<B1, B2, B3>(ix, x0, x1, x2, x3);
    x0 += y0 * B0;
    x1 += y1 * B1;
    x2 += y2 * B2;
    x3 += y3 * B3;

    if ((x0 + x1 + x2 + x3) % 2 == 0) {
        even = true;
    } else {
        even = false;
    }

    return index_global(x0, x1, x2, x3);
}

template <int B0, int B1, int B2, int B3>
__device__ __forceinline__ int neighbor_blk_lex_eo_global(ptset_t set, int iy, int ix, int sites[9], unsigned *mask_loc) {
    int x0, x1, x2, x3, y0, y1, y2, y3;
    constexpr int NB0 = L0 / B0;
    constexpr int NB1 = L1 / B1;
    constexpr int NB2 = L2 / B2;
    constexpr int NB3 = L3 / B3;
    *mask_loc = 511;

    if (set == ODD_PTS) { iy += NB0 * NB1 * NB2 * NB3 / 2; }

    index_4d_to_lex_eo_to_4d<NB0, NB1, NB2, NB3>(iy, y0, y1, y2, y3);
    index_lex_to_4d<B1, B2, B3>(ix, x0, x1, x2, x3);

    if (x0 == B0 - 1) { *mask_loc &= ~DIR0; }
    if (x0 == 0) { *mask_loc &= ~DIR1; }
    if (x1 == B1 - 1) { *mask_loc &= ~DIR2; }
    if (x1 == 0) { *mask_loc &= ~DIR3; }
    if (x2 == B2 - 1) { *mask_loc &= ~DIR4; }
    if (x2 == 0) { *mask_loc &= ~DIR5; }
    if (x3 == B3 - 1) { *mask_loc &= ~DIR6; }
    if (x3 == 0) { *mask_loc &= ~DIR7; }

    x0 += y0 * B0;
    x1 += y1 * B1;
    x2 += y2 * B2;
    x3 += y3 * B3;
    if (!((x0 + x1 + x2 + x3) & 1)) { *mask_loc &= ~(1UL << 8); }

    sites[0] = index_global(x0, x1, x2, x3);
    sites[1] = index_global((x0 + 1) % L0, x1, x2, x3);
    sites[2] = index_global((x0 - 1 + L0) % L0, x1, x2, x3);
    sites[3] = index_global(x0, (x1 + 1) % L1, x2, x3);
    sites[4] = index_global(x0, (x1 - 1 + L1) % L1, x2, x3);
    sites[5] = index_global(x0, x1, (x2 + 1) % L2, x3);
    sites[6] = index_global(x0, x1, (x2 - 1 + L2) % L2, x3);
    sites[7] = index_global(x0, x1, x2, (x3 + 1) % L3);
    sites[8] = index_global(x0, x1, x2, (x3 - 1 + L3) % L3);
    return x0;
}

__device__ static void dfl_surface_to_lex_eo(int eo, int mu, int ix, int &iy) {
    int x1, x2, x3;
    if (mu == 0) {
        index_lex_to_3d<DFLB2, DFLB3>(2 * ix, x1, x2, x3);
        if ((x1 + x2 + x3) % 2 != eo) { index_lex_to_3d<DFLB2, DFLB3>(2 * ix + 1, x1, x2, x3); }
        iy = (x1 * DFLB2 * DFLB3 + x2 * DFLB3 + x3);
    } else if (mu == 1) {
        index_lex_to_3d<DFLB2, DFLB3>(2 * ix, x1, x2, x3);
        if ((x1 + x2 + x3 + DFLB0 - 1) % 2 != eo) { index_lex_to_3d<DFLB2, DFLB3>(2 * ix + 1, x1, x2, x3); }
        iy = ((DFLB0 - 1) * DFLB1 * DFLB2 * DFLB3 + x1 * DFLB2 * DFLB3 + x2 * DFLB3 + x3);
    } else if (mu == 2) {
        index_lex_to_3d<DFLB2, DFLB3>(2 * ix, x1, x2, x3);
        if ((x1 + x2 + x3) % 2 != eo) { index_lex_to_3d<DFLB2, DFLB3>(2 * ix + 1, x1, x2, x3); }
        iy = (x1 * DFLB1 * DFLB2 * DFLB3 + x2 * DFLB3 + x3);
    } else if (mu == 3) {
        index_lex_to_3d<DFLB2, DFLB3>(2 * ix, x1, x2, x3);
        if ((x1 + x2 + x3 + DFLB1 - 1) % 2 != eo) { index_lex_to_3d<DFLB2, DFLB3>(2 * ix + 1, x1, x2, x3); }
        iy = (x1 * DFLB1 * DFLB2 * DFLB3 + (DFLB1 - 1) * DFLB2 * DFLB3 + x2 * DFLB3 + x3);
    } else if (mu == 4) {
        index_lex_to_3d<DFLB1, DFLB3>(2 * ix, x1, x2, x3);
        if ((x1 + x2 + x3) % 2 != eo) { index_lex_to_3d<DFLB1, DFLB3>(2 * ix + 1, x1, x2, x3); }
        iy = (x1 * DFLB1 * DFLB2 * DFLB3 + x2 * DFLB2 * DFLB3 + x3);
    } else if (mu == 5) {
        index_lex_to_3d<DFLB1, DFLB3>(2 * ix, x1, x2, x3);
        if ((x1 + x2 + x3 + DFLB2 - 1) % 2 != eo) { index_lex_to_3d<DFLB1, DFLB3>(2 * ix + 1, x1, x2, x3); }
        iy = (x1 * DFLB1 * DFLB2 * DFLB3 + x2 * DFLB2 * DFLB3 + (DFLB2 - 1) * DFLB3 + x3);
    } else if (mu == 6) {
        index_lex_to_3d<DFLB1, DFLB2>(2 * ix, x1, x2, x3);
        if ((x1 + x2 + x3) % 2 != eo) { index_lex_to_3d<DFLB1, DFLB2>(2 * ix + 1, x1, x2, x3); }
        iy = (x1 * DFLB1 * DFLB2 * DFLB3 + x2 * DFLB2 * DFLB3 + x3 * DFLB3);
    } else if (mu == 7) {
        index_lex_to_3d<DFLB1, DFLB2>(2 * ix, x1, x2, x3);
        if ((x1 + x2 + x3 + DFLB3 - 1) % 2 != eo) { index_lex_to_3d<DFLB1, DFLB2>(2 * ix + 1, x1, x2, x3); }
        iy = (x1 * DFLB1 * DFLB2 * DFLB3 + x2 * DFLB2 * DFLB3 + x3 * DFLB3 + DFLB3 - 1);
    }
    iy = iy / 2;
}

template <int B0, int B1, int B2, int B3, int ic>
__device__ __forceinline__ void dfl_index_neighbor(int ib, int *sites, unsigned *mask_loc) {
    constexpr int shift = (B0 * B1 * B2 * B3) / 2;
    int y0, y1, y2, y3;
    *mask_loc = 511;

    index_4d_to_lex_eo_to_4d<B0, B1, B2, B3>(ib + shift * ic, y0, y1, y2, y3);

#if NPROC0 > 1
    if (y0 == B0 - 1) { *mask_loc &= ~DIR1; }
    if (y0 == 0) { *mask_loc &= ~DIR0; }
#endif
#if NPROC1 > 1
    if (y1 == B1 - 1) { *mask_loc &= ~DIR3; }
    if (y1 == 0) { *mask_loc &= ~DIR2; }
#endif
#if NPROC2 > 1
    if (y2 == B2 - 1) { *mask_loc &= ~DIR5; }
    if (y2 == 0) { *mask_loc &= ~DIR4; }
#endif
#if NPROC3 > 1
    if (y3 == B3 - 1) { *mask_loc &= ~DIR7; }
    if (y3 == 0) { *mask_loc &= ~DIR6; }
#endif

    sites[0] = (y0 * B1 * B2 * B3 + (y1)*B2 * B3 + y2 * B3 + y3) / 2 + ic * shift;

    sites[1] = (((y0 + B0 - 1) % B0) * B1 * B2 * B3 + y1 * B2 * B3 + y2 * B3 + y3) / 2 + (1 - ic) * shift;
    sites[2] = (((y0 + 1) % B0) * B1 * B2 * B3 + y1 * B2 * B3 + y2 * B3 + y3) / 2 + (1 - ic) * shift;

    sites[3] = (y0 * B1 * B2 * B3 + ((y1 + B1 - 1) % B1) * B2 * B3 + y2 * B3 + y3) / 2 + (1 - ic) * shift;
    sites[4] = (y0 * B1 * B2 * B3 + ((y1 + 1) % B1) * B2 * B3 + y2 * B3 + y3) / 2 + (1 - ic) * shift;

    sites[5] = (y0 * B1 * B2 * B3 + y1 * B2 * B3 + ((y2 + B2 - 1) % B2) * B3 + y3) / 2 + (1 - ic) * shift;
    sites[6] = (y0 * B1 * B2 * B3 + y1 * B2 * B3 + ((y2 + 1) % B2) * B3 + y3) / 2 + (1 - ic) * shift;

    sites[7] = (y0 * B1 * B2 * B3 + y1 * B2 * B3 + y2 * B3 + ((y3 + B3 - 1) % B3)) / 2 + (1 - ic) * shift;
    sites[8] = (y0 * B1 * B2 * B3 + y1 * B2 * B3 + y2 * B3 + ((y3 + 1) % B3)) / 2 + (1 - ic) * shift;
}

template <int B0, int B1, int B2, int B3, int ic>
__device__ __forceinline__ void dfl_index_neighbor_ifc(int ib, int ifc, int &site0, int &site_n, bool &on_bnd) {
    constexpr int shift = (B0 * B1 * B2 * B3) / 2;
    int y0, y1, y2, y3;

    index_4d_to_lex_eo_to_4d<B0, B1, B2, B3>(ib + shift * ic, y0, y1, y2, y3);

    site0 = (y0 * B1 * B2 * B3 + y1 * B2 * B3 + y2 * B3 + y3) / 2 + ic * shift;
    on_bnd = false;
    if (ifc == 0) {
        site_n = (((y0 - 1 + B0) % B0) * B1 * B2 * B3 + y1 * B2 * B3 + y2 * B3 + y3) / 2 + (1 - ic) * shift;
        if constexpr (NPROC0 > 1) {
            if (y0 == 0) { on_bnd = true; }
        }
    } else if (ifc == 1) {
        site_n = (((y0 + 1) % B0) * B1 * B2 * B3 + y1 * B2 * B3 + y2 * B3 + y3) / 2 + (1 - ic) * shift;
        if constexpr (NPROC0 > 1) {
            if (y0 == B0 - 1) { on_bnd = true; }
        }
    } else if (ifc == 2) {
        site_n = (y0 * B1 * B2 * B3 + ((y1 - 1 + B1) % B1) * B2 * B3 + y2 * B3 + y3) / 2 + (1 - ic) * shift;
        if constexpr (NPROC1 > 1) {
            if (y1 == 0) { on_bnd = true; }
        }
    } else if (ifc == 3) {
        site_n = (y0 * B1 * B2 * B3 + ((y1 + 1) % B1) * B2 * B3 + y2 * B3 + y3) / 2 + (1 - ic) * shift;
        if constexpr (NPROC1 > 1) {
            if (y1 == B1 - 1) { on_bnd = true; }
        }
    } else if (ifc == 4) {
        site_n = (y0 * B1 * B2 * B3 + y1 * B2 * B3 + ((y2 - 1 + B2) % B2) * B3 + y3) / 2 + (1 - ic) * shift;
        if constexpr (NPROC2 > 1) {
            if (y2 == 0) { on_bnd = true; }
        }
    } else if (ifc == 5) {
        site_n = (y0 * B1 * B2 * B3 + y1 * B2 * B3 + ((y2 + 1) % B2) * B3 + y3) / 2 + (1 - ic) * shift;
        if constexpr (NPROC2 > 1) {
            if (y2 == B2 - 1) { on_bnd = true; }
        }
    } else if (ifc == 6) {
        site_n = (y0 * B1 * B2 * B3 + y1 * B2 * B3 + y2 * B3 + ((y3 - 1 + B3) % B3)) / 2 + (1 - ic) * shift;
        if constexpr (NPROC3 > 1) {
            if (y3 == 0) { on_bnd = true; }
        }
    } else if (ifc == 7) {
        site_n = (y0 * B1 * B2 * B3 + y1 * B2 * B3 + y2 * B3 + ((y3 + 1)) % B3) / 2 + (1 - ic) * shift;
        if constexpr (NPROC3 > 1) {
            if (y3 == B3 - 1) { on_bnd = true; }
        }
    }
}

template <int B0, int B1, int B2, int B3, int ic> __device__ __forceinline__ void dfl_index_blk_lex_to_lex(int ib, int &site0) {
    constexpr int shift = (B0 * B1 * B2 * B3) / 2;
    int y0, y1, y2, y3;

    index_4d_to_lex_eo_to_4d<B0, B1, B2, B3>(ib + shift * ic, y0, y1, y2, y3);

    site0 = (y0 * B1 * B2 * B3 + y1 * B2 * B3 + y2 * B3 + y3) / 2 + ic * shift;
}

#endif
