/*******************************************************************************
*
* File access_gpu.cuh
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* GPU routines implemented in this file.
*
* FUNCTIONS FOR SU(3) MATRICES
*
* template <typename TF, typename TR, int vol=VOLUME>
* void loadSU3T(const int iy, const TF *__restrict__ dlinks,
*                                                 TR *__restrict__ link)
*.    load link with global index iy from field dlinks into link.
*.    Assumes vol array size.
*
* void loadSU3(const int iy, const su3_field *__restrict__ dlinks,
*                                                su3 *__restrict__ link)
*.    Specialization of loadSU3T to single precision and VOLUME array size
*
* template <int vol=VOLUME>
* void loadSU3_dble(const int iy, 
*        const su3_field_dble *__restrict__ dlinks, su3_dble *__restrict__ link)
*
*.     Load double SU(3) matrices with vol spaced elements, default VOLUME.
*
*
* void loadLinksSAP(const int iy, su3_field *__restrict__ dlinks[], 
*                                                   su3 __restrict__ links[8]) 
*    
*      Loads the eight links associated to the odd site iy. Used in the SAP 
*.                                                                block solvers
*
* template <int stride=VOLUME>
* void loadSU3_dble(const int iy, const su3_field_dble *dlinks, su3_dble *link) 
*
*      Load double SU(3) matrices, field of size stride defaults to VOLUME
*
*   
* template <typename TF, typename TS, int vol>
* __host__ static void negativeSU3(const int iy, TF *__restrict__ dlinks)
*
*.      Multiply su3 matrix by -1
*
* template <typename TF, typename TS, int vol=VOLUME>
*  static void setSU3T(const int iy, TF *__restrict__ dlinks,
*                                                            const TS *__restrict__ link)
*
*.     Write SU(3) matrix link into dlinks, site index iy. array size is vol
*
*
* template <int vol=VOLUME>
*  void setSU3_dble(const int iy, su3_field_dble *dlinks, const su3_dble *link)
*
*.     Write double SU(3) matrix link into dlinks, site index iy. array size vol
*      defaults to VOLUME
*
*
* template <int vol=VOLUME>
* void setSU3(const int iy, su3_field *__restrict__ dlinks, const su3 *__restrict__ link) 
*
*
*      Write single precSU(3) matrix link into dlinks, site index iy. array size is vol
*
*
* template <typename TF, typename TR, int stride1, int stride2>
* void copySU3T(const int iy, TF *__restrict__ linkin, const int ix,
*                                                      TR *__restrict__ linkout)
*
*    Assign SU(3) matrix linkin to linkout, index iy and ix, array sizes are 
*    stride1 and stride2, respectively.
*
* FUNCTIONS FOR SPINORS
*
* template <typename TF, typename TR, int stride>
*  void loadSpinorT(int ix, const TF *__restrict__ s, TR *__restrict__ r)
*
*
*.   load one spinor_dble from field s, site index ix, to r. array size VOLUME
*
* template <int vol = VOLUME>
* void loadSpinor_dble(int ix, const spinor_field_dble *__restrict__ s,
*                                                         spinor_dble *__restrict__ r)
*
*.   load one spinor_dble from field s, site index ix, to r. array size VOLUME
*
* template <int vol = VOLUME>
* void loadSpinor(int ix, const spinor_field *__restrict__ s, spinor *__restrict__ r)
*
*    load spinor, from field s, site index ix, to r. array size vol
*
*
* template <typename TF, typename TR, int vol>
*  void setSpinorT(const int ix, TF *__restrict__ s, const TR *__restrict__ r)
*.    
*    write spinor to field s, index ix, with array size vol
*
* template <int vol = VOLUME>
*  void setSpinor(int ix, spinor_field *__restrict__ s, const spinor *__restrict__ r)
*
*.   specialization of setSpinorT to single precision. Array size defaults to VOLUME.
*
*
* template <typename TF, int stride=VOLUME> void zeroSpinor(int ix, TF *__restrict__ s)
*
*.    Set spinor to zero. Array size stride defaults to VOLUME, index ix
*
* FUNCTIONS FOR THE CLOVER TERM
*
* 
* template <typename TF, typename TS, int ud>
* void loadPauliT(const int ix, const TF *dpauli, TS *__restrict__ r) 
*
*.    load pauli from field dpauli, index ix,  into r
*.    since the clover consists of 2 pauli, ud selects first or second
*.    component. The latter comes after the VOLUME first.
* 
* template <int ud> 
* void loadPauli_dble(const int ix, const pauli_field_dble *dpauli, pauli_dble *r) 
*
*.    specialization of loadPauliT to double precision
*     
* 
* template <int ud> 
* void loadPauli(const int ix, const pauli_field *dpauli, pauli *r) 
*
*.    Specialization of loadPauliT to single precision
*
* template <int ud> 
* void loadPauli2_dble(int ix, const pauli_field_dble *dpauli, pauli_dble *r)
*
*.    Specialization of loadPauliT to double precision
*  
* void loadPauli2(int ix, const pauli_field *dpauli, pauli *r)
*
*.    Like loadPauli, but both components
*
* template <typename TF, typename TS, int ud>
* void setPauliT(int ix, TF *__restrict__ dpauli, const TS *__restrict__ r)
*
*.    Write r to field dpauli, index ix. The upper or lower component of the 
*.    clover term is selected by ud.
*
* template <int ud>
* void setPauli2(int ix, pauli_field *dpauli, pauli *r) 
*
*.    Specialization of setPauliT to single precision
*
* void setPauli2_dble(int ix, pauli_field_dble *dpauli, const pauli_dble *r)
*
*.     Writes both components of the clover into field dpauli at index ix.
*
*
* FUNCTIONS FOR u(3) matrix fields
*
* void load_u3_alg_gpu(int ix, u3_alg_field_dble *s, u3_alg_dble *r)
*
*       load u(3) matrix from field s, index x, into r. VOLUME array size assumed
*      
* void set_u3_alg_gpu(int ix, u3_alg_field_dble *s, u3_alg_dble *r)
*
*.     write u(3) matrix to field s, index x, from r. VOLUME array size assumed
*
* template <int vol>
* void get_link_mu(const links_dble_t lks, int x[4], int mu, su3_dble *__restrict__ u)
*
*.      Get the link in mu direction, which is offset by dir from the current point x
*.      if the communication routines have been called, this get also from the halo
*
* int oqcd_LL(int d)
*
*        returns Ld, d=0..3 (globally defined local lattice size)
*
* int oqcd_NP(int d)
*
*.   returns NPROCi, d=0..3 (globally defined processor grid)   
*
* int get_coord_dim(int d, int x0, int x1, int x2, int x3)
*
*.   returns xd, d=0..3
*
* void dec_dim(int d, int &x0, int &x1, int &x2, int &x3)
*
*.      reduce xd, d=0..3 by one, modulo local lattice size Ld
*
* void inc_dim(int d, int &x0, int &x1, int &x2, int &x3)
*      increase xd, d=0..3 by one, modulo local lattice size Ld
* 
* void zero_su3(su3_dble &u)
*
*.     set elements of  u to zero
*
* __device__ __host__ __forceinline__ void loadSpinor_flt_to_dble(int ix, const spinor_field *__restrict__ s, spinor_dble *__restrict__ r)
*      Loads the single-precision spinor at ix and converts it to double precision.
*
* __device__ __host__ __forceinline__ void setSpinor_dble(const int ix, spinor_field_dble *__restrict__ s, const spinor_dble *__restrict__ r)
*      Stores the double-precision spinor r at ix in the VOLUME-strided field.
*
* template <int ud>
* __device__ __forceinline__ void setPauli(int ix, pauli_field *__restrict__ dpauli, const pauli *__restrict__ r)
*      Stores the selected Weyl block of the single-precision clover field.
*
* static __device__ void get_link_mu_nu(const links_dble_t lks, int x[4], int mu, int nu, su3_dble *__restrict__ u)
*      Loads the mu link at x shifted one local step in direction nu.
*
* __device__ __forceinline__ int clover_prepare(int &ix, int n, clover_ctx &c)
*      Initializes the clover-plaquette context for term n and returns its plane index.
*
* __device__ __forceinline__ void load_term0(const links_dble_t lks, const clover_ctx &c, su3_dble &u0, su3_dble &u1, su3_dble &u2, su3_dble &u3)
*      Loads the four links of the first clover plaquette contribution.
*
* __device__ __forceinline__ void load_term1_rest(const links_dble_t lks, const clover_ctx &c, su3_dble &u11, su3_dble &u10, su3_dble &u6, su3_dble &u7)
*      Loads the remaining links of the second clover plaquette contribution.
*
* __device__ __forceinline__ void load_term2_rest(const links_dble_t lks, const clover_ctx &c, su3_dble &u8, su3_dble &u9, su3_dble &u5, su3_dble &u4)
*      Loads the remaining links of the third clover plaquette contribution.
*
* __device__ __forceinline__ void load_term3_rest(const links_dble_t lks, const clover_ctx &c, su3_dble &u6, su3_dble &u4, su3_dble &u10, su3_dble &u8)
*      Loads the remaining links of the fourth clover plaquette contribution.
*
* void load_plaq(int x[4], int n, links_dble_t lks, su3_dble u[4])
*
*.     load the plaquette anchored at point x[] in the n plane into the four
*      SU(3) matrices u
*      lks are the link fields, with the halo assumed filled and up to date
*
* void load_staple(int x[4], int mu, int nu, links_dble_t lks, su3_dble u[4])
*
*.     load the forward staple links u[0]=U(x,nu),u[1]=U(x+nu,mu),u[2]=U(x+mu,nu) 
*      lks are the link fields, with the halo assumed filled and up to date
*
* void load_staple_back(int x[4], int mu, int nu, links_dble_t lks, su3_dble u[4])
*
*.     load the backward staple links 
*      u[0]=U(x-nu,nu),u[1]=U(x-nu,mu),u[2]=U(x-nu+mu,nu) 
*      lks are the link fields, with the halo assumed filled and up to date
*******************************************************************************/

#ifndef ACCESS_GPU_HU
#define ACCESS_GPU_HU
extern "C" {
#include "global.h"
#include "data_gpu.h"
}
#include "gpu_geometry.cuh"
#include "uflds_gpu.h"

#if defined(SU3_EULER_COMPRESSION) and defined(SU3_3RD_ROW_COMPRESSION)
#error Specify at most one compression flag <SU3_EULER_COMPRESSION/SU3_3RD_ROW_COMPRESSION/None>
#endif
/*
 *
 * Routines for loading gauge links
 *
 */

#ifdef SU3_EULER_COMPRESSION

/* set z = r * e^{i phi} */
#define SET_PH(z, r, phi)        \
    do {                         \
        (z).re = (r) * cos(phi); \
        (z).im = (r) * sin(phi); \
    } while (0)

/* z += r * e^{i phi} */
#define ADD_PH(z, r, phi)         \
    do {                          \
        (z).re += (r) * cos(phi); \
        (z).im += (r) * sin(phi); \
    } while (0)

#define INV_SQRT3 (0.57735026918962576451) /* 1/sqrt(3) */
#endif

template <typename TF, typename TR, int vol>
__host__ __device__ __forceinline__ static void loadSU3T(const int iy, const TF *__restrict__ dlinks, TR *__restrict__ link) {
#ifdef SU3_EULER_COMPRESSION
    TF a1 = dlinks[iy];
    const TF a2 = dlinks[iy + vol];
    const TF a3 = dlinks[iy + 2 * vol];
    const TF a4 = dlinks[iy + 3 * vol];
    const TF a5 = dlinks[iy + 4 * vol];
    const TF a6 = dlinks[iy + 5 * vol];
    const TF a7 = dlinks[iy + 6 * vol];
    const TF a8 = dlinks[iy + 7 * vol];
    int apbc = 0;
    TF k0;
    if (a1 < -2.0 * M_PI) {
        //this is obc
        link->c11.re = 0.;
        link->c11.im = 0.;
        link->c12.re = 0.;
        link->c12.im = 0.;
        link->c13.re = 0.;
        link->c13.im = 0.;
        link->c21.re = 0.;
        link->c21.im = 0.;
        link->c22.re = 0.;
        link->c22.im = 0.;
        link->c23.re = 0.;
        link->c23.im = 0.;
        link->c31.re = 0.;
        link->c31.im = 0.;
        link->c32.re = 0.;
        link->c32.im = 0.;
        link->c33.re = 0.;
        link->c33.im = 0.;
        return;
    } else if (a1 < 0.) {
        //this is apbc
        a1 += 2. * M_PI;
        apbc = 1;
    }

    double s2, c2, s4, c4, s6, c6;
    sincos((double)a2, &s2, &c2);
    sincos((double)a4, &s4, &c4);
    sincos((double)a6, &s6, &c6);

    /* Row 1 */
    k0 = a1 - a3 - a5 + a7 + a8 * INV_SQRT3;
    SET_PH(link->c11, -(s2 * s6), k0);

    k0 -= 2 * a7;
    SET_PH(link->c12, s2 * c6, k0);

    k0 = a1 + a3 + a5 + a7 + a8 * INV_SQRT3;
    ADD_PH(link->c11, (c2 * c4 * c6), k0);

    k0 -= 2 * a7;
    ADD_PH(link->c12, (c2 * c4 * s6), k0);

    k0 = a1 + a3 - 2.0 * a8 * INV_SQRT3;
    SET_PH(link->c13, s4 * c2, k0);

    /* Row 2 */
    k0 = -a1 - a3 - a5 + a7 + a8 * INV_SQRT3;
    SET_PH(link->c21, -c2 * s6, k0);

    k0 -= 2 * a7;
    SET_PH(link->c22, c2 * c6, k0);

    k0 = -a1 + a3 + a5 + a7 + a8 * INV_SQRT3;
    ADD_PH(link->c21, (-s2 * c4 * c6), k0);

    k0 -= 2 * a7;
    ADD_PH(link->c22, (-s2 * s6 * c4), k0);

    k0 = -a1 + a3 - 2.0 * a8 * INV_SQRT3;
    SET_PH(link->c23, -s2 * s4, k0);

    /* Row 3 */
    k0 = a5 + a7 + a8 * INV_SQRT3;
    SET_PH(link->c31, -s4 * c6, k0);

    k0 -= 2 * a7;
    SET_PH(link->c32, -s4 * s6, k0);

    k0 = -2.0 * a8 * INV_SQRT3;
    SET_PH(link->c33, c4, k0);

    if (apbc == 1) {
        link->c11.re *= -1.;
        link->c11.im *= -1.;
        link->c12.re *= -1.;
        link->c12.im *= -1.;
        link->c13.re *= -1.;
        link->c13.im *= -1.;
        link->c21.re *= -1.;
        link->c21.im *= -1.;
        link->c22.re *= -1.;
        link->c22.im *= -1.;
        link->c23.re *= -1.;
        link->c23.im *= -1.;
        link->c31.re *= -1.;
        link->c31.im *= -1.;
        link->c32.re *= -1.;
        link->c32.im *= -1.;
        link->c33.re *= -1.;
        link->c33.im *= -1.;
    }

#elif defined(SU3_3RD_ROW_COMPRESSION)
    if constexpr ((std::is_same_v<TF, su3_field_dble> && std::is_same_v<TR, su3_dble>) ||
                  (std::is_same_v<TF, su3_field> && std::is_same_v<TR, su3>)) {
        (*link).c11 = dlinks[iy];
        (*link).c12 = dlinks[iy + vol];
        (*link).c13 = dlinks[iy + 2 * vol];
        (*link).c21 = dlinks[iy + 3 * vol];
        (*link).c22 = dlinks[iy + 4 * vol];
        (*link).c23 = dlinks[iy + 5 * vol];

    } else {
        (*link).c11.re = dlinks[iy].re;
        (*link).c11.im = dlinks[iy].im;
        (*link).c12.re = dlinks[iy + vol].re;
        (*link).c12.im = dlinks[iy + vol].im;
        (*link).c13.re = dlinks[iy + 2 * vol].re;
        (*link).c13.im = dlinks[iy + 2 * vol].im;
        (*link).c21.re = dlinks[iy + 3 * vol].re;
        (*link).c21.im = dlinks[iy + 3 * vol].im;
        (*link).c22.re = dlinks[iy + 4 * vol].re;
        (*link).c22.im = dlinks[iy + 4 * vol].im;
        (*link).c23.re = dlinks[iy + 5 * vol].re;
        (*link).c23.im = dlinks[iy + 5 * vol].im;
    }

    using real_t = std::conditional_t<std::is_same_v<TF, su3_field_dble>, double, float>;

    real_t dlinks_iy_re = static_cast<real_t>(dlinks[iy].re);

    if (dlinks[iy].re < -1.) {
        // this is apbc
        dlinks_iy_re += real_t(2.0);
    }

    (*link).c31.re = dlinks[iy + 2 * vol].im * dlinks[iy + 4 * vol].im - dlinks[iy + 2 * vol].re * dlinks[iy + 4 * vol].re -
                     dlinks[iy + vol].im * dlinks[iy + 5 * vol].im + dlinks[iy + vol].re * dlinks[iy + 5 * vol].re;

    (*link).c31.im = dlinks[iy + 2 * vol].re * dlinks[iy + 4 * vol].im + dlinks[iy + 2 * vol].im * dlinks[iy + 4 * vol].re -
                     dlinks[iy + vol].re * dlinks[iy + 5 * vol].im - dlinks[iy + vol].im * dlinks[iy + 5 * vol].re;

    (*link).c32.re = -dlinks[iy + 2 * vol].im * dlinks[iy + 3 * vol].im + dlinks[iy + 2 * vol].re * dlinks[iy + 3 * vol].re +
                     dlinks[iy].im * dlinks[iy + 5 * vol].im - dlinks_iy_re * dlinks[iy + 5 * vol].re;

    (*link).c32.im = -dlinks[iy + 2 * vol].re * dlinks[iy + 3 * vol].im - dlinks[iy + 2 * vol].im * dlinks[iy + 3 * vol].re +
                     dlinks_iy_re * dlinks[iy + 5 * vol].im + dlinks[iy].im * dlinks[iy + 5 * vol].re;

    (*link).c33.re = dlinks[iy + vol].im * dlinks[iy + 3 * vol].im - dlinks[iy + vol].re * dlinks[iy + 3 * vol].re -
                     dlinks[iy].im * dlinks[iy + 4 * vol].im + dlinks_iy_re * dlinks[iy + 4 * vol].re;

    (*link).c33.im = dlinks[iy + vol].re * dlinks[iy + 3 * vol].im + dlinks[iy + vol].im * dlinks[iy + 3 * vol].re -
                     dlinks_iy_re * dlinks[iy + 4 * vol].im - dlinks[iy].im * dlinks[iy + 4 * vol].re;
    real_t norm =
        std::sqrt((*link).c31.re * (*link).c31.re + (*link).c31.im * (*link).c31.im + (*link).c32.re * (*link).c32.re +
                  (*link).c32.im * (*link).c32.im + (*link).c33.re * (*link).c33.re + (*link).c33.im * (*link).c33.im);

    if (norm < __FLT_EPSILON__) { norm = 1.0; }
    if (dlinks[iy].re < -1.) {
        //this is apbc
        (*link).c11.re = -dlinks_iy_re;
        (*link).c11.im *= -1;
        (*link).c12.re *= -1;
        (*link).c12.im *= -1;
        (*link).c13.re *= -1;
        (*link).c13.im *= -1;
        (*link).c21.re *= -1;
        (*link).c21.im *= -1;
        (*link).c22.re *= -1;
        (*link).c22.im *= -1;
        (*link).c23.re *= -1;
        (*link).c23.im *= -1;
        norm *= -1;
    }
    (*link).c31.re /= norm;
    (*link).c31.im /= norm;
    (*link).c32.re /= norm;
    (*link).c32.im /= norm;
    (*link).c33.re /= norm;
    (*link).c33.im /= norm;

#else
    if constexpr ((std::is_same_v<TF, su3_field_dble> && std::is_same_v<TR, su3_dble>) ||
                  (std::is_same_v<TF, su3_field> && std::is_same_v<TR, su3>)) {
        (*link).c11 = dlinks[iy];
        (*link).c12 = dlinks[iy + vol];
        (*link).c13 = dlinks[iy + 2 * vol];

        (*link).c21 = dlinks[iy + 3 * vol];
        (*link).c22 = dlinks[iy + 4 * vol];
        (*link).c23 = dlinks[iy + 5 * vol];

        (*link).c31 = dlinks[iy + 6 * vol];
        (*link).c32 = dlinks[iy + 7 * vol];
        (*link).c33 = dlinks[iy + 8 * vol];
    } else {
        (*link).c11.re = dlinks[iy].re;
        (*link).c11.im = dlinks[iy].im;
        (*link).c12.re = dlinks[iy + vol].re;
        (*link).c12.im = dlinks[iy + vol].im;
        (*link).c13.re = dlinks[iy + 2 * vol].re;
        (*link).c13.im = dlinks[iy + 2 * vol].im;
        (*link).c21.re = dlinks[iy + 3 * vol].re;
        (*link).c21.im = dlinks[iy + 3 * vol].im;
        (*link).c22.re = dlinks[iy + 4 * vol].re;
        (*link).c22.im = dlinks[iy + 4 * vol].im;
        (*link).c23.re = dlinks[iy + 5 * vol].re;
        (*link).c23.im = dlinks[iy + 5 * vol].im;
        (*link).c31.re = dlinks[iy + 6 * vol].re;
        (*link).c31.im = dlinks[iy + 6 * vol].im;
        (*link).c32.re = dlinks[iy + 7 * vol].re;
        (*link).c32.im = dlinks[iy + 7 * vol].im;
        (*link).c33.re = dlinks[iy + 8 * vol].re;
        (*link).c33.im = dlinks[iy + 8 * vol].im;
    }

#endif
}
__device__ __forceinline__ static void loadSU3(const int iy, const su3_field *__restrict__ dlinks, su3 *__restrict__ link) {
    loadSU3T<su3_field, su3, VOLUME>(iy, dlinks, link);
}

template <int vol = VOLUME>
__device__ __forceinline__ static void loadSU3_dble(const int iy, const su3_field_dble *__restrict__ dlinks,
                                                    su3_dble *__restrict__ link) {
    loadSU3T<su3_field_dble, su3_dble, vol>(iy, dlinks, link);
}

__device__ __forceinline__ void loadLinksSAP(const int iy, su3_field *__restrict__ dlinks[], su3 *__restrict__ links) {
#pragma unroll
    for (int mu = 0; mu < 8; mu++) {
        loadSU3T<su3_field, su3, VOLUME / 2>(iy, dlinks[mu], links + mu);
    }
}

/*
 * Routines for writing links
 */
#ifdef SU3_EULER_COMPRESSION

#define CABS(re, im) sqrt((double)(re) * (double)(re) + (double)(im) * (double)(im))
#define ARG(re, im) atan2((double)(im), (double)(re))
#define CLAMP01(x) ((x) < 0.0 ? 0.0 : ((x) > 1.0 ? 1.0 : (x)))
#define MOD2PI(x)                          \
    ({                                     \
        double _t = fmod((x), 2.0 * M_PI); \
        if (_t < 0.0) _t += 2.0 * M_PI;    \
        _t;                                \
    })

#define MODL(x, L)                  \
    ({                              \
        double _t = fmod((x), (L)); \
        if (_t < 0.0) _t += (L);    \
        _t;                         \
    })

#endif

template <typename TF, typename TS, int vol = VOLUME>
__host__ __device__ __forceinline__ static void setSU3T(const int iy, TF *__restrict__ dlinks, const TS *__restrict__ link) {
#ifdef SU3_EULER_COMPRESSION
    if (link->c11.re == 0.) {
        dlinks[iy] = (TF)(-3.0 * M_PI);
        dlinks[iy + 1 * vol] = (TF)0.0;
        dlinks[iy + 2 * vol] = (TF)0.0;
        dlinks[iy + 3 * vol] = (TF)0.0;
        dlinks[iy + 4 * vol] = (TF)0.0;
        dlinks[iy + 5 * vol] = (TF)0.0;
        dlinks[iy + 6 * vol] = (TF)0.0;
        dlinks[iy + 7 * vol] = (TF)0.;
        return;
    }
    double a1, a2, a3, a4, a5, a6, a7, a8, s4, t;

    /* a4 from |c33|, a8 from arg(c33) */
    a4 = acos(CLAMP01(CABS(link->c33.re, link->c33.im)));

    /* = -2 a8/sqrt(3) */
    t = ARG(link->c33.re, link->c33.im);
    a8 = MODL(-(sqrt(3.0) / 2.0) * t, sqrt(3.0) * M_PI);

    s4 = sqrt(fmax(0.0, 1.0 - cos(a4) * cos(a4)));
    if (s4 < 1e-12) {
        dlinks[iy] = (TF)0.0;
        dlinks[iy + 1 * vol] = (TF)0.0;
        dlinks[iy + 2 * vol] = (TF)0.0;
        dlinks[iy + 3 * vol] = (TF)a4;
        dlinks[iy + 4 * vol] = (TF)0.0;
        dlinks[iy + 5 * vol] = (TF)0.0;
        dlinks[iy + 6 * vol] = (TF)0.0;
        dlinks[iy + 7 * vol] = (TF)a8;
        return;
    }

    a6 = atan2(CLAMP01(CABS(link->c32.re, link->c32.im)), CLAMP01(CABS(link->c31.re, link->c31.im)));
    a2 = atan2(CLAMP01(CABS(link->c23.re, link->c23.im)), CLAMP01(CABS(link->c13.re, link->c13.im)));

    t = ARG(link->c31.re, link->c31.im);
    double u = ARG(link->c32.re, link->c32.im);
    a5 = MODL(-M_PI - a8 * INV_SQRT3 + 0.5 * (t + u), M_PI);
    a7 = MOD2PI(a5 + M_PI + a8 * INV_SQRT3 - u);

    t = ARG(link->c13.re, link->c13.im);
    u = ARG(link->c23.re, link->c23.im);
    a1 = MODL(0.5 * (M_PI + t - u), M_PI);
    a3 = MOD2PI(t - a1 + 2. * a8 * INV_SQRT3);

    /* store */
    dlinks[iy] = (TF)a1;
    dlinks[iy + 1 * vol] = (TF)a2;
    dlinks[iy + 2 * vol] = (TF)a3;
    dlinks[iy + 3 * vol] = (TF)a4;
    dlinks[iy + 4 * vol] = (TF)a5;
    dlinks[iy + 5 * vol] = (TF)a6;
    dlinks[iy + 6 * vol] = (TF)a7;
    dlinks[iy + 7 * vol] = (TF)a8;
#elif defined(SU3_3RD_ROW_COMPRESSION)
    if constexpr ((std::is_same_v<TF, su3_field_dble> && std::is_same_v<TS, su3_dble>) ||
                  (std::is_same_v<TF, su3_field> && std::is_same_v<TS, su3>)) {
        dlinks[iy] = (*link).c11;
        dlinks[iy + vol] = (*link).c12;
        dlinks[iy + 2 * vol] = (*link).c13;

        dlinks[iy + 3 * vol] = (*link).c21;
        dlinks[iy + 4 * vol] = (*link).c22;
        dlinks[iy + 5 * vol] = (*link).c23;

    } else {
        dlinks[iy].re = (*link).c11.re;
        dlinks[iy].im = (*link).c11.im;
        dlinks[iy + vol].re = (*link).c12.re;
        dlinks[iy + vol].im = (*link).c12.im;
        dlinks[iy + 2 * vol].re = (*link).c13.re;
        dlinks[iy + 2 * vol].im = (*link).c13.im;

        dlinks[iy + 3 * vol].re = (*link).c21.re;
        dlinks[iy + 3 * vol].im = (*link).c21.im;
        dlinks[iy + 4 * vol].re = (*link).c22.re;
        dlinks[iy + 4 * vol].im = (*link).c22.im;
        dlinks[iy + 5 * vol].re = (*link).c23.re;
        dlinks[iy + 5 * vol].im = (*link).c23.im;
    }
#else
    if constexpr ((std::is_same_v<TF, su3_field_dble> && std::is_same_v<TS, su3_dble>) ||
                  (std::is_same_v<TF, su3_field> && std::is_same_v<TS, su3>)) {
        dlinks[iy] = (*link).c11;
        dlinks[iy + vol] = (*link).c12;
        dlinks[iy + 2 * vol] = (*link).c13;

        dlinks[iy + 3 * vol] = (*link).c21;
        dlinks[iy + 4 * vol] = (*link).c22;
        dlinks[iy + 5 * vol] = (*link).c23;

        dlinks[iy + 6 * vol] = (*link).c31;
        dlinks[iy + 7 * vol] = (*link).c32;
        dlinks[iy + 8 * vol] = (*link).c33;
    } else {
        dlinks[iy].re = (*link).c11.re;
        dlinks[iy].im = (*link).c11.im;
        dlinks[iy + vol].re = (*link).c12.re;
        dlinks[iy + vol].im = (*link).c12.im;
        dlinks[iy + 2 * vol].re = (*link).c13.re;
        dlinks[iy + 2 * vol].im = (*link).c13.im;

        dlinks[iy + 3 * vol].re = (*link).c21.re;
        dlinks[iy + 3 * vol].im = (*link).c21.im;
        dlinks[iy + 4 * vol].re = (*link).c22.re;
        dlinks[iy + 4 * vol].im = (*link).c22.im;
        dlinks[iy + 5 * vol].re = (*link).c23.re;
        dlinks[iy + 5 * vol].im = (*link).c23.im;

        dlinks[iy + 6 * vol].re = (*link).c31.re;
        dlinks[iy + 6 * vol].im = (*link).c31.im;
        dlinks[iy + 7 * vol].re = (*link).c32.re;
        dlinks[iy + 7 * vol].im = (*link).c32.im;
        dlinks[iy + 8 * vol].re = (*link).c33.re;
        dlinks[iy + 8 * vol].im = (*link).c33.im;
    }
#endif
}

template <typename TF, typename TS, int vol>
__host__ __device__ __forceinline__ static void negativeSU3(const int iy, TF *__restrict__ dlinks) {
#ifdef SU3_EULER_COMPRESSION
    dlinks[iy] -= 2. * M_PI;

#elif defined(SU3_3RD_ROW_COMPRESSION)
    dlinks[iy].re -= (TS)(2.);

#else
    dlinks[iy].re *= (TS)(-1.);
    dlinks[iy].im *= (TS)(-1.);
    dlinks[iy + vol].re *= (TS)(-1.);
    dlinks[iy + vol].im *= (TS)(-1.);
    dlinks[iy + 2 * vol].re *= (TS)(-1.);
    dlinks[iy + 2 * vol].im *= (TS)(-1.);

    dlinks[iy + 3 * vol].re *= (TS)(-1.);
    dlinks[iy + 3 * vol].im *= (TS)(-1.);
    dlinks[iy + 4 * vol].re *= (TS)(-1.);
    dlinks[iy + 4 * vol].im *= (TS)(-1.);
    dlinks[iy + 5 * vol].re *= (TS)(-1.);
    dlinks[iy + 5 * vol].im *= (TS)(-1.);

    dlinks[iy + 6 * vol].re *= (TS)(-1.);
    dlinks[iy + 6 * vol].im *= (TS)(-1.);
    dlinks[iy + 7 * vol].re *= (TS)(-1.);
    dlinks[iy + 7 * vol].im *= (TS)(-1.);
    dlinks[iy + 8 * vol].re *= (TS)(-1.);
    dlinks[iy + 8 * vol].im *= (TS)(-1.);

#endif
}

template <int vol>
__device__ __forceinline__ static void setSU3_dble(const int iy, su3_field_dble *dlinks, const su3_dble *link) {
    setSU3T<su3_field_dble, su3_dble, vol>(iy, dlinks, link);
}

template <int vol>
__device__ __forceinline__ static void setSU3(const int iy, su3_field *__restrict__ dlinks, const su3 *__restrict__ link) {
    setSU3T<su3_field, su3, vol>(iy, dlinks, link);
}

template <typename TF, typename TR, int stride1, int stride2>
__host__ __device__ __forceinline__ void copySU3T(const int iy, TF *__restrict__ linkin, const int ix,
                                                  TR *__restrict__ linkout) {
#ifdef SU3_EULER_COMPRESSION
    linkout[ix] = linkin[iy];
    linkout[ix + stride2] = linkin[iy + stride1];
    linkout[ix + 2 * stride2] = linkin[iy + 2 * stride1];
    linkout[ix + 3 * stride2] = linkin[iy + 3 * stride1];
    linkout[ix + 4 * stride2] = linkin[iy + 4 * stride1];
    linkout[ix + 5 * stride2] = linkin[iy + 5 * stride1];
    linkout[ix + 6 * stride2] = linkin[iy + 6 * stride1];
    linkout[ix + 7 * stride2] = linkin[iy + 7 * stride1];

#elif defined(SU3_3RD_ROW_COMPRESSION)
    if constexpr ((std::is_same_v<TF, su3_field_dble> && std::is_same_v<TR, su3_field_dble>) ||
                  (std::is_same_v<TF, su3_field> && std::is_same_v<TR, su3_field>)) {
        linkout[ix] = linkin[iy];
        linkout[ix + stride2] = linkin[iy + stride1];
        linkout[ix + 2 * stride2] = linkin[iy + 2 * stride1];
        linkout[ix + 3 * stride2] = linkin[iy + 3 * stride1];
        linkout[ix + 4 * stride2] = linkin[iy + 4 * stride1];
        linkout[ix + 5 * stride2] = linkin[iy + 5 * stride1];

    } else {
        linkout[ix].re = linkin[iy].re;
        linkout[ix + stride2].re = linkin[iy + stride1].re;
        linkout[ix + 2 * stride2].re = linkin[iy + 2 * stride1].re;
        linkout[ix + 3 * stride2].re = linkin[iy + 3 * stride1].re;
        linkout[ix + 4 * stride2].re = linkin[iy + 4 * stride1].re;
        linkout[ix + 5 * stride2].re = linkin[iy + 5 * stride1].re;
        linkout[ix].im = linkin[iy].im;
        linkout[ix + stride2].im = linkin[iy + stride1].im;
        linkout[ix + 2 * stride2].im = linkin[iy + 2 * stride1].im;
        linkout[ix + 3 * stride2].im = linkin[iy + 3 * stride1].im;
        linkout[ix + 4 * stride2].im = linkin[iy + 4 * stride1].im;
        linkout[ix + 5 * stride2].im = linkin[iy + 5 * stride1].im;
    }

#else
    if constexpr ((std::is_same_v<TF, su3_field_dble> && std::is_same_v<TR, su3_field_dble>) ||
                  (std::is_same_v<TF, su3_field> && std::is_same_v<TR, su3_field>)) {
        linkout[ix] = linkin[iy];
        linkout[ix + stride2] = linkin[iy + stride1];
        linkout[ix + 2 * stride2] = linkin[iy + 2 * stride1];
        linkout[ix + 3 * stride2] = linkin[iy + 3 * stride1];
        linkout[ix + 4 * stride2] = linkin[iy + 4 * stride1];
        linkout[ix + 5 * stride2] = linkin[iy + 5 * stride1];
        linkout[ix + 6 * stride2] = linkin[iy + 6 * stride1];
        linkout[ix + 7 * stride2] = linkin[iy + 7 * stride1];
        linkout[ix + 8 * stride2] = linkin[iy + 8 * stride1];

    } else {
        linkout[ix].re = linkin[iy].re;
        linkout[ix + stride2].re = linkin[iy + stride1].re;
        linkout[ix + 2 * stride2].re = linkin[iy + 2 * stride1].re;
        linkout[ix + 3 * stride2].re = linkin[iy + 3 * stride1].re;
        linkout[ix + 4 * stride2].re = linkin[iy + 4 * stride1].re;
        linkout[ix + 5 * stride2].re = linkin[iy + 5 * stride1].re;
        linkout[ix + 6 * stride2].re = linkin[iy + 6 * stride1].re;
        linkout[ix + 7 * stride2].re = linkin[iy + 7 * stride1].re;
        linkout[ix + 8 * stride2].re = linkin[iy + 8 * stride1].re;
        linkout[ix].im = linkin[iy].im;
        linkout[ix + stride2].im = linkin[iy + stride1].im;
        linkout[ix + 2 * stride2].im = linkin[iy + 2 * stride1].im;
        linkout[ix + 3 * stride2].im = linkin[iy + 3 * stride1].im;
        linkout[ix + 4 * stride2].im = linkin[iy + 4 * stride1].im;
        linkout[ix + 5 * stride2].im = linkin[iy + 5 * stride1].im;
        linkout[ix + 6 * stride2].im = linkin[iy + 6 * stride1].im;
        linkout[ix + 7 * stride2].im = linkin[iy + 7 * stride1].im;
        linkout[ix + 8 * stride2].im = linkin[iy + 8 * stride1].im;
    }
#endif
}

/*
 *
 * Routines for loading spinors
 *
 */

template <typename TF, typename TR, int stride = VOLUME>
__device__ __host__ __forceinline__ void loadSpinorT(int ix, const TF *__restrict__ s, TR *__restrict__ r) {
    if constexpr (std::is_same_v<TF, TR>) {
        (*r).c1.c1 = s[ix + 0 * stride];
        (*r).c1.c2 = s[ix + 1 * stride];
        (*r).c1.c3 = s[ix + 2 * stride];
        (*r).c2.c1 = s[ix + 3 * stride];
        (*r).c2.c2 = s[ix + 4 * stride];
        (*r).c2.c3 = s[ix + 5 * stride];
        (*r).c3.c1 = s[ix + 6 * stride];
        (*r).c3.c2 = s[ix + 7 * stride];
        (*r).c3.c3 = s[ix + 8 * stride];
        (*r).c4.c1 = s[ix + 9 * stride];
        (*r).c4.c2 = s[ix + 10 * stride];
        (*r).c4.c3 = s[ix + 11 * stride];
    } else {
        (*r).c1.c1.re = s[ix + 0 * stride].re;
        (*r).c1.c1.im = s[ix + 0 * stride].im;
        (*r).c1.c2.re = s[ix + 1 * stride].re;
        (*r).c1.c2.im = s[ix + 1 * stride].im;
        (*r).c1.c3.re = s[ix + 2 * stride].re;
        (*r).c1.c3.im = s[ix + 2 * stride].im;
        (*r).c2.c1.re = s[ix + 3 * stride].re;
        (*r).c2.c1.im = s[ix + 3 * stride].im;
        (*r).c2.c2.re = s[ix + 4 * stride].re;
        (*r).c2.c2.im = s[ix + 4 * stride].im;
        (*r).c2.c3.re = s[ix + 5 * stride].re;
        (*r).c2.c3.im = s[ix + 5 * stride].im;
        (*r).c3.c1.re = s[ix + 6 * stride].re;
        (*r).c3.c1.im = s[ix + 6 * stride].im;
        (*r).c3.c2.re = s[ix + 7 * stride].re;
        (*r).c3.c2.im = s[ix + 7 * stride].im;
        (*r).c3.c3.re = s[ix + 8 * stride].re;
        (*r).c3.c3.im = s[ix + 8 * stride].im;
        (*r).c4.c1.re = s[ix + 9 * stride].re;
        (*r).c4.c1.im = s[ix + 9 * stride].im;
        (*r).c4.c2.re = s[ix + 10 * stride].re;
        (*r).c4.c2.im = s[ix + 10 * stride].im;
        (*r).c4.c3.re = s[ix + 11 * stride].re;
        (*r).c4.c3.im = s[ix + 11 * stride].im;
    }
}

template <int vol = VOLUME>
__device__ __host__ __forceinline__ void loadSpinor_dble(int ix, const spinor_field_dble *__restrict__ s,
                                                         spinor_dble *__restrict__ r) {
    loadSpinorT<spinor_field_dble, spinor_dble, vol>(ix, s, r);
}

template <int vol = VOLUME>
__device__ __host__ __forceinline__ void loadSpinor(int ix, const spinor_field *__restrict__ s, spinor *__restrict__ r) {
    loadSpinorT<spinor_field, spinor, vol>(ix, s, r);
}

__device__ __host__ __forceinline__ void loadSpinor_flt_to_dble(int ix, const spinor_field *__restrict__ s,
                                                                spinor_dble *__restrict__ r) {
    loadSpinorT<spinor_field, spinor_dble, VOLUME>(ix, s, r);
}

/*
 * Functions for writing spinors
 */

template <typename TF, typename TR, int vol = VOLUME>
__device__ __host__ __forceinline__ void setSpinorT(const int ix, TF *__restrict__ s, const TR *__restrict__ r) {
    s[ix] = r[0].c1.c1;
    s[ix + vol] = r[0].c1.c2;
    s[ix + 2 * vol] = r[0].c1.c3;

    s[ix + 3 * vol] = r[0].c2.c1;
    s[ix + 4 * vol] = r[0].c2.c2;
    s[ix + 5 * vol] = r[0].c2.c3;

    s[ix + 6 * vol] = r[0].c3.c1;
    s[ix + 7 * vol] = r[0].c3.c2;
    s[ix + 8 * vol] = r[0].c3.c3;

    s[ix + 9 * vol] = r[0].c4.c1;
    s[ix + 10 * vol] = r[0].c4.c2;
    s[ix + 11 * vol] = r[0].c4.c3;
}

__device__ __host__ __forceinline__ void setSpinor_dble(const int ix, spinor_field_dble *__restrict__ s,
                                                        const spinor_dble *__restrict__ r) {
    setSpinorT<spinor_field_dble, spinor_dble, VOLUME>(ix, s, r);
}

template <int vol = VOLUME>
__device__ __host__ __forceinline__ void setSpinor(int ix, spinor_field *__restrict__ s, const spinor *__restrict__ r) {
    setSpinorT<spinor_field, spinor, vol>(ix, s, r);
}

template <typename TF, int stride = VOLUME> __device__ __host__ __forceinline__ void zeroSpinor(int ix, TF *__restrict__ s) {
    for (int i = 0; i < 12; i++) {
        s[ix + i * stride].re = 0.0;
        s[ix + i * stride].im = 0.0;
    }
}

/*
 *
 * Functions for the diagonal term pauli/pauli_dble
 *
 */

template <typename TF, typename TS, int ud>
__device__ __forceinline__ void loadPauliT(const int ix, const TF *dpauli, TS *__restrict__ r) {
#pragma unroll
    for (int i = 0; i < 36; i++) {
        r[0].u[i] = dpauli[(i + 36 * ud) * VOLUME + ix];
    }
}

template <int ud> __device__ __forceinline__ void loadPauli(const int ix, const pauli_field *dpauli, pauli *r) {
    loadPauliT<pauli_field, pauli, ud>(ix, dpauli, r);
}

template <int ud> __device__ __forceinline__ void loadPauli_dble(const int ix, const pauli_field_dble *dpauli, pauli_dble *r) {
    loadPauliT<pauli_field_dble, pauli_dble, ud>(ix, dpauli, r);
}

__device__ __forceinline__ void loadPauli2_dble(int ix, const pauli_field_dble *dpauli, pauli_dble *r) {
#pragma unroll
    for (int i = 0; i < 36; i++) {
        r[0].u[i] = dpauli[i * VOLUME + ix];
    }

#pragma unroll
    for (int i = 0; i < 36; i++) {
        r[1].u[i] = dpauli[(i + 36) * VOLUME + ix];
    }
}

__device__ __forceinline__ void loadPauli2(int ix, const pauli_field *dpauli, pauli *r) {
#pragma unroll
    for (int i = 0; i < 36; i++) {
        r[0].u[i] = dpauli[i * VOLUME + ix];
    }

#pragma unroll
    for (int i = 0; i < 36; i++) {
        r[1].u[i] = dpauli[(i + 36) * VOLUME + ix];
    }
}

template <typename TF, typename TS, int ud>
__device__ __forceinline__ void setPauliT(int ix, TF *__restrict__ dpauli, const TS *__restrict__ r) {
#pragma unroll
    for (int i = 0; i < 36; i++) {
        dpauli[(i + 36 * ud) * VOLUME + ix] = r[0].u[i];
    }
}

template <int ud>
__device__ __forceinline__ void setPauli(int ix, pauli_field *__restrict__ dpauli, const pauli *__restrict__ r) {
    setPauliT<pauli_field, pauli, ud>(ix, dpauli, r);
}

__device__ __forceinline__ void setPauli2(int ix, pauli_field *dpauli, pauli *r) {
#pragma unroll
    for (int i = 0; i < 36; i++) {
        dpauli[i * VOLUME + ix] = r[0].u[i];
    }

#pragma unroll
    for (int i = 0; i < 36; i++) {
        dpauli[(i + 36) * VOLUME + ix] = r[1].u[i];
    }
}

__device__ __forceinline__ void setPauli2_dble(int ix, pauli_field_dble *dpauli, const pauli_dble *r) {
#pragma unroll
    for (int i = 0; i < 36; i++) {
        dpauli[i * VOLUME + ix] = r[0].u[i];
    }

#pragma unroll
    for (int i = 0; i < 36; i++) {
        dpauli[(i + 36) * VOLUME + ix] = r[1].u[i];
    }
}

template <int vol> __device__ __host__ __forceinline__ void load_u3_alg_gpu(int ix, u3_alg_field_dble *s, u3_alg_dble *r) {
    r[0].c1 = s[ix];
    r[0].c2 = s[ix + vol];
    r[0].c3 = s[ix + 2 * vol];
    r[0].c4 = s[ix + 3 * vol];
    r[0].c5 = s[ix + 4 * vol];
    r[0].c6 = s[ix + 5 * vol];
    r[0].c7 = s[ix + 6 * vol];
    r[0].c8 = s[ix + 7 * vol];
    r[0].c9 = s[ix + 8 * vol];
}

template <int vol> __device__ __host__ __forceinline__ void set_u3_alg_gpu(int ix, u3_alg_field_dble *s, u3_alg_dble *r) {
    s[ix] = r[0].c1;
    s[ix + vol] = r[0].c2;
    s[ix + 2 * vol] = r[0].c3;
    s[ix + 3 * vol] = r[0].c4;
    s[ix + 4 * vol] = r[0].c5;
    s[ix + 5 * vol] = r[0].c6;
    s[ix + 6 * vol] = r[0].c7;
    s[ix + 7 * vol] = r[0].c8;
    s[ix + 8 * vol] = r[0].c9;
}

template <int dir> __device__ __inline__ void get_link_mu(const links_dble_t lks, int x[4], int mu, su3_dble *__restrict__ u) {
    unsigned s;

    if (dir == 0 && NPROC0 > 1 && x[0] == L0 - 1) {
        s = x[1] * L2 * L3 + x[2] * L3 + x[3];
        loadSU3_dble<FACE0>(s, lks.u[4] + (mu - 1) * FACE0 * SU3_FIELD_SIZE, u);
    } else if (dir == 1 && NPROC1 > 1 && x[1] == L1 - 1) {
        s = x[0] * L2 * L3 + x[2] * L3 + x[3];
        if (mu == 0) {
            loadSU3_dble<FACE1>(s, lks.u[4] + 3 * FACE0 * SU3_FIELD_SIZE, u);
        } else {
            loadSU3_dble<FACE1>(s, lks.u[4] + ((mu - 1) * FACE1 + 3 * FACE0) * SU3_FIELD_SIZE, u);
        }
    } else if (dir == 2 && NPROC2 > 1 && x[2] == L2 - 1) {
        s = x[0] * L1 * L3 + x[1] * L3 + x[3];
        if (mu != 3) {
            loadSU3_dble<FACE2>(s, lks.u[4] + (mu * FACE2 + 3 * FACE0 + 3 * FACE1) * SU3_FIELD_SIZE, u);
        } else {
            loadSU3_dble<FACE2>(s, lks.u[4] + (2 * FACE2 + 3 * FACE0 + 3 * FACE1) * SU3_FIELD_SIZE, u);
        }
    } else if (dir == 3 && NPROC3 > 1 && x[3] == L3 - 1) {
        s = x[0] * L1 * L2 + x[1] * L2 + x[2];
        loadSU3_dble<FACE3>(s, lks.u[4] + (mu * FACE3 + 3 * FACE0 + 3 * FACE1 + 3 * FACE2) * SU3_FIELD_SIZE, u);
    } else {
        constexpr int LL[4] = { L0, L1, L2, L3 };
        int y = x[dir];
        x[dir] = (x[dir] + 1) % LL[dir];
        s = index_global(x[0], x[1], x[2], x[3]);
        loadSU3_dble<VOLUME>(s, lks.u[mu], u);
        x[dir] = y;
    }
}

static __device__ void get_link_mu_nu(const links_dble_t lks, int x[4], int mu, int nu, su3_dble *__restrict__ u) {
    switch (mu) {
    case 0:
        get_link_mu<0>(lks, x, nu, u);
        break;
    case 1:
        get_link_mu<1>(lks, x, nu, u);
        break;
    case 2:
        get_link_mu<2>(lks, x, nu, u);
        break;
    case 3:
        get_link_mu<3>(lks, x, nu, u);
        break;
    }
}

/*    11     3
 *   ----  ----
 *10 |  | 2|  | 1
 *   |  |  |  |
 *   ----  ----
      7      0
 *   ----  ----
 *  8|  | 5|  |4
 *   |  |  |  |
 *   ----  ----
 *   9       6
 */
struct clover_ctx {
    int x0, x1, x2, x3; /* local coordinates */
    int mu, nu; /* plane indices */
    int s0; /* global site index */
};

__device__ __forceinline__ int oqcd_LL(int d) {
    switch (d) {
    case 0:
        return L0;
    case 1:
        return L1;
    case 2:
        return L2;
    default:
        return L3;
    }
}

__device__ __forceinline__ int oqcd_NP(int d) {
    switch (d) {
    case 0:
        return NPROC0;
    case 1:
        return NPROC1;
    case 2:
        return NPROC2;
    default:
        return NPROC3;
    }
}

__device__ __forceinline__ int get_coord_dim(int d, int x0, int x1, int x2, int x3) {
    switch (d) {
    case 0:
        return x0;
    case 1:
        return x1;
    case 2:
        return x2;
    default:
        return x3;
    }
}

__device__ __forceinline__ void dec_dim(int d, int &x0, int &x1, int &x2, int &x3) {
    const int LL = oqcd_LL(d);
    switch (d) {
    case 0:
        x0 = (x0 > 0) ? (x0 - 1) : (LL - 1);
        break;
    case 1:
        x1 = (x1 > 0) ? (x1 - 1) : (LL - 1);
        break;
    case 2:
        x2 = (x2 > 0) ? (x2 - 1) : (LL - 1);
        break;
    default:
        x3 = (x3 > 0) ? (x3 - 1) : (LL - 1);
        break;
    }
}

__device__ __forceinline__ void inc_dim(int d, int &x0, int &x1, int &x2, int &x3) {
    const int LL = oqcd_LL(d);
    switch (d) {
    case 0:
        x0 = (x0 + 1 < LL) ? (x0 + 1) : 0;
        break;
    case 1:
        x1 = (x1 + 1 < LL) ? (x1 + 1) : 0;
        break;
    case 2:
        x2 = (x2 + 1 < LL) ? (x2 + 1) : 0;
        break;
    default:
        x3 = (x3 + 1 < LL) ? (x3 + 1) : 0;
        break;
    }
}

__device__ __forceinline__ void zero_su3(su3_dble &u) {
    u.c11.re = 0.;
    u.c11.im = 0.;
    u.c12.re = 0.;
    u.c12.im = 0.;
    u.c13.re = 0.;
    u.c13.im = 0.;

    u.c21.re = 0.;
    u.c21.im = 0.;
    u.c22.re = 0.;
    u.c22.im = 0.;
    u.c23.re = 0.;
    u.c23.im = 0.;

    u.c31.re = 0.;
    u.c31.im = 0.;
    u.c32.re = 0.;
    u.c32.im = 0.;
    u.c33.re = 0.;
    u.c33.im = 0.;
}

__device__ __forceinline__ int clover_prepare(int &ix, int n, clover_ctx &c) {
    static constexpr int d1[6] = { 0, 0, 0, 2, 3, 1 };
    static constexpr int d2[6] = { 1, 2, 3, 3, 1, 2 };

    index_lex_to_4d<L1, L2, L3>(ix, c.x0, c.x1, c.x2, c.x3);

    c.mu = d1[n];
    c.nu = d2[n];

    c.s0 = index_global(c.x0, c.x1, c.x2, c.x3);

    ix = c.s0; /* preserve original behavior */

    return c.x0; /* time coordinate */
}

/* Term 0: load ub[0], ub[1], ub[2], ub[3] at s0 */
__device__ __forceinline__ void load_term0(const links_dble_t lks, const clover_ctx &c, su3_dble &u0, su3_dble &u1,
                                           su3_dble &u2, su3_dble &u3) {
    int x[4] = { c.x0, c.x1, c.x2, c.x3 };

    loadSU3_dble<VOLUME>(c.s0, lks.u[c.mu], &u0); /* ub[0] */
    loadSU3_dble<VOLUME>(c.s0, lks.u[c.nu], &u2); /* ub[2] */

    get_link_mu_nu(lks, x, c.mu, c.nu, &u1); /* ub[1] */
    get_link_mu_nu(lks, x, c.nu, c.mu, &u3); /* ub[3] */
}

/* Term 1 (rest): given ub[2], load ub[11], ub[10], ub[7] */
__device__ __forceinline__ void load_term1_rest(const links_dble_t lks, const clover_ctx &c, su3_dble &u11, su3_dble &u10,
                                                su3_dble &u7) {
    int x0 = c.x0, x1 = c.x1, x2 = c.x2, x3 = c.x3;

    if (get_coord_dim(c.mu, x0, x1, x2, x3) > 0 || oqcd_NP(c.mu) == 1) {
        dec_dim(c.mu, x0, x1, x2, x3);

        const int s = index_global(x0, x1, x2, x3);
        int x[4] = { x0, x1, x2, x3 };

        loadSU3_dble<VOLUME>(s, lks.u[c.nu], &u10); /* ub[10] */
        loadSU3_dble<VOLUME>(s, lks.u[c.mu], &u7); /* ub[7]  */

        get_link_mu_nu(lks, x, c.nu, c.mu, &u11); /* ub[11] */
    } else {
        zero_su3(u11);
        zero_su3(u10);
        zero_su3(u7);
    }
}

/* Term 2 (rest): given ub[7], load ub[8], ub[9], ub[5] */
__device__ __forceinline__ void load_term2_rest(const links_dble_t lks, const clover_ctx &c, su3_dble &u8, su3_dble &u9,
                                                su3_dble &u5) {
    int x0 = c.x0, x1 = c.x1, x2 = c.x2, x3 = c.x3;

    if (get_coord_dim(c.nu, x0, x1, x2, x3) > 0 || oqcd_NP(c.nu) == 1) {
        /* shift nu -> nu-1 */
        dec_dim(c.nu, x0, x1, x2, x3);

        /* ub[5] at (nu-1) */
        {
            const int s = index_global(x0, x1, x2, x3);
            loadSU3_dble<VOLUME>(s, lks.u[c.nu], &u5); /* ub[5] */
        }

        /* ub[8], ub[9] at (nu-1, mu-1) if allowed */
        if (get_coord_dim(c.mu, x0, x1, x2, x3) > 0 || oqcd_NP(c.mu) == 1) {
            dec_dim(c.mu, x0, x1, x2, x3);
            const int s = index_global(x0, x1, x2, x3);

            loadSU3_dble<VOLUME>(s, lks.u[c.nu], &u8); /* ub[8] */
            loadSU3_dble<VOLUME>(s, lks.u[c.mu], &u9); /* ub[9] */
        } else {
            zero_su3(u8);
            zero_su3(u9);
        }

    } else {
        zero_su3(u5);
        zero_su3(u8);
        zero_su3(u9);
    }
}

/* Term 3 (rest): given ub[5], load ub[6], ub[4], ub[0] */
__device__ __forceinline__ void load_term3_rest(const links_dble_t lks, const clover_ctx &c, su3_dble &u6, su3_dble &u4,
                                                su3_dble &u0) {
    int x0 = c.x0, x1 = c.x1, x2 = c.x2, x3 = c.x3;

    /* ub[0] at s0 */
    loadSU3_dble<VOLUME>(c.s0, lks.u[c.mu], &u0);

    if (get_coord_dim(c.nu, x0, x1, x2, x3) > 0 || oqcd_NP(c.nu) == 1) {
        dec_dim(c.nu, x0, x1, x2, x3);

        const int s = index_global(x0, x1, x2, x3);
        int x[4] = { x0, x1, x2, x3 };

        loadSU3_dble<VOLUME>(s, lks.u[c.mu], &u6); /* ub[6] */
        get_link_mu_nu(lks, x, c.mu, c.nu, &u4); /* ub[4] */
    } else {
        zero_su3(u6);
        zero_su3(u4);
    }
}

__device__ __forceinline__ void load_plaq(int x[4], int n, links_dble_t lks, su3_dble u[4]) {
    constexpr int d1[6] = { 0, 0, 0, 2, 3, 1 };
    constexpr int d2[6] = { 1, 2, 3, 3, 1, 2 };
    int mu = d1[n];
    int nu = d2[n];
    int s = index_global(x[0], x[1], x[2], x[3]);
    loadSU3_dble<VOLUME>(s, lks.u[mu], u);
    loadSU3_dble<VOLUME>(s, lks.u[nu], u + 2);

    switch (mu) {
    case 0:
        get_link_mu<0>(lks, x, nu, u + 1);
        break;
    case 1:
        get_link_mu<1>(lks, x, nu, u + 1);
        break;
    case 2:
        get_link_mu<2>(lks, x, nu, u + 1);
        break;
    case 3:
        get_link_mu<3>(lks, x, nu, u + 1);
        break;
    }

    switch (nu) {
    case 0:
        get_link_mu<0>(lks, x, mu, u + 3);
        break;
    case 1:
        get_link_mu<1>(lks, x, mu, u + 3);
        break;
    case 2:
        get_link_mu<2>(lks, x, mu, u + 3);
        break;
    case 3:
        get_link_mu<3>(lks, x, mu, u + 3);
        break;
    }
}

__device__ __forceinline__ void load_staple(int x[4], int mu, int nu, links_dble_t lks, su3_dble u[4]) {
    int s = index_global(x[0], x[1], x[2], x[3]);
    loadSU3_dble<VOLUME>(s, lks.u[nu], u);

    switch (nu) {
    case 0:
        get_link_mu<0>(lks, x, mu, u + 1);
        break;
    case 1:
        get_link_mu<1>(lks, x, mu, u + 1);
        break;
    case 2:
        get_link_mu<2>(lks, x, mu, u + 1);
        break;
    case 3:
        get_link_mu<3>(lks, x, mu, u + 1);
        break;
    }

    switch (mu) {
    case 0:
        get_link_mu<0>(lks, x, nu, u + 2);
        break;
    case 1:
        get_link_mu<1>(lks, x, nu, u + 2);
        break;
    case 2:
        get_link_mu<2>(lks, x, nu, u + 2);
        break;
    case 3:
        get_link_mu<3>(lks, x, nu, u + 2);
        break;
    }
}

__device__ __forceinline__ void load_staple_back(int x[4], int mu, int nu, links_dble_t lks, su3_dble u[4]) {
    x[nu] = (x[nu] - 1 + oqcd_LL(nu)) % oqcd_LL(nu);
    int s = index_global(x[0], x[1], x[2], x[3]);
    loadSU3_dble<VOLUME>(s, lks.u[nu], u);
    loadSU3_dble<VOLUME>(s, lks.u[mu], u + 1);

    switch (mu) {
    case 0:
        get_link_mu<0>(lks, x, nu, u + 2);
        break;
    case 1:
        get_link_mu<1>(lks, x, nu, u + 2);
        break;
    case 2:
        get_link_mu<2>(lks, x, nu, u + 2);
        break;
    case 3:
        get_link_mu<3>(lks, x, nu, u + 2);
        break;
    }
    x[nu] = (x[nu] + 1) % oqcd_LL(nu);
}

#endif
