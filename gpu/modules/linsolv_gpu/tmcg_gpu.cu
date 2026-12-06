
/*******************************************************************************
*
* File tmcg_gpu.cu
*
* Copyright (C) 2011-2013, 2018, 2021 Martin Luescher, Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* CG solver for the normal Wilson-Dirac equation with a twisted-mass term.
*
*   double tmcg_gpu(int nmx,int istop,double res,double mu,
*               spinor_field_dble *eta,spinor_field_dble *psi,int *ifail,int *status)
*     Obtains an approximate solution psi of the normal Wilson-Dirac
*     equation for given source eta.
*
*   double tmcgeo(int nmx,int istop,double res,double mu,
*                 spinor_dble *eta,spinor_dble *psi,int *ifail,int *status)
*     Obtains an approximate solution psi of the normal even-odd
*     preconditioned Wilson-Dirac equation for given source eta. On
*     the odd lattice points, the fields eta and psi are unchanged.
*
* The normal and the normal even-odd preconditioned Wilson-Dirac equations
* are
*
*   (Dw^dag*Dw+mu^2)*psi=eta,
*
*   (Dwhat^dag*Dwhat+mu^2)*psi=eta,
*
* respectively.
*
* The programs are based on the standard CG algorithm (see linsolv/cgne.c).
* They assume that the improvement coefficients and the quark mass in the
* SW term have been set through set_lat_parms() and set_sw_parms() (see
* flags/lat_parms.c).
*
* All other parameters are passed through the argument list:
*
*  nmx     Maximal total number of CG iterations that may be performed.
*
*  istop   Stopping criterion (0: L_2 norm based, 1: uniform norm based).
*
*  res     Desired maximal relative residue of the calculated solution.
*
*  mu      Value of the twisted mass in the Dirac equation.
*
*  eta     Source field. On exit eta is unchanged unless psi=eta (which
*          is permissible).
*
*  psi     Calculated approximate solution of the Dirac equation.
*
* On exit
*
*  ifail[0]=0     The program completed successfully.
*
*  ifail[0]=-1    The solver did not converge.
*
*  ifail[0]=-3    The inversion of the SW term on the odd sites of
*                 the lattice was not safe [in the case of tmcgeo()].
*
*  status[0]      Total number of CG iterations that were performed.
*
* The programs return the norm of the residue of the calculated approximate
* solution if ifail[0]>=-1. Otherwise the program returns the norm of the
* source eta and sets psi to zero if psi!=eta.
*
* The fields eta and psi must be such that the Dirac operator can act on
* them (see main/README.global). Moreover, the source eta is assumed to
* respect the chosen boundary conditions (see doc/dirac.pdf).
*
* The SW term is recalculated when needed. The solver is a global program that
* must be called on all processes simultaneously. The required workspaces are
*
*  spinor              5
*  spinor_dble         3
*
* (see utils/wspace.c).
*
*
*******************************************************************************/

#define TMCG_C

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
extern "C" {
#include "flags.h"
#include "utils.h"
}

#include "linsolv_gpu.h"
#include "access_gpu.cuh"
#include "data_gpu.h"
#include "sw_term_gpu.h"
#include "dirac_gpu.h"
#include "utils_gpu.h"
#include "nthread_gpu.h"
#include "global.h"

#define GPU

#ifdef GPU
#include "linalg_gpu.h"
#define PRECISION_LIMIT ((double)(100.0f * FLT_EPSILON))
#define mulc_spinor_add mulc_spinor_add_gpu
#define spinor_prod spinor_prod_gpu
#define norm_square norm_square_gpu
#define norm_square_dble norm_square_dble_gpu
#define unorm unorm_gpu
#define unorm_dble unorm_dble_gpu
#define set_sd2zero set_sd2zero_gpu
#define assign_sd2s assign_sd2s_gpu
#define assign_sd2sd assign_sd2sd_gpu
#define normalize normalize_gpu
#define scale_dble scale_dble_gpu
#define set_s2zero set_s2zero_gpu
#define set_sd2zero set_sd2zero_gpu
#else
#include "linalg.h"
#endif

/* SS: Get some speedup by only working on data that actually changes */

template <typename TF, typename TS> __global__ void mulg5_kernel(int vol, TF *s) {
    TS tmp;
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    for (; ix < vol; ix += blockDim.x * gridDim.x) {
        loadSpinorT<TF, TS, VOLUME>(ix, s, &tmp);
        _vector_mul(tmp.c3, -1, tmp.c3);
        _vector_mul(tmp.c4, -1, tmp.c4);
        setSpinorT<TF, TS, VOLUME>(ix, s, &tmp);
    }
}

template <typename TF, typename TS> static void mulg5_gpu(int vol, int icom, TF *s) {
    int nbatch = 4;
    mulg5_kernel<TF, TS><<<(vol + nbatch * NTHREAD_GPU - 1) / (NTHREAD_GPU * nbatch), NTHREAD_GPU>>>(vol, s);
}

static float mus;
static double mud;
static void Dop(spinor_field *s, spinor_field *r) {
    Dw_gpu(mus, s, r);
    mulg5_gpu<spinor_field, spinor>(VOLUME, 0, r);
    mus = -mus;
}

static void Dop_dble(spinor_field_dble *s, spinor_field_dble *r) {
    Dw_dble_gpu(mud, s, r);
    mulg5_gpu<spinor_field_dble, spinor_dble>(VOLUME, 0, r);

    mud = -mud;
}

double tmcg_gpu(int nmx, int istop, double res, double mu, spinor_field_dble *eta, spinor_field_dble *psi, int *ifail,
                int *status) {
    int eoflg;
    double rho, rho0;
    double qnrm;
    spinor_field **ws;
    spinor_field_dble **wsd, *rsd;
    tm_parms_t tm;

    tm = tm_parms();
    eoflg = tm.eoflg;
    if (eoflg) { set_tm_parms(0); }

    ucom_gpu();
    sw_term_gpu(NO_PTS);
    assign_ud2u_gpu();
    assign_swd2sw_gpu(NO_PTS);

    ifail[0] = 0;
    status[0] = 0;

    if (istop) {
        rho = unorm_dble(VOLUME, 1, eta);
    } else {
        qnrm = norm_square_dble(VOLUME, 1, eta);
        rho = sqrt(qnrm);
    }

    if (rho != 0.0) {
        ws = reserve_ws_gpu(5);
        wsd = reserve_wsd_gpu(3);
        rsd = wsd[0];

        mus = (float)(mu);
        mud = mu;
        assign_sd2sd(VOLUME, eta, rsd);
        rho0 = rho;
        scale_dble(VOLUME, 1.0 / rho0, rsd);

        rho = cgne_gpu(VOLUME, Dop, Dop_dble, ws, wsd + 1, nmx, istop, res, rsd, psi, status);

        scale_dble(VOLUME, rho0, psi);
        rho *= rho0;

        if (status[0] < 0) {
            ifail[0] = -1;
            status[0] = nmx;
        }

        release_wsd_gpu();
        release_ws_gpu();
    } else {
        set_sd2zero(VOLUME_TRD, psi);
    }

    if (eoflg) { set_tm_parms(1); }

    return rho;
}

#if 0
static void Doph(spinor_field *s,spinor_field *r)
{
   Dwhat(mus,s,r);
   mulg5(VOLUME_TRD/2,2,r);
   mus=-mus;
}


static void Doph_dble(spinor_field_dble *s,spinor_field_dble *r)
{
   Dwhat_dble(mud,s,r);
   mulg5_dble(VOLUME_TRD/2,2,r);
   mud=-mud;
}


double tmcgeo(int nmx,int istop,double res,double mu,
              spinor_dble *eta,spinor_dble *psi,int *ifail,int *status)
{
   double rho,rho0;
   qflt qnrm;
   spinor **ws;
   spinor_dble **wsd,*rsd;

   if (query_flags_gpu(U_MATCH_UD)!=1)
      assign_ud2u();

   ifail[0]=sw_term(ODD_PTS);
   status[0]=0;

   if ((query_flags_gpu(SW_UP2DATE)!=1)||
       (query_flags_gpu(SW_E_INVERTED)!=0)||(query_flags_gpu(SW_O_INVERTED)!=1))
      assign_swd2sw();

   if (istop)
      rho=unorm_dble(VOLUME_TRD/2,3,eta);
   else
   {
      qnrm=norm_square_dble(VOLUME_TRD/2,3,eta);
      rho=sqrt(qnrm.q[0]);
   }

   if (ifail[0])
      ifail[0]=-3;
   else if (rho!=0.0)
   {
      ws=reserve_ws(5);
      wsd=reserve_wsd(3);
      rsd=wsd[0];

      mus=(float)(mu);
      mud=mu;
      assign_sd2sd(VOLUME_TRD/2,2,eta,rsd);
      rho0=rho;
      scale_dble(VOLUME_TRD/2,2,1.0/rho0,rsd);

      rho=cgne(VOLUME_TRD/2,Doph,Doph_dble,ws,wsd+1,nmx,istop,res,rsd,
               psi,status);

      scale_dble(VOLUME_TRD/2,2,rho0,psi);
      rho*=rho0;

      if (status[0]<0)
      {
         ifail[0]=-1;
         status[0]=nmx;
      }

      release_wsd();
      release_ws();
   }
   else
      set_sd2zero(VOLUME_TRD/2,2,psi);

   if ((psi!=eta)&&(ifail[0]<=-2))
      set_sd2zero(VOLUME_TRD/2,2,psi);

   return rho;
}
#endif
