
/*******************************************************************************
*
* File ranlxd_gpu.cu
*
* Copyright (C) 2005, 2019, 2021 Martin Luescher
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Random number generator "ranlxd". See the notes
*
*   "User's guide for ranlxs and ranlxd v3.4" (May 2019)
*
*   "Algorithms used in ranlxs and ranlxd v3.4" (May 2019)
*
* for a detailed description.
*
*   double *get_rd_all(void)
*     Returns the device array holding converted random-number buffers.
*
*   int *get_is_all(void)
*     Returns the device RANLXD index-state array.
*
*   rlx_state_field *get_state_d(void)
*     Returns the descriptor for the device RANLXD state field.
*
*   static void alloc_arrays(int n)
*     Lazily allocates the device state and conversion arrays for n
*     generators.
*
*   __global__ void initr_gpu(int n, int level, int seed, int seed_shift, rlx_state_field sall, int *is_all)
*     Initializes one RANLXD state and its index entries per active thread.
*
*   void rlxd_init_gpu(int level, int seed, int seed_shift)
*     Allocates NRANLUX device states if needed and launches their RANLXD
*     initialization at the requested luxury level.
*
* The allocated copies of the generator are stored in the static device
* memory of this module. A later rlxd_init_gpu() call reinitializes them.
*
* rlxd_init_gpu() is called by start_ranlux_gpu() to initialize the generator
* state used by GPU random-field kernels.
*
*
*******************************************************************************/

#define RANLXD_CU

#include <stdlib.h>
#include "random_gpu.h"
#include "ranlux_common_gpu.hu"
#include "ranlxd_device.hu"
#include "cuda_runtime.h"

static int init = 0 /*,next[48]*/;
static int *is_all;
static double *rd_all;
static rlx_state_field state_all;

double *get_rd_all(void) {
    return rd_all;
}

int *get_is_all(void) {
    return is_all;
}

rlx_state_field *get_state_d(void) {
    return &state_all;
}

static void alloc_arrays(int n) {
    cudaError_t err;
#if 0
   if ((init>0)&&(init!=n))
   {
      rlx_free_state_gpu(init,state_all);
      cudaFree(state_all);
      cudaFree(rd_all);
      cudaFree(is_all);
      init=0;
   }
#endif

    if ((init == 0) && (n > 0)) {
        err = cudaMalloc(&is_all, n * 16 * sizeof(int));
        error_check(err);
        err = cudaMalloc(&rd_all, n * NDOUBLE * sizeof(double));
        error_check(err);
        err = cudaMalloc(&(state_all.state), 14 * 4 * n * sizeof(stdlong_t));
        error_check(err);
        err = cudaMalloc(&(state_all.ir), n * sizeof(int));
        error_check(err);
        err = cudaMalloc(&(state_all.pr), n * sizeof(int));
        error_check(err);

        init = n;
    }
}

__global__ void initr_gpu(int n, int level, int seed, int seed_shift, rlx_state_field sall, int *is_all) {
    int l, k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= n) { return; }
    if (level == 1) {
        sall.pr[k] = 202;
    } else {
        sall.pr[k] = 397;
    }

    rlx_init_gpu(sall, k, seed + k * seed_shift, 1);

    is_all[k * 16] = 47;
    is_all[k * 16 + 1] = 0;

    for (l = 2; l < 16; l++) {
        is_all[k * 16 + l] = 0;
    }
}

void rlxd_init_gpu(int level, int seed, int seed_shift) {
    alloc_arrays(NRANLUX);
    initr_gpu<<<(NRANLUX + 31) / 32, 32>>>(NRANLUX, level, seed, seed_shift, state_all, is_all);
}

/*
__global__
void ranlxd_kernel(double *r,int n)
{
  int is,is_old;
  double *rd;
  int ix = threadIdx.x;
  if (ix >= NRANLUX) return;
  if (ix>=n) return;

   is=is_all[ix][0];
   is_old=is_all[ix][1];
   rd=rd_all[ix];
   state+=ix;

   for (int k=ix;k<n;k+=blockDim.x)
   {
      is=(is+1)%NDOUBLE;

      if (is==is_old)
      {
         rlx_update_gpu(state);
         rlx_convertd_gpu(state,rd);
         is=4*(*state).ir;
         is_old=is;
      }

      r[k]=rd[is];
   }

   is_all[ix][0]=is;
   is_all[ix][1]=is_old;
}



void ranlxd_gpu(double *r,int n)
{
  ranlxd_kernel<<<1,NRANLUX>>>(r,n);
}
*/

/*
int rlxd_size(void)
{
   error_loc(init==0,1,"rlxd_size [ranlxd.c]","ranlxd is not initialized");

   return 2+102*init;
}
   */

/*
void rlxd_get(int *state)
{
   int k;

   error_loc(init==0,1,"rlxd_get [ranlxd.c]","ranlxd is not initialized");

   state[0]=rlxd_size();
   state[1]=state_all[0].pr;
   state+=2;

   for (k=0;k<init;k++)
   {
      rlx_get_state(state_all+k,state);
      state+=100;

      state[0]=state_all[k].ir;
      state[1]=is_all[k][0];
      state+=2;
   }
}


void rlxd_reset(int *state)
{
   int n,pr,ie,k;

   n=(state[0]-2)/102;
   pr=state[1];
   state+=2;

   alloc_arrays(n);

   ie=((n<1)||((pr!=202)&&(pr!=397)));

   for (k=0;k<n;k++)
   {
      rlx_set_state(state,state_all+k);
      state+=100;

      state_all[k].pr=pr;
      state_all[k].ir=state[0];
      is_all[k][0]=state[1];
      is_all[k][1]=4*state[0];

      ie|=((state[0]<0)||(state[0]>=12));
      ie|=((state[1]<0)||(state[1]>=48));

      state+=2;
   }

   error_loc(ie,1,"rlxd_reset [ranlxd.c]","Unexpected input data");

   for (k=0;k<47;k++)
      next[k]=k+1;
   next[47]=0;

   for (k=0;k<n;k++)
      rlx_convertd(state_all+k,rd_all[k]);
}
*/
