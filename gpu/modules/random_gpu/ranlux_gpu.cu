
/*******************************************************************************
*
* File ranlux_gpu.cu
*
* Copyright (C) 2011, 2013, 2018, 2022 Martin Luescher
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Initialization of the GPU RANLXD generator states.
*
*   static int get_ip(int n)
*     Converts lexicographic process index n to the matching MPI rank in the
*     configured Cartesian process grid.
*
*   void start_ranlux_gpu(int level, int seed)
*     Collectively validates level and seed, derives the rank-local seed, and
*     initializes NRANLUX GPU RANLXD states. Level zero or one selects the
*     corresponding RANLXD luxury level.
*
* start_ranlux_gpu() assigns a distinct seed sequence to each MPI process and
* then to every device generator on that process.
*
* The functions in this module assign a lexicographic index
*
*  id=n3+NPROC3*n2+NPROC2*NPROC3*n1+NPROC1*NPROC2*NPROC3*n0
*
* to the MPI process with Cartesian grid coordinates (n0,n1,n2,n3). On a
* given process, initialization depends only on this index and on the level
* and seed arguments.
*
* The programs in this module are assumed to be called by the OpenMP master
* thread on all MPI processes simultaneously.
*
*
*******************************************************************************/

#define RANLUX_GPU_C

#include <stdlib.h>
#include <stdio.h>
#include <limits.h>
#include "gpu.h"
#include "random_gpu.h"
extern "C" {
#include "lattice.h"
#include "utils.h"
}
#include "global.h"
#include "utils_gpu.h"

static int get_ip(int n) {
    int np[4];

    np[3] = n % NPROC3;
    n /= NPROC3;
    np[2] = n % NPROC2;
    n /= NPROC2;
    np[1] = n % NPROC1;
    n /= NPROC1;
    np[0] = n;

    return ipr_global(np);
}

void start_ranlux_gpu(int level, int seed) {
    int my_rank, max_seed, loc_seed;
    int np, n, iprms[2];

    if (NPROC > 1) {
        iprms[0] = level;
        iprms[1] = seed;

        MPI_Bcast(iprms, 2, MPI_INT, 0, MPI_COMM_WORLD);

        error_gpu((iprms[0] != level) || (iprms[1] != seed), 1, "start_ranlux [ranlux.c]", "Input parameters are not global");
    }

    max_seed = INT_MAX / (NPROC * NRANLUX);
    error_root((level < 0) || (level > 1) || (seed < 1) || (seed > max_seed), 1, "start_ranlux [ranlux.c]",
               "Parameters are out of range");

    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &np);
    error_gpu(np != NPROC, 1, "start_ranlux [ranlux.c]", "Actual number of MPI processes does not match NPROC");
    loc_seed = 0;

    for (n = 0; n < NPROC; n++) {
        if (get_ip(n) == my_rank) { loc_seed = seed + n * NRANLUX * max_seed; }
    }

    /*
   rlxs_init_gpu(NRANLUX,level,loc_seed,max_seed);
   */
    rlxd_init_gpu(level + 1, loc_seed, max_seed);
}

/*
void export_ranlux(int tag,char *out)
{
   int my_rank,iw,endian;
   int dmy,tag0,tag1;
   int n,ip,ns,k;
   stdint_t lsize[10];
   MPI_Status stat;
   FILE *fout=nullptr;

   MPI_Comm_rank(MPI_COMM_WORLD,&my_rank);

   error_gpu(init==0,1,"export_ranlux [ranlux.c]",
         "The ranlux generators are not initialized");

   dmy=1;
   tag0=mpi_tag();
   tag1=mpi_tag();
   iw=0;
   endian=endianness();
   ns=alloc_state();

   if (my_rank==0)
   {
      fout=fopen(out,"wb");
      error_root(fout==nullptr,1,"export_ranlux [ranlux.c]",
                 "Unable to open output file");

      lsize[0]=(stdint_t)(tag);
      lsize[1]=(stdint_t)(NPROC0);
      lsize[2]=(stdint_t)(NPROC1);
      lsize[3]=(stdint_t)(NPROC2);
      lsize[4]=(stdint_t)(NPROC3);

      lsize[5]=(stdint_t)(L0);
      lsize[6]=(stdint_t)(L1);
      lsize[7]=(stdint_t)(L2);
      lsize[8]=(stdint_t)(L3);

      lsize[9]=(stdint_t)(NTHREAD);

      if (endian==BIG_ENDIAN)
         bswap_int(10,lsize);

      iw+=fwrite(lsize,sizeof(stdint_t),10,fout);
   }

   for (n=0;n<NPROC;n++)
   {
      ip=get_ip(n);

      if (ip>0)
      {
         if (my_rank==0)
         {
            MPI_Send(&dmy,1,MPI_INT,ip,tag0,MPI_COMM_WORLD);
            MPI_Recv(rlxs_state,ns,MPI_INT,ip,tag1,MPI_COMM_WORLD,&stat);
         }
         else if (my_rank==ip)
         {
            get_state();
            MPI_Recv(&dmy,1,MPI_INT,0,tag0,MPI_COMM_WORLD,&stat);
            MPI_Send(rlxs_state,ns,MPI_INT,0,tag1,MPI_COMM_WORLD);
         }
      }
      else if (my_rank==0)
         get_state();

      if (my_rank==0)
      {
         for (k=0;k<ns;k++)
            state[k]=(stdint_t)(rlxs_state[k]);

         if (endian==BIG_ENDIAN)
            bswap_int(ns,state);

         iw+=fwrite(state,sizeof(stdint_t),ns,fout);
      }
   }

   if (my_rank==0)
   {
      error_root(iw!=(10+NPROC*ns),1,"export_ranlux [ranlux.c]",
                 "Incorrect write count");
      fclose(fout);
   }
}


int import_ranlux(char *in)
{
   int my_rank,ir,endian;
   int dmy,tag0,tag1;
   int n,ip,ns,k;
   stdint_t lsize[10];
   MPI_Status stat;
   FILE *fin=nullptr;

   MPI_Comm_rank(MPI_COMM_WORLD,&my_rank);

   if (init==0)
      start_ranlux(0,1);

   dmy=1;
   tag0=mpi_tag();
   tag1=mpi_tag();
   ir=0;
   endian=endianness();
   ns=alloc_state();

   if (my_rank==0)
   {
      fin=fopen(in,"rb");
      error_root(fin==nullptr,1,"import_ranlux [ranlux.c]",
                 "Unable to open input file");

      ir+=fread(lsize,sizeof(stdint_t),10,fin);

      if (endian==BIG_ENDIAN)
         bswap_int(10,lsize);

      n=0;
      n|=(lsize[1]!=(stdint_t)(NPROC0));
      n|=(lsize[2]!=(stdint_t)(NPROC1));
      n|=(lsize[3]!=(stdint_t)(NPROC2));
      n|=(lsize[4]!=(stdint_t)(NPROC3));

      n|=(lsize[5]!=(stdint_t)(L0));
      n|=(lsize[6]!=(stdint_t)(L1));
      n|=(lsize[7]!=(stdint_t)(L2));
      n|=(lsize[8]!=(stdint_t)(L3));

      n|=(lsize[9]!=(stdint_t)(NTHREAD));

      error_root(n!=0,1,"import_ranlux [ranlux.c]",
                 "Lattice size, process grid or OpenMP thread no mismatch");
   }

   for (n=0;n<NPROC;n++)
   {
      ip=get_ip(n);

      if (my_rank==0)
      {
         ir+=fread(state,sizeof(stdint_t),ns,fin);

         if (endian==BIG_ENDIAN)
            bswap_int(ns,state);

         for (k=0;k<ns;k++)
            rlxs_state[k]=(int)(state[k]);
      }

      if (ip>0)
      {
         if (my_rank==0)
         {
            MPI_Send(rlxs_state,ns,MPI_INT,ip,tag1,MPI_COMM_WORLD);
            MPI_Recv(&dmy,1,MPI_INT,ip,tag0,MPI_COMM_WORLD,&stat);
         }
         else if (my_rank==ip)
         {
            MPI_Recv(rlxs_state,ns,MPI_INT,0,tag1,MPI_COMM_WORLD,&stat);
            MPI_Send(&dmy,1,MPI_INT,0,tag0,MPI_COMM_WORLD);
            reset_state();
         }
      }
      else if (my_rank==0)
         reset_state();
   }

   if (my_rank==0)
   {
      n=(int)(lsize[0]);
      error_root(ir!=(10+NPROC*ns),1,"import_ranlux [ranlux.c]",
                 "Incorrect read count");
      fclose(fin);
   }

   MPI_Bcast(&n,1,MPI_INT,0,MPI_COMM_WORLD);

   return n;
}


void save_ranlux(void)
{
   int nlxs,nlxd;

   if (rlxs_save==nullptr)
   {
      nlxs=rlxs_size();
      nlxd=rlxd_size();

      rlxs_save=malloc((nlxs+nlxd)*sizeof(int));
      rlxd_save=rlxs_save+nlxs;

      error_loc(rlxs_save==nullptr,1,"save_ranlux [ranlux.c]",
                "Unable to allocate state arrays");
   }

   rlxs_get(rlxs_save);
   rlxd_get(rlxd_save);
}


void restore_ranlux(void)
{
   error_loc(rlxs_save==nullptr,1,"restore_ranlux [ranlux.c]",
             "The state of the ranlux generator was not previously saved");

   rlxs_reset(rlxs_save);
   rlxd_reset(rlxd_save);
}
*/
