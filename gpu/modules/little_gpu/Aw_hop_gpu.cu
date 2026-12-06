
/*******************************************************************************
*
* File Aw_hop_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Computation of the hopping terms of the little Dirac operator.
*
*   void set_Awhop_gpu(void)
*     Computes the hopping terms of the double-precision little Dirac
*     operator.
*
* For a description of the little Dirac operator and the associated data
* structures see README.Aw. The computation of the hopping terms and the
* associated communication requirements are outlined in README.Aw_com.
*
* This program is called by the programs in Aw_ops_gpu.cu and is not intended
* to be called from anywhere else (the prototype in little.h is masked
* accordingly). It is assumed to be called by the OpenMP master thread
* on all MPI processes simultaneously.
*
*
*******************************************************************************/

#define AW_HOP_C_GPU

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <omp.h>
extern "C" {
#include "flags.h"
#include "utils.h"
#include "sflds.h"
#include "linalg.h"
#include "sw_term.h"
#include "dirac.h"
#include "block.h"
#include "dfl.h"
#include "little.h"
#include "global.h"
}
#include "little_gpu.h"
#include "gpu.h"
#include "dirac_gpu.h"
#include "dfl_gpu.h"
#include "utils_gpu.h"
#include "vfields_gpu.h"

void set_Awhop_gpu(void) {
    complex_dble **Ahop;
    Aw_dble_t Aw;
    spinor_field **mds;

    Aw = Awop_dble_gpu();
    Ahop = Aw.Ahop;

    mds = get_dfl_subspace_spinor_gpu();

    for (int dir = 0; dir < 4; dir++) {
#if NPROC > 1
        Aw_hop_send_gpu(dir, mds);
#endif
        Aw_hop_bulk_gpu(dir, Ahop, mds);

#if NPROC > 1
        Aw_hop_rcv_gpu(dir, Ahop, mds);
#endif
    }
}
