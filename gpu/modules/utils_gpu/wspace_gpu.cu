
/*******************************************************************************
*
* File wspace_gpu.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* GPU workspace administration for gauge, force, spinor and deflation
* vector fields.
*
* All fields in these workspaces live in device memory and are allocated
* using cudaMalloc. MPI collectives are used to enforce a consistent number of reserved fields across ranks.
*
* Workspaces are managed as stacks:
*   Each alloc_*_gpu() call sets the total number of GPU fields of a
*   given type and frees any previously allocated workspace of that type,
*   provided no fields are currently reserved.
*
*   reserve_*_gpu() reserves a contiguous block of n fields inside the
*   preallocated GPU workspace and returns an array of n device pointers
*   to the base addresses of the fields.
*
*   release_*_gpu() releases the most recently reserved block of fields
*   for that workspace type and returns the number of released fields.
*   Calls to reserve_*_gpu() and release_*_gpu() must match in a
*   last in first out order.
*
* The workspace layout for each type is:
*   type 0 : gauge fields  (wud)
*   type 1 : force fields  (wfd)
*   type 2 : spinor fields (ws)
*   type 3 : double precision spinor fields (wsd)
*   type 4 : single precision deflation vectors (wv)
*   type 5 : double precision deflation vectors (wvd)
*
* Public GPU workspace interface:
*
*   void alloc_wud_gpu(int n)
*     Allocate a workspace of n double precision gauge fields on the GPU.
*
*   su3_dble **reserve_wud_gpu(int n)
*     Reserve a new workspace block of n GPU resident double precision
*     gauge fields and return an array ud[0] to ud[n -1] of device
*     pointers to the base addresses of the fields.
*
*   int release_wud_gpu(void)
*     Release the most recently reserved block of GPU double precision
*     gauge fields and return the number of fields released.
*
*   void alloc_wfd_gpu(int n)
*     Allocate a workspace of n double precision gauge force fields on the
*     GPU. As for alloc_wud_gpu, any previous GPU force workspace is freed
*     if no fields are in use.
*
*   su3_alg_dble **reserve_wfd_gpu(int n)
*     Reserve a new workspace block of n GPU resident double precision
*     gauge force fields and return an array fd[0] to fd[n-1] of
*     device pointers to the base addresses of the fields.
*
*   int release_wfd_gpu(void)
*     Release the most recently reserved block of GPU double precision
*     gauge force fields and return the number of fields released.
*
*   void alloc_ws_gpu(int n)
*     Allocate a workspace of n single precision spinor fields on the GPU.
*     Any previously allocated spinor workspace is freed if no fields are
*     in use.
*
*     If the flag usews is non zero when this function is called, the
*     function resets usews to zero and reinitialises the sharing of the
*     spinor workspace with the double precision spinor workspace by
*     calling wsd_uses_ws() on the CPU side. This keeps CPU and GPU
*     workspace configurations consistent when shared spinor storage is
*     used.
*
*   spinor_field **reserve_ws_gpu(int n)
*     Reserve a new workspace block of n GPU resident single precision
*     spinor fields and return an array s[0] to s[n-1] of device
*     pointers to the base addresses of the fields.
*
*   int release_ws_gpu(void)
*     Release the most recently reserved block of GPU single precision
*     spinor fields and return the number of fields released.
*
*   void alloc_wsd_gpu(int n)
*     Allocate a workspace of n double precision spinor fields on the GPU
*     using an independent double precision spinor workspace wsd.
*     This function may not be called if wsd_uses_ws_gpu() has already
*     been invoked.
*
*   void wsd_uses_ws_gpu(void)
*     Configure the double precision spinor workspace to share the single
*     precision spinor workspace.
*
*   spinor_field_dble **reserve_wsd_gpu(int n)
*     Reserve a new workspace block of n GPU resident double precision
*     spinor fields and return an array sd[0] to sd[n-1] of device
*     pointers to the base addresses of the fields.
*
*   int release_wsd_gpu(void)
*     Release the most recently reserved block of GPU double precision
*     spinor fields and return the number of fields released.
*
*   void alloc_wv_gpu(int n)
*     Allocate a workspace of n single precision deflation vector fields
*     on the GPU. Each field is a complex array of length DFLVOLUME times
*     Ns_GPU.
*
*   complex **reserve_wv_gpu(int n)
*     Reserve a new workspace block of n GPU resident single precision
*     deflation vector fields and return an array v[0] to v[n-1]
*     of device pointers to the base addresses of the fields.
*
*   int release_wv_gpu(void)
*     Release the most recently reserved block of GPU single precision
*     deflation vector fields and return the number of fields released.
*
*   void alloc_wvd_gpu(int n)
*     Allocate a workspace of n double precision deflation vector fields
*     on the GPU. Each field is a complex_dble array of length DFLVOLUME
*     times Ns_GPU.
*
*   complex_dble **reserve_wvd_gpu(int n)
*     Reserve a new workspace block of n GPU resident double precision
*     deflation vector fields and return an array vd[0] to vd[n-1]
*     of device pointers to the base addresses of the fields.
*
*   int release_wvd_gpu(void)
*     Release the most recently reserved block of GPU double precision
*     deflation vector fields and return the number of fields released.
*
*   size_t wsp_msize_gpu(void)
*     Return the total size in bytes of all currently allocated GPU
*     workspaces (wud, wfd, ws, wsd, wv, wvd) on this MPI rank.
*
*******************************************************************************/

#define WSPACE_GPU

#include <stdlib.h>
#include <stdio.h>
extern "C" {
#include "su3.h"
#include "flags.h"
#include "utils.h"
#include "global.h"
}
#include "utils_gpu.h"
#include "gpu.h"

typedef struct {
    int type;
    int n, nres, ires, *nw;
    void **w0, **w;
} wspace_t;

static int *iws = nullptr, usews = 0;
static wspace_t wud = { 0, 0, 0, 0, nullptr, nullptr, nullptr };
static wspace_t wfd = { 1, 0, 0, 0, nullptr, nullptr, nullptr };
static wspace_t ws = { 2, 0, 0, 0, nullptr, nullptr, nullptr };
static wspace_t wsd = { 3, 0, 0, 0, nullptr, nullptr, nullptr };
static wspace_t wv = { 4, 0, 0, 0, nullptr, nullptr, nullptr };
static wspace_t wvd = { 5, 0, 0, 0, nullptr, nullptr, nullptr };

static size_t fld_size(int type) {
    if (type == 0) {
        return sizeof(su3_field_dble) * SU3_FIELD_SIZE * (size_t)(4 * VOLUME);
    } else if (type == 1) {
        return sizeof(su3_alg_dble) * (size_t)(4 * VOLUME);
    } else if (type == 2) {
        return sizeof(spinor) * (size_t)(VOLUME);
    } else if (type == 3) {
        return sizeof(spinor_dble) * (size_t)(VOLUME);
    } else {
        check_sap_dfl_parms_cpu_gpu();

        if (type == 4) {
            return sizeof(complex) * (size_t)(DFLVOLUME * Ns_GPU);
        } else {
            return sizeof(complex_dble) * (size_t)(DFLVOLUME * Ns_GPU);
        }
    }
}

static void alloc_wspace_gpu(int n, wspace_t *wsp, const char *program) {
    int k, iprms[1];
    int type, *nw;
    size_t fsize;
    // double *fd,*fdm;
    void **w0;
    cudaError_t err;

    if (NPROC > 1) {
        iprms[0] = n;
        bcast_int(iprms, 1);
        error_gpu(iprms[0] != n, 1, program, "Parameter n is not global %d %d", iprms[0], n);
    }

    if (n == (*wsp).n) { return; }

    error_gpu((*wsp).nres != 0, 1, program, "Fields are in use");

    if ((*wsp).n > 0) {
        free((*wsp).nw);
        err = cudaFree((*wsp).w0);
        error_check(err);
        free((*wsp).w0);
    }

    (*wsp).n = n;
    (*wsp).nres = 0;
    (*wsp).ires = 0;
    (*wsp).nw = nullptr;
    (*wsp).w0 = nullptr;
    (*wsp).w = nullptr;

    if (n > 0) {
        type = (*wsp).type;

        nw = (int *)malloc(n * sizeof(*nw));
        w0 = (void **)malloc(2 * n * sizeof(*w0));
        error_gpu((nw == nullptr) || (w0 == nullptr), 1, program, "Unable to allocate index arrays");

        fsize = fld_size(type);
        err = cudaMalloc((void **)&(w0[0]), (size_t)(n)*fsize);
        error_check(err);

        for (k = 0; k < n; k++) {
            if (k > 0) { w0[k] = (void *)((char *)(w0[k - 1]) + fsize); }

            nw[k] = 0;
            w0[k + n] = nullptr;
        }

        /*
      if ((type==2)||(type==4))
      {
         f=(float*)(w0[0]);
         fm=f+(fsize/sizeof(float))*(size_t)(n);

      }
      else
      {
         fd=(double*)(w0[0]);
         fdm=fd+(fsize/sizeof(double))*(size_t)(n);

      }
      */

        (*wsp).nw = nw;
        (*wsp).w0 = w0;
        (*wsp).w = w0 + n;
    }
}

static void **reserve_wsp(int n, wspace_t *wsp, const char *program) {
    int i, iprms[1];
    int nfld, nres, ires;
    void **w0, **w;

    if (NPROC > 1) {
        iprms[0] = n;
        bcast_int(iprms, 1);
        error_gpu(iprms[0] != n, 1, program, "Parameter n is not global %d %d", iprms[0], n);
    }

    if (n > 0) {
        nfld = (*wsp).n;
        nres = (*wsp).nres;
        ires = (*wsp).ires;
        w0 = (*wsp).w0;
        w = (*wsp).w;

        error_gpu((nres + n) > nfld, 1, program, "Requested too many fields (tot=%d,use=%d,req=%d)", nfld, nres, n);

        (*wsp).nres += n;
        (*wsp).ires += 1;
        (*wsp).nw[ires] = n;

        for (i = nres; i < (nres + n); i++) {
            w[i] = w0[i];
        }

        return w + nres;
    } else {
        return nullptr;
    }
}

static int release_wsp(wspace_t *wsp) {
    int i, n, nres, ires, *nw;
    void **w;

    nres = (*wsp).nres;
    ires = (*wsp).ires;
    nw = (*wsp).nw;
    w = (*wsp).w;

    if (nres == 0) {
        return 0;
    } else {
        ires -= 1;
        n = nw[ires];
        nres -= n;

        (*wsp).nres = nres;
        (*wsp).ires = ires;
        nw[ires] = 0;

        for (i = nres; i < (nres + n); i++) {
            w[i] = nullptr;
        }

        return n;
    }
}

void alloc_wud_gpu(int n) {
    alloc_wspace_gpu(n, &wud, "alloc_wud_gpu [wspace_gpu.cu]");
}

su3_dble **reserve_wud_gpu(int n) {
    return (su3_dble **)(reserve_wsp(n, &wud, "reserve_wud_gpu [wspace_gpu.cu]"));
}

int release_wud_gpu(void) {
    return release_wsp(&wud);
}

void alloc_wfd_gpu(int n) {
    alloc_wspace_gpu(n, &wfd, "alloc_wfd_gpu [wspace_gpu.cu]");
}

su3_alg_dble **reserve_wfd_gpu(int n) {
    return (su3_alg_dble **)(reserve_wsp(n, &wfd, "reserve_wfd_gpu [wspace_gpu.cu]"));
}

int release_wfd_gpu(void) {
    return release_wsp(&wfd);
}

void alloc_ws_gpu(int n) {
    alloc_wspace_gpu(n, &ws, "alloc_ws_gpu [wspace_gpu.cu]");

    if (usews) {
        usews = 0;
        wsd_uses_ws_gpu();
    }
}

spinor_field **reserve_ws_gpu(int n) {
    return (spinor_field **)(reserve_wsp(n, &ws, "reserve_ws_gpu [wspace_gpu.cu]"));
}

int release_ws_gpu(void) {
    int n;

    n = release_wsp(&ws);
    error_loc((n > 0) && (usews) && (iws[ws.ires] != 0), 1, "release_ws_gpu [wspace_gpu.cu]",
              "Incorrectly ordered ws and wsd release statements");

    return n;
}

void alloc_wsd_gpu(int n) {
    if (usews == 0) {
        alloc_wspace_gpu(n, &wsd, "alloc_wsd_gpu [wspace_gpu.cu]");
    } else {
        error_gpu(1, 1, "alloc_wsd_gpu [wspace_gpu.cu]", "wsd_uses_ws() has previously been called");
    }
}

void wsd_uses_ws_gpu(void) {
    int n, k, *nw;
    void **w;

    if (usews == 0) {
        if (wsd.n == 0) {
            if (iws != nullptr) {
                free(iws);
                free(wsd.nw);
                free(wsd.w);
            }

            iws = nullptr;
            wsd.nres = 0;
            wsd.ires = 0;
            wsd.nw = nullptr;
            wsd.w = nullptr;
            n = ws.n / 2;

            if (n > 0) {
                iws = (int *)malloc(2 * n * sizeof(*iws));
                nw = (int *)malloc(n * sizeof(*iws));
                w = (void **)malloc(n * sizeof(*w));
                error_gpu((iws == nullptr) || (nw == nullptr) || (w == nullptr), 1, "wsd_uses_ws_gpu [wspace_gpu.cu]",
                          "Unable to allocate index arrays");

                for (k = 0; k < (2 * n); k++) {
                    iws[k] = 0;
                }

                for (k = 0; k < n; k++) {
                    nw[k] = 0;
                    w[k] = nullptr;
                }

                wsd.nw = nw;
                wsd.w = w;
            }

            usews = 1;
        } else {
            error_gpu(1, 1, "wsd_uses_ws_gpu [wspace_gpu.cu]", "alloc_wsd() has previously been called");
        }
    }
}

spinor_field_dble **reserve_wsd_gpu(int n) {
    int i, nres, ires, *nw;
    void **w0, **w;

    if (n > 0) {
        if (usews == 0) {
            return (spinor_field_dble **)(reserve_wsp(n, &wsd, "reserve_wsd_gpu [wspace_gpu.cu]"));
        } else {
            nres = wsd.nres;
            ires = wsd.ires;
            nw = wsd.nw;
            w = wsd.w;

            w0 = reserve_wsp(2 * n, &ws, "reserve_ws_gpu [wspace_gpu.cu]");
            iws[ws.ires - 1] = 1;

            wsd.nres += n;
            wsd.ires += 1;
            nw[ires] = n;
            w += nres;

            for (i = 0; i < n; i++) {
                w[i] = w0[2 * i];
            }

            return (spinor_field_dble **)(w);
        }
    } else {
        return nullptr;
    }
}

int release_wsd_gpu(void) {
    int n;

    n = release_wsp(&wsd);

    if ((n > 0) && (usews)) {
        iws[ws.ires - 1] ^= 1;
        (void)(release_wsp(&ws));
    }

    return n;
}

void alloc_wv_gpu(int n) {
    alloc_wspace_gpu(n, &wv, "alloc_wv_gpu [wspace_gpu.cu]");
}

complex **reserve_wv_gpu(int n) {
    return (complex **)(reserve_wsp(n, &wv, "reserve_wv_gpu [wspace_gpu.cu]"));
}

int release_wv_gpu(void) {
    return release_wsp(&wv);
}

void alloc_wvd_gpu(int n) {
    alloc_wspace_gpu(n, &wvd, "alloc_wvd_gpu [wspace_gpu.cu]");
}

complex_dble **reserve_wvd_gpu(int n) {
    return (complex_dble **)(reserve_wsp(n, &wvd, "reserve_wvd_gpu [wspace_gpu.cu]"));
}

int release_wvd_gpu(void) {
    return release_wsp(&wvd);
}

size_t wsp_msize_gpu(void) {
    size_t ntot;

    ntot = 0;

    if (wud.n) { ntot += (size_t)(wud.n) * fld_size(0); }
    if (wfd.n) { ntot += (size_t)(wfd.n) * fld_size(1); }
    if (ws.n) { ntot += (size_t)(ws.n) * fld_size(2); }
    if (wsd.n) { ntot += (size_t)(wsd.n) * fld_size(3); }
    if (wv.n) { ntot += (size_t)(wv.n) * fld_size(4); }
    if (wvd.n) { ntot += (size_t)(wvd.n) * fld_size(5); }

    return ntot;
}
