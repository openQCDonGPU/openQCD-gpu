/*******************************************************************************
*
* File sums_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Reduction functors for CUDA vector types and Ns_GPU complex vectors.
*
* __host__ __device__ __forceinline__ float3 operator()(const float3 &a, const float3 &b) const
*     Returns the component-wise sum of two float3 values.
*
* __host__ __device__ __forceinline__ float2 operator()(const float2 &a, const float2 &b) const
*     Returns the component-wise sum of two float2 values.
*
* __host__ __device__ __forceinline__ double2 operator()(const double2 &a, const double2 &b) const
*     Returns the component-wise sum of two double2 values.
*
* __host__ __device__ __forceinline__ double3 operator()(const double3 &a, const double3 &b) const
*     Returns the component-wise sum of two double3 values.
*
* __host__ __device__ __forceinline__ oqcd_double4 operator()(const oqcd_double4 &a, const oqcd_double4 &b) const
*     Returns the component-wise sum of two oqcd_double4 values.
*
* __host__ __device__ __forceinline__ nsv_t operator()(const nsv_t &a, const nsv_t &b) const
*     Returns the component-wise sum of two Ns_GPU complex vectors.
*
*******************************************************************************/

#ifndef SUMS_H
#define SUMS_H
#include "global.h"
#include "data_gpu.h"
struct sum_f3 {
    __host__ __device__ __forceinline__ float3 operator()(const float3 &a, const float3 &b) const {
        return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
    }
};

struct sum_f2 {
    __host__ __device__ __forceinline__ float2 operator()(const float2 &a, const float2 &b) const {
        return make_float2(a.x + b.x, a.y + b.y);
    }
};

struct sum_d2 {
    __host__ __device__ __forceinline__ double2 operator()(const double2 &a, const double2 &b) const {
        return make_double2(a.x + b.x, a.y + b.y);
    }
};

struct sum_d3 {
    __host__ __device__ __forceinline__ double3 operator()(const double3 &a, const double3 &b) const {
        return make_double3(a.x + b.x, a.y + b.y, a.z + b.z);
    }
};

struct sum_d4 {
    __host__ __device__ __forceinline__ oqcd_double4 operator()(const oqcd_double4 &a, const oqcd_double4 &b) const {
        return make_oqcd_double4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
};

typedef struct {
    complex_dble v[Ns_GPU];
} nsv_t;

struct sum_v {
    __host__ __device__ __forceinline__ nsv_t operator()(const nsv_t &a, const nsv_t &b) const {
        nsv_t r = { { 0.0 } };
        for (int k = 0; k < Ns_GPU; k++) {
            r.v[k].re = a.v[k].re + b.v[k].re;
            r.v[k].im = a.v[k].im + b.v[k].im;
        }
        return r;
    }
};

#endif
