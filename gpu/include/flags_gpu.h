
/*******************************************************************************
*
* File flags_gpu.h
*
* Copyright (C) 2009-2014, 2016-2018, 2022 Martin Luescher, Isabel Campos
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
*******************************************************************************/

#ifndef FLAGS_GPU_H
#define FLAGS_GPU_H

typedef enum {
    UPDATED_U_GPU,
    UPDATED_UD_GPU,
    ASSIGNED_UD2U_GPU,
    COPIED_BND_UD_GPU,
    SET_BSTAP_GPU,
    SHIFTED_UD_GPU,
    COMPUTED_FTS_GPU,
    ERASED_SW_GPU,
    ERASED_SWD_GPU,
    COMPUTED_SWD_GPU,
    ASSIGNED_SWD2SW_GPU,
    INVERTED_SW_E_GPU,
    INVERTED_SW_O_GPU,
    INVERTED_SWD_E_GPU,
    INVERTED_SWD_O_GPU,
    ERASED_AW_GPU,
    ERASED_AWHAT_GPU,
    COMPUTED_AW_GPU,
    COMPUTED_AWHAT_GPU,
    SET_UD_PHASE_GPU,
    UNSET_UD_PHASE_GPU,
    ASSIGNED_SWD2SWSAP_GPU,
    INVERTED_SWSAP_E_GPU,
    INVERTED_SWSAP_O_GPU,
    ASSIGNED_UD2USAP_GPU,
    ERASED_SWSAP_GPU,
    EVENTS_GPU
} event_gpu_t;

typedef enum {
    U_MATCH_UD_GPU,
    UDBUF_UP2DATE_GPU,
    BSTAP_UP2DATE_GPU,
    FTS_UP2DATE_GPU,
    SW_UP2DATE_GPU,
    SW_E_INVERTED_GPU,
    SW_O_INVERTED_GPU,
    SWD_UP2DATE_GPU,
    SWD_E_INVERTED_GPU,
    SWD_O_INVERTED_GPU,
    AW_UP2DATE_GPU,
    AWHAT_UP2DATE_GPU,
    UD_PHASE_SET_GPU,
    SWSAP_UP2DATE_GPU,
    USAP_MATCH_UD_GPU,
    SWSAP_E_INVERTED_GPU,
    SWSAP_O_INVERTED_GPU,
    QUERIES_GPU
} query_gpu_t;

/* FLAGS_C */
#ifdef TRACK_FLAGS
#define set_flags_gpu(e)                                             \
    do {                                                             \
        message("Call by %s %s %d\n", __FILE__, __func__, __LINE__); \
        _set_flags_gpu((e));                                         \
    } while (0)
#else
#define set_flags_gpu(e) _set_flags_gpu((e))
#endif

extern void _set_flags_gpu(event_gpu_t event);
extern void print_flags_gpu(void);
extern int query_flags_gpu(query_gpu_t query);

#endif
