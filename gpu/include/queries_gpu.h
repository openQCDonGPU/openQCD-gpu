
/*******************************************************************************
*
* File queries_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2009-2012, 2016 Martin Luescher, Isabel Campos
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Full-lattice predicates over GPU field-validity tags.
*
* static int QueryUMatchUd(void), QueryUsapMatchUd(void)
*     Return whether the corresponding gauge field matches the double field.
* static int QueryUdbufUp2date(void), QueryBstapUp2date(void), QueryFtsUp2date(void)
*     Return whether the double boundary buffer, staples, or field tensor is current.
* static int QuerySwUp2date(void), QuerySwSapUp2date(void), QuerySwdUp2date(void)
*     Return whether the indicated clover field is current.
* static int QuerySwEInverted(void), QuerySwOInverted(void), QuerySwSapEInverted(void), QuerySwSapOInverted(void), QuerySwdEInverted(void), QuerySwdOInverted(void)
*     Return whether the indicated parity of the clover field is inverted.
* static int QueryAwUp2date(void), QueryAwhatUp2date(void)
*     Return whether the indicated little Dirac operator is current.
* static int QueryUdPhaseSet(void)
*     Returns whether the double gauge boundary phase is applied.
* static void set_queries_gpu(void)
*     Registers the predicates for every GPU lattice query.
*
*
*******************************************************************************/

#define QUERIES_GPU_H

#if (defined FLAGS_GPU_C)

static int (*query_fcts[(int)(QUERIES_GPU) + 1])(void) = { NULL };

static int QueryUMatchUd(void) {
    return (lat.u == lat.ud);
}

static int QueryUsapMatchUd(void) {
    return (lat.usap == lat.ud);
}

static int QueryUdbufUp2date(void) {
    return ((lat.ud > 0) && (lat.udbuf == lat.ud));
}

static int QueryBstapUp2date(void) {
    return ((lat.ud > 0) && (lat.bstap == lat.ud));
}

static int QueryFtsUp2date(void) {
    return ((lat.ud > 0) && (lat.fts == lat.ud));
}

static int QuerySwUp2date(void) {
    return ((lat.u > 0) && (lat.sw[0] == lat.u));
}

static int QuerySwSapUp2date(void) {
    return (lat.ud > 0) && (lat.swsap[0] == lat.ud);
}

static int QuerySwEInverted(void) {
    return (lat.sw[1] == 1);
}

static int QuerySwOInverted(void) {
    return (lat.sw[2] == 1);
}

static int QuerySwSapEInverted(void) {
    return (lat.swsap[1] == 1);
}

static int QuerySwSapOInverted(void) {
    return (lat.swsap[2] == 1);
}

static int QuerySwdUp2date(void) {
    return ((lat.ud > 0) && (lat.swd[0] == lat.ud));
}

static int QuerySwdEInverted(void) {
    return (lat.swd[1] == 1);
}

static int QuerySwdOInverted(void) {
    return (lat.swd[2] == 1);
}

static int QueryAwUp2date(void) {
    return ((lat.ud > 0) && (lat.aw == lat.ud));
}

static int QueryAwhatUp2date(void) {
    return ((lat.ud > 0) && (lat.awh == lat.ud));
}

static int QueryUdPhaseSet(void) {
    return (lat.phase == 1);
}

static void set_queries_gpu(void) {
    query_fcts[(int)(U_MATCH_UD_GPU)] = QueryUMatchUd;
    query_fcts[(int)(UDBUF_UP2DATE_GPU)] = QueryUdbufUp2date;
    query_fcts[(int)(BSTAP_UP2DATE_GPU)] = QueryBstapUp2date;
    query_fcts[(int)(FTS_UP2DATE_GPU)] = QueryFtsUp2date;
    query_fcts[(int)(SW_UP2DATE_GPU)] = QuerySwUp2date;
    query_fcts[(int)(SW_E_INVERTED_GPU)] = QuerySwEInverted;
    query_fcts[(int)(SW_O_INVERTED_GPU)] = QuerySwOInverted;
    query_fcts[(int)(SWD_UP2DATE_GPU)] = QuerySwdUp2date;
    query_fcts[(int)(SWD_E_INVERTED_GPU)] = QuerySwdEInverted;
    query_fcts[(int)(SWD_O_INVERTED_GPU)] = QuerySwdOInverted;
    query_fcts[(int)(AW_UP2DATE_GPU)] = QueryAwUp2date;
    query_fcts[(int)(AWHAT_UP2DATE_GPU)] = QueryAwhatUp2date;
    query_fcts[(int)(UD_PHASE_SET_GPU)] = QueryUdPhaseSet;
    query_fcts[(int)(SWSAP_UP2DATE_GPU)] = QuerySwSapUp2date;
    query_fcts[(int)(SWSAP_E_INVERTED_GPU)] = QuerySwSapEInverted;
    query_fcts[(int)(SWSAP_O_INVERTED_GPU)] = QuerySwSapOInverted;
    query_fcts[(int)(USAP_MATCH_UD_GPU)] = QueryUsapMatchUd;
}

#endif
