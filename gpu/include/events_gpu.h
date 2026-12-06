
/*******************************************************************************
*
* File events_gpu.h
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2009, 2010, 2012, 2016 Martin Luescher, Isabel Campos
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Full-lattice event handlers that update GPU field-validity tags.
*
* static void LatUpdatedU(void), LatUpdatedUd(void)
*     Mark the single- or double-precision gauge field newly updated.
* static void LatAssignedUd2u(void), LatAssignedUd2usap(void)
*     Mark the derived gauge field as matching the double-precision field.
* static void LatCopiedBndUd(void), LatSetBstap(void), LatComputedFts(void)
*     Mark the double boundary buffer, boundary staples, or field tensor current.
* static void LatShiftedUd(void)
*     Updates the double gauge tag and invalidates its copied boundary.
* static void LatErasedSw(void), LatErasedSwd(void), LatErasedSwsap(void)
*     Invalidate all tags of the respective clover field.
* static void LatComputedSwd(void)
*     Marks the double clover field current and its inverse tags invalid.
* static void LatAssignedSwd2sw(void), LatAssignedSwd2swsap(void)
*     Copy double-clover validity tags to the single or SAP clover field.
* static void LatInvertedSwdE(void), LatInvertedSwdO(void), LatInvertedSwE(void), LatInvertedSwO(void), LatInvertedSwSapE(void), LatInvertedSwSapO(void)
*     Toggle the indicated parity's clover inverse tag.
* static void LatErasedAw(void), LatErasedAwhat(void), LatComputedAw(void), LatComputedAwhat(void)
*     Invalidate or mark current the indicated little Dirac operator.
* static void LatSetUdPhase(void), LatUnsetUdPhase(void)
*     Record whether the double gauge boundary phase is applied.
* static void set_events_gpu(void)
*     Registers the handlers for every GPU lattice event.
*
*
*******************************************************************************/

#define EVENTS_GPU_H

#if (defined FLAGS_GPU_C)

static void (*event_fcts[(int)(EVENTS_GPU) + 1])(void) = { NULL };

static void LatUpdatedU(void) {
    lat.u = next_tag();
}

static void LatUpdatedUd(void) {
    lat.ud = next_tag();
}

static void LatAssignedUd2u(void) {
    lat.u = lat.ud;
}

static void LatAssignedUd2usap(void) {
    lat.usap = lat.ud;
}

static void LatCopiedBndUd(void) {
    lat.udbuf = lat.ud;
}

static void LatSetBstap(void) {
    lat.bstap = lat.ud;
}

static void LatShiftedUd(void) {
    lat.ud = next_tag();
    lat.udbuf = 0;
}

static void LatComputedFts(void) {
    lat.fts = lat.ud;
}

static void LatErasedSw(void) {
    lat.sw[0] = 0;
    lat.sw[1] = 0;
    lat.sw[2] = 0;
}

static void LatErasedSwd(void) {
    lat.swd[0] = 0;
    lat.swd[1] = 0;
    lat.swd[2] = 0;
}

static void LatErasedSwsap(void) {
    lat.swsap[0] = 0;
    lat.swsap[1] = 0;
    lat.swsap[2] = 0;
}

static void LatComputedSwd(void) {
    lat.swd[0] = lat.ud;
    lat.swd[1] = 0;
    lat.swd[2] = 0;
}

static void LatAssignedSwd2sw(void) {
    lat.sw[0] = lat.swd[0];
    lat.sw[1] = lat.swd[1];
    lat.sw[2] = lat.swd[2];
}

static void LatInvertedSwdE(void) {
    lat.swd[1] ^= 0x1;
}

static void LatInvertedSwdO(void) {
    lat.swd[2] ^= 0x1;
}

static void LatInvertedSwE(void) {
    lat.sw[1] ^= 0x1;
}

static void LatInvertedSwO(void) {
    lat.sw[2] ^= 0x1;
}

static void LatAssignedSwd2swsap(void) {
    lat.swsap[0] = lat.swd[0];
    lat.swsap[1] = lat.swd[1];
    lat.swsap[2] = lat.swd[2];
}

static void LatInvertedSwSapE(void) {
    lat.swsap[1] ^= 0x1;
}

static void LatInvertedSwSapO(void) {
    lat.swsap[2] ^= 0x1;
}

static void LatErasedAw(void) {
    lat.aw = 0;
}

static void LatErasedAwhat(void) {
    lat.awh = 0;
}

static void LatComputedAw(void) {
    lat.aw = lat.ud;
}

static void LatComputedAwhat(void) {
    lat.awh = lat.ud;
}

static void LatSetUdPhase(void) {
    lat.phase = 1;
}

static void LatUnsetUdPhase(void) {
    lat.phase = 0;
}

static void set_events_gpu(void) {
    event_fcts[(int)(UPDATED_U_GPU)] = LatUpdatedU;
    event_fcts[(int)(UPDATED_UD_GPU)] = LatUpdatedUd;
    event_fcts[(int)(ASSIGNED_UD2U_GPU)] = LatAssignedUd2u;
    event_fcts[(int)(COPIED_BND_UD_GPU)] = LatCopiedBndUd;
    event_fcts[(int)(SET_BSTAP_GPU)] = LatSetBstap;
    event_fcts[(int)(SHIFTED_UD_GPU)] = LatShiftedUd;
    event_fcts[(int)(COMPUTED_FTS_GPU)] = LatComputedFts;
    event_fcts[(int)(ERASED_SW_GPU)] = LatErasedSw;
    event_fcts[(int)(ERASED_SWD_GPU)] = LatErasedSwd;
    event_fcts[(int)(COMPUTED_SWD_GPU)] = LatComputedSwd;
    event_fcts[(int)(ASSIGNED_SWD2SW_GPU)] = LatAssignedSwd2sw;
    event_fcts[(int)(INVERTED_SWD_E_GPU)] = LatInvertedSwdE;
    event_fcts[(int)(INVERTED_SWD_O_GPU)] = LatInvertedSwdO;
    event_fcts[(int)(INVERTED_SW_E_GPU)] = LatInvertedSwE;
    event_fcts[(int)(INVERTED_SW_O_GPU)] = LatInvertedSwO;
    event_fcts[(int)(ERASED_AW_GPU)] = LatErasedAw;
    event_fcts[(int)(ERASED_AWHAT_GPU)] = LatErasedAwhat;
    event_fcts[(int)(COMPUTED_AW_GPU)] = LatComputedAw;
    event_fcts[(int)(COMPUTED_AWHAT_GPU)] = LatComputedAwhat;
    event_fcts[(int)(SET_UD_PHASE_GPU)] = LatSetUdPhase;
    event_fcts[(int)(UNSET_UD_PHASE_GPU)] = LatUnsetUdPhase;
    event_fcts[(int)(ASSIGNED_UD2USAP_GPU)] = LatAssignedUd2usap;
    event_fcts[(int)(ASSIGNED_SWD2SWSAP_GPU)] = LatAssignedSwd2swsap;
    event_fcts[(int)(INVERTED_SWSAP_E_GPU)] = LatInvertedSwSapE;
    event_fcts[(int)(INVERTED_SWSAP_O_GPU)] = LatInvertedSwSapO;
    event_fcts[(int)(ERASED_SWSAP_GPU)] = LatErasedSwsap;
}

#endif
