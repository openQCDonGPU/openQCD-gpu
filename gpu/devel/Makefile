################################################################################
#
#  Makefile for openQCD on GPU: build, link, and regression checks
#
#  This Makefile builds a set of GPU-enabled openQCD check and timing programs
#  together with the required openQCD (CPU) modules and openQCD-GPU modules.
#
#  Environment and toolchain requirements
#    MPI_HOME
#      Prefix of the MPI installation. Used to select
#      mpicc, include paths, and MPI libraries.
#
#    CUDA_HOME
#      Prefix of the CUDA toolkit used with NVHPC/NVCC. Used to select CUDA
#      headers.
#
#    CUDA_MATH_LIBS
#      Prefix of NVIDIA math libraries (e.g. NVHPC math_libs). Used to select
#      headers and library directories for nvcpumath and related components.
#
#  Build targets
#    all
#      Default target. Executes the sequence:
#        rmxeq  - remove previous executables
#        mkdep  - generate dependency (*.d) files
#        mkxeq  - compile and link all executables
#
#    clean
#      Removes objects, dependency files, logs, and built executables.
#
#  Compile and link configuration
#    CFLAGS / C_EXTRA_FLAGS
#      Flags used for C compilation (host-side CPU modules). C_EXTRA_FLAGS can
#      be overridden from the command line, e.g.
#        make C_EXTRA_FLAGS="-DDFL_MODES_DBG"
#
#    CCFLAGS / CC_EXTRA_FLAGS
#      Flags used for CUDA compilation (GPU modules and GPU check programs).
#      CC_EXTRA_FLAGS can be overridden from the command line, e.g.
#        make CC_EXTRA_FLAGS="-DUSE_AW_STREAMS -DNONBLOCKINGCOMMS"
#
#    LOGOPTION
#      Optional logging switches passed through to compilation and link steps
#      (e.g. -mpilog, -mpitrace, -mpianim). Empty by default.
#
#    TAGGED
#      When set to 1, appends a suffix to every executable name encoding the
#      global lattice geometry and the active compilation flags:
#        make TAGGED=1
#      The suffix has the form  _<T0>x<T1>x<T2>x<T3>[_TOKEN...]  where Ti are
#      NPROC<i>*L<i> from global.h and each TOKEN encodes one active flag:
#        THREAD_NONBLOCKINGCOMMS -> TNB     NONBLOCKINGCOMMS        -> NB      BLOCKINGCOMMS        -> B
#        DOUBLE_AW               -> DA
#        SU3_EULER_COMPRESSION   -> SE      SU3_3RD_ROW_COMPRESSION -> S3
#        
#      Example:  check_sap -> check_sap_384x64x64x64_TNB
#
#    build_matrix
#      Builds all 12 combinations of comms x SU3-compression x AW flags, each tagged:
#        [NONBLOCKINGCOMMS, THREAD_NONBLOCKINGCOMMS] x
#        ['', SU3_EULER_COMPRESSION, SU3_3RD_ROW_COMPRESSION] x
#        ['', DOUBLE_AW]
#      Each combination runs a clean first to ensure fresh object files.
#        make build_matrix
#      MATRIX_BASE_FLAGS defaults to CC_EXTRA_FLAGS with the varied flags
#      stripped out; override on the command line to change the invariant base.
#
#  Check and test setup
#    infiles
#      Generates/refreshes input files for all check_* programs using
#      utils/glb_extract.sh and the openQCD global geometry in global.h.
#
#      Optional variables:
#        BC=<value>   adds "-b <value>" to glb_extract.sh
#        ISW=<value>  adds "-s <value>" to glb_extract.sh
#
#      Example:
#        make infiles BC=1 ISW=0
#
#    runtests
#      Runs all executables in $(MAIN_GPU) matching the pattern check_%.
#      Each test is executed with:
#        $(MPIRUNTEST) ./<prog> -i <prog>.in
#      Logs are written to <prog>.log. On failure a non-zero
#      exit status at the end of the test suite.
#
#      The number of MPI ranks NP is extracted from global.h via glb_extract.sh.
#      MPIRUNTEST may be overridden, e.g.
#        make runtests MPIRUNTEST="mpirun -n 4"
#
#    run_<test>
#      Per-test target generated for each program in $(MAIN_GPU), allowing:
#        make run_check_Dw
#
################################################################################


all: mkxeq
.PHONY: all

BUILD_SETUP_GOALS := $(strip $(filter-out clean rmxeq,$(MAKECMDGOALS)))
ifneq ($(MAKECMDGOALS),)
ifeq ($(BUILD_SETUP_GOALS),)
SKIP_BUILD_SETUP := 1
endif
endif

ifeq ($(SKIP_BUILD_SETUP),)
ifndef MPI_HOME
$(error The Makefile assumes the env variable MPI_HOME to be defined)
endif
ifndef NVHPC_CUDA_HOME
$(error The Makefile assumes the env variable NVHPC_CUDA_HOME to be defined)
endif
ifndef CUDA_MATH_LIBS
$(error The Makefile assumes the env variable CUDA_MATH_LIBS to be defined)
endif
endif

SHELL = /bin/bash

OQCD_HOME = ../../openQCD-2.4.2

OQCD_HOME_GPU = ..

CUDA_INCLUDE = ${NVHPC_CUDA_HOME}/include

MPI_INCLUDE = ${MPI_HOME}/include

CUDA_MATH_LIBS_INCLUDE = ${CUDA_MATH_LIBS}/targets/$(shell uname -m)-linux/include

GCC = gcc

NVCC = nvcc

MPICC = $(MPI_HOME)/bin/mpicc

# main programs and modules to be compiled
# CPU-only executables (compiled with mpicc, no GPU); add names here if needed
MAIN =
MAIN_GPU = check_Dw check_Dw_bulk check_dfl_subspace check_set_Aw_gpu check_vfields_gpu\
		check_set_Awhop_gpu check_set_Awblk_gpu check_sw_term_gpu \
		check_update_Awblk_gpu check_set_Awhat_gpu check_Aw_gpu check_dfl_modes_gpu \
		check_sap check_f0 check_dflsapgcr check_sapgcr check_SU3_compression_gpu time_Dops \
		check_frc0 check_comm_gpu

DFL = dfl_geometry dfl_subspace ltl_gcr dfl_sap_gcr dfl_modes 

BLOCK = block blk_grid map_u2blk map_sw2blk map_s2blk blk_geometry

DIRAC = Dw_dble Dw Dw_bnd 

FLAGS = flags_gpu flags lat_parms sap_parms dfl_parms hmc_parms smd_parms action_parms rat_parms

FORCES = frcfcts genfrc tmcg tmcgm xtensor force0

LATTICE = bcnds ftidx uidx geometry geogen

LINALG = salg salg_dble valg valg_dble cmatrix cmatrix_dble liealg

LINSOLV = fgcr fgcr4vd gcr4v cgne mscg

RANDOM = ranlux ranlxs ranlxd gauss ranlux_common

SAP = sap_com blk_solv sap_gcr sap

SFLDS = sflds scom sdcom Pbnd Pbnd_dble unorm

SU3FCTS = chexp su3prod su3ren cm3x3 random_su3

SW_TERM = pauli pauli_dble swalg swexp swflds sw_term

TCHARGE =  ftensor  ftcom

UFLDS = plaq_sum uflds udcom uinit bstap

UTILS = endian error mutils qsum utils wspace futils

ARCHIVE = archive iodat marchive sarchive

VFLDS = vflds vinit vcom vdcom

LITTLE = Aw_gen  Aw_ops Aw_dble Aw ltl_modes Aw_blk Aw_hop Aw_com1 Aw_com2

MDFLDS = mdflds fcom

DEVFCTS = rotud

GPU_MODULES =  Dw_gpu sflds_gpu swflds_gpu uflds_gpu sw_term_gpu uflds_dble_gpu \
			wspace_gpu linalg_gpu  unorm_gpu Dw_bnd_gpu sap_com_gpu cgne_gpu tmcg_gpu \
            plaq_sum_gpu ucom_gpu init_gpu ftensor_gpu sap_gpu fgcr_gpu sap_gcr_gpu \
			dfl_modes_gpu vfields_gpu  Aw_dble_gpu  Aw_ops_gpu \
            Aw_blk_gpu Aw_hop_gpu  Aw_com_gpu vcom_gpu  Awhat_dble_gpu ltl_modes_gpu \
	        ltl_gcr_gpu fgcr4vd_gpu gcr4v_gpu dfl_sap_gcr_gpu utils_gpu ranlux_gpu random_gpu \
			ranlxd_gpu tpool mpi_gpu dfl_subspace_gpu mpi_gpu_utils force0_gpu fcom_gpu bstap_gpu \
			ftcom_gpu banner

MODULES = $(FLAGS) $(FORCES) $(LATTICE) $(LINALG) $(LINSOLV) $(RANDOM) $(UFLDS) \
          $(SU3FCTS) $(UTILS) $(SFLDS) $(TCHARGE) $(SW_TERM) \
          $(DIRAC) $(BLOCK) $(SAP) $(ARCHIVE) $(DFL) $(VFLDS) $(LITTLE) \
	      $(MDFLDS) $(DEVFCTS)

# Logging option (-mpilog or -mpitrace or -mpianim)

LOGOPTION =

# search path for modules

MDIR = ${OQCD_HOME}/modules
MDIRGPU = ${OQCD_HOME_GPU}/modules

VPATH = .:$(MDIR)/flags:$(MDIR)/forces:$(MDIR)/lattice:$(MDIR)/linalg:$(MDIR)/random:\
          $(MDIR)/uflds:$(MDIR)/su3fcts:$(MDIR)/utils:$(MDIR)/sflds:\
          $(MDIR)/tcharge:$(MDIR)/sw_term:$(MDIR)/dirac:$(MDIR)/block:\
		  $(MDIR)/sap:$(MDIR)/linsolv:$(MDIR)/archive:$(MDIR)/dfl:\
          $(MDIR)/vflds:$(MDIR)/little:$(MDIR)/mdflds:$(MDIR)/devfcts:\
		  $(MDIRGPU)/dfl_gpu:$(MDIRGPU)/dirac_gpu:$(MDIRGPU)/forces_gpu:$(MDIRGPU)/lattice_gpu:\
	      $(MDIRGPU)/linalg_gpu:$(MDIRGPU)/linflds_gpu:$(MDIRGPU)/linsolv_gpu:$(MDIRGPU)/little_gpu:$(MDIRGPU)/random_gpu:\
	      $(MDIRGPU)/sap_gpu:$(MDIRGPU)/sw_term_gpu:$(MDIRGPU)/tcharge_gpu:$(MDIRGPU)/uflds_gpu:$(MDIRGPU)/utils_gpu

# additional include directories

INCPATH = ${OQCD_HOME}/include ${OQCD_HOME_GPU}/include . $(CUDA_INCLUDE) $(MPI_INCLUDE) ${CUDA_MATH_LIBS_INCLUDE} \
					${OQCD_HOME_GPU}/modules/dirac_gpu  ${OQCD_HOME_GPU}/modules/random_gpu ${OQCD_HOME_GPU}/modules/linalg_gpu \
					${OQCD_HOME_GPU}/modules/utils_gpu  ${OQCD_HOME_GPU}/modules/sw_term_gpu
# additional libraries

LIBS = m mpi cudart cublas nvcpumath nvc dl cuda hwloc

CLIBS = m mpi 

# Derive NVHPC_HOME (usually two levels up from the CUDA subdir)
NVHPC_HOME ?= $(realpath $(NVHPC_CUDA_HOME)/../..)

LIBPATH = $(MPI_HOME)/lib ${CUDA_MATH_LIBS}/lib64 $(NVHPC_HOME)/compilers/lib

# scheduling and optimization options
C_EXTRA_FLAGS ?= -DDFL_MODES_DBG -DGCR4V_DBG -DFGCR4VD_DBG
#-DTRACK_FLAGS 

CFLAGS = -O2 -fPIE -pedantic -fstrict-aliasing -Wall -Wshadow -Wno-long-long \
          -Wstrict-prototypes -Werror --diag_suppress=nonstd_ellipsis_only_param 

CFLAGS += $(C_EXTRA_FLAGS)

GPU_ARCH_OQCD ?= sm_90

CC_EXTRA_FLAGS ?= -DAFFINITYREPORT -DWITHHWLOC  -DUSE_AW_STREAMS -DSCOPED_GPU_MPI_SYNC -DINNER_DEV_SCALARS -DDOUBLE_AW -DNONBLOCKINGCOMMS -DOQCD_NUM_COM_THREADS=8
#-DCOMM_SELFTEST
#-DFGCR_DBG 
#-DCHECK_MPI_BUFFER 
#-DDOUBLE_AW 
#-DTHREAD_NONBLOCKINGCOMMS
#-DSU3_EULER_COMPRESSION
#-DSU3_3RD_ROW_COMPRESSION
#-DTRACK_FLAGS 
#-DDFL_MODES_DBG_GPU 
#
CCFLAGS = -O2 -lineinfo -arch=$(GPU_ARCH_OQCD) -Xptxas=--warn-on-spills -Xptxas=-dlcm=cg -Xcompiler "-Wall" -rdc=true
# -Wshadow" --keep --keep-dir /tmp/nvcc_keep -rdc=true 
# -Wshadow" -Xptxas=-v  -rdc=true 

CCFLAGS += $(CC_EXTRA_FLAGS)

LFLAGS = -arch=$(GPU_ARCH_OQCD) -g -rdc=true -lineinfo #--keep --keep-dir /tmp/nvcc_keep # -G -lineinfo

LDFLAGS = -g

# ---- Tagged executable names (opt-in: make TAGGED=1) ----------------------
#   Appends _<T0>x<T1>x<T2>x<T3> (global lattice extents from global.h)
#   followed by _<TOKEN> for each active flag in CC_EXTRA_FLAGS:
#        THREAD_NONBLOCKINGCOMMS -> TNB     NONBLOCKINGCOMMS        -> NB      BLOCKINGCOMMS        -> B
#        DOUBLE_AW               -> DA
#        SU3_EULER_COMPRESSION   -> SE      SU3_3RD_ROW_COMPRESSION -> S3
TAGGED ?= 0
ifeq ($(TAGGED),1)

############################## do not change ###################################

GEOM_SUFFIX := $(shell \
  h=${OQCD_HOME}/include/global.h; \
  gv() { grep -E "^#define $$1 " $$h | awk '{print $$3}'; }; \
  echo "$$(( $$(gv NPROC0) * $$(gv L0) ))x$$(( $$(gv NPROC1) * $$(gv L1) ))x$$(( $$(gv NPROC2) * $$(gv L2) ))x$$(( $$(gv NPROC3) * $$(gv L3) ))")

_FSUF :=
ifneq ($(findstring -DTHREAD_NONBLOCKINGCOMMS,$(CC_EXTRA_FLAGS)),)
_FSUF := $(_FSUF)_TNB
endif
ifneq ($(findstring -DDOUBLE_AW,$(CC_EXTRA_FLAGS)),)
_FSUF := $(_FSUF)_DA
endif
ifneq ($(findstring -DSU3_EULER_COMPRESSION,$(CC_EXTRA_FLAGS)),)
_FSUF := $(_FSUF)_SE
endif
ifneq ($(findstring -DSU3_3RD_ROW_COMPRESSION,$(CC_EXTRA_FLAGS)),)
_FSUF := $(_FSUF)_S3
endif
ifneq ($(findstring -DNONBLOCKINGCOMMS,$(CC_EXTRA_FLAGS)),)
_FSUF := $(_FSUF)_NB
endif
ifneq ($(findstring -DBLOCKINGCOMMS,$(CC_EXTRA_FLAGS)),)
_FSUF := $(_FSUF)_B
endif

EXEC_SUFFIX := _$(GEOM_SUFFIX)$(_FSUF)
else
EXEC_SUFFIX :=
endif

MAIN_GPU_FINAL := $(addsuffix $(EXEC_SUFFIX),$(MAIN_GPU))
MAIN_FINAL     := $(addsuffix $(EXEC_SUFFIX),$(MAIN))
# ---------------------------------------------------------------------------

GIT_HDR := $(OQCD_HOME_GPU)/include/openqcd_git_info.h

define gen_git_header
	mkdir -p "$(dir $(GIT_HDR))"; \
	( \
	  unset GIT_DIR GIT_WORK_TREE GIT_COMMON_DIR GIT_INDEX_FILE; \
	  oqcd_source_root=$$(cd "$(OQCD_HOME_GPU)/.." && pwd -P) || exit 1; \
	  oqcd_git_root=$$(git -C "$$oqcd_source_root" rev-parse --show-toplevel 2>/dev/null || true); \
	  oqcd_commit=unknown; \
	  oqcd_describe=unknown; \
	  oqcd_dirty=unknown; \
	  if [ "$$oqcd_git_root" = "$$oqcd_source_root" ]; then \
	    oqcd_commit=$$(git -C "$$oqcd_source_root" rev-parse --short HEAD 2>/dev/null || echo unknown); \
	    oqcd_describe=$$(git -C "$$oqcd_source_root" describe --always --dirty 2>/dev/null || echo unknown); \
	    if git -C "$$oqcd_source_root" diff --quiet && git -C "$$oqcd_source_root" diff --quiet --cached; then \
	      oqcd_dirty=clean; \
	    else \
	      oqcd_dirty=$$( (git -C "$$oqcd_source_root" diff; git -C "$$oqcd_source_root" diff --cached) | gzip -9 | base64 | tr -d '\n'); \
	    fi; \
	  fi; \
	  { \
	    echo "/* auto-generated: do not edit */"; \
	    echo "#ifndef OPENQCD_GIT_COMMIT"; \
	    echo "#define OPENQCD_GIT_COMMIT \"$$oqcd_commit\""; \
	    echo "#endif"; \
	    echo "#ifndef OPENQCD_GIT_DESCRIBE"; \
	    echo "#define OPENQCD_GIT_DESCRIBE \"$$oqcd_describe\""; \
	    echo "#endif"; \
	    echo "#ifndef OPENQCD_GIT_DIRTY"; \
	    echo "#define OPENQCD_GIT_DIRTY \"$$oqcd_dirty\""; \
	    echo "#endif"; \
	  } > "$(GIT_HDR)"; \
	)
endef

ifeq ($(SKIP_BUILD_SETUP),)
$(shell $(gen_git_header))
endif

.PHONY: git_header
git_header:
	@$(gen_git_header)

CC=$(MPICC)
CLINKER=$(CC)

PGMS= $(MAIN) $(MODULES)

CPGMS= $(MAIN_GPU) $(GPU_MODULES)

ifeq ($(SKIP_BUILD_SETUP),)
-include $(addsuffix .d,$(PGMS))  $(addsuffix .d,$(CPGMS))
endif


# rule to make dependencies

$(addsuffix .d,$(PGMS)): %.d: %.c Makefile | git_header
	@ $(GCC)  $< -MM $(addprefix -I,$(INCPATH)) -o $@

$(addsuffix .d,$(CPGMS)): %.d: %.cu | git_header
	@ $(NVCC) -E $(CCFLAGS) -Xptxas=-dlcm=cg -Xcompiler "-isystem $(CUDA_INCLUDE)" $< -MM $(addprefix -I,$(INCPATH)) -o $@


# rule to compile source programs

$(addsuffix .o,$(PGMS)): %.o: %.c Makefile | git_header
	$(CC) $< -c $(CFLAGS) $(LOGOPTION) $(addprefix -I,$(INCPATH))

$(addsuffix .o,$(CPGMS)): %.o: %.cu Makefile | git_header
	$(NVCC)   $< -c $(CCFLAGS) -Xptxas=-dlcm=cg $(LOGOPTION) $(addprefix -I,$(INCPATH))


# rule to link object files

define _cpu_link
$(1)$(EXEC_SUFFIX): $(1).o $(addsuffix .o,$(MODULES)) Makefile
	$(CLINKER) $(1).o $(addsuffix .o,$(MODULES)) $(LFLAGS) $(LOGOPTION) \
        $(addprefix -L,$(LIBPATH)) $(addprefix -l,$(CLIBS)) -o $$@
endef
$(foreach p,$(MAIN),$(eval $(call _cpu_link,$(p))))

define _gpu_link
$(1)$(EXEC_SUFFIX): $(1).o $(addsuffix .o,$(MODULES)) $(addsuffix .o,$(GPU_MODULES)) Makefile
	$(NVCC) $(1).o $(addsuffix .o,$(MODULES)) $(addsuffix .o,$(GPU_MODULES)) $(LFLAGS) $(LOGOPTION) \
        $(addprefix -L,$(LIBPATH)) $(addprefix -l,$(LIBS)) -o $$@
endef
$(foreach p,$(MAIN_GPU),$(eval $(call _gpu_link,$(p))))



# produce executables

mkxeq: $(MAIN_FINAL) $(MAIN_GPU_FINAL) git_header | rmxeq mkdep


# remove old executables

rmxeq:
	@ -rm -f $(MAIN_FINAL) $(MAIN_GPU_FINAL); \
        echo "delete old executables"


# make dependencies

mkdep:  $(addsuffix .d,$(PGMS)) $(addsuffix .d,$(CPGMS)) git_header
	@ echo "generate tables of dependencies"


# clean directory

clean:
	@ -rm -rf *.d *.o *.alog *.clog *.slog .test_failed $(MAIN_FINAL) $(MAIN_GPU_FINAL) $(GIT_HDR)

ifneq ($(NO_COLOR_OUT),1)
_esc := 
_col_bold :=        $(_esc)[1m
_col_norm :=        $(_esc)[0m
_col_background :=  $(_esc)[07m
_col_green :=       $(_esc)[32m
_col_blink :=       $(_esc)[05m
_col_red :=         $(_esc)[31m

_col_test := $(_col_bold)
_col_passed := $(_col_background)$(_col_bold)$(_col_green)
_col_failed := $(_col_background)$(_col_bold)$(_col_blink)$(_col_red)

endif
_cpassed := $(_col_passed) OK $(_col_norm)
_cfailed := $(_col_failed) FAIL $(_col_norm)

GLBSETUP = ./utils/glb_extract.sh 

ifndef NP
NP = $(shell $(GLBSETUP) -n -g ${OQCD_HOME}/include/global.h )
endif

WAIT=wait
ifndef MPIRUNTEST
MPIRUNTEST = ${MPI_HOME}/bin/mpirun -mca pml ucx -n $(NP)
endif

define reset_infile
	echo -n "Preparing $(_col_test)["$(1).in"]$(_col_norm) ..." ; \
	$(GLBSETUP) -g ${OQCD_HOME}/include/global.h -p $(1).in $(2) && echo " $(_cpassed)" || ( echo " $(_cfailed)" ); 
endef

define RUNTEST_template
echo -n "$(_col_test)["$(1)$(EXEC_SUFFIX)"]$(_col_norm) ..." ; rm -f $(1).log ; \
$(MPIRUNTEST) ./$(1)$(EXEC_SUFFIX) -i $(1).in && echo " $(_cpassed)" || ( echo " $(_cfailed)" && tail -n 20 $(1).log && touch .test_failed); \
$(WAIT) ;
endef

runtests: $(MAIN_GPU_FINAL)
	@rm -f .test_failed
	@$(foreach prog,$(filter check_%,$(MAIN_GPU)),$(call RUNTEST_template,$(prog)))
	@if [ -f .test_failed ] ; then exit 1 ; else exit 0 ; fi

define make_test_rule
run_$(1): $(1)$(EXEC_SUFFIX)
	@rm -f .test_failed
	@$(call RUNTEST_template,$(1))
	@if [ -f .test_failed ] ; then exit 1 ; else exit 0 ; fi
endef

$(foreach test,$(MAIN_GPU),$(eval $(call make_test_rule,$(test))))


BC  ?=
ISW ?=
CNFG ?=

# Build options at parse time
OPTS :=
ifneq ($(strip $(BC)),)
OPTS += -b $(BC)
endif
ifneq ($(strip $(ISW)),)
OPTS += -s $(ISW)
endif
ifneq ($(strip $(CNFG)),)
OPTS += -c $(CNFG)
endif

infiles:
	@$(foreach prog,$(filter check_%,$(MAIN_GPU)),$(call reset_infile,$(prog),$(OPTS)))

.PHONY: clean infiles runtests build_matrix $(foreach t,$(MAIN_GPU),run_$(t))

# ---- Matrix build: [NONBLOCKINGCOMMS, THREAD_NONBLOCKINGCOMMS] x
#                    ['', SU3_EULER_COMPRESSION, SU3_3RD_ROW_COMPRESSION] x
#                    ['', DOUBLE_AW]   (12 combinations total) 
# ---------------
# MATRIX_BASE_FLAGS: CC_EXTRA_FLAGS with the varied flags stripped so they
# can be replaced per-combination without duplicates.
MATRIX_BASE_FLAGS ?= $(filter-out \
    -DNONBLOCKINGCOMMS -DTHREAD_NONBLOCKINGCOMMS \
    -DSU3_EULER_COMPRESSION -DSU3_3RD_ROW_COMPRESSION \
    -DDOUBLE_AW,$(CC_EXTRA_FLAGS))

build_matrix:
	+@for comms in NONBLOCKINGCOMMS THREAD_NONBLOCKINGCOMMS; do \
	  for su3 in "" SU3_EULER_COMPRESSION SU3_3RD_ROW_COMPRESSION; do \
	    for aw in "" DOUBLE_AW; do \
		  commsflag=$${comms:+-D$$comms}; \
	      su3flag=$${su3:+-D$$su3}; \
	      awflag=$${aw:+-D$$aw}; \
	      echo ""; \
	      echo "=== $$comms $$su3 $$aw ==="; \
	      $(MAKE) --no-print-directory clean || exit 1; \
	      $(MAKE) --no-print-directory TAGGED=1 CC_EXTRA_FLAGS="$(MATRIX_BASE_FLAGS) $$commsflag $$su3flag $$awflag" || exit 1; \
	    done; \
	  done; \
	done

################################################################################