# openQCD on GPU

A GPU port of the openQCD lattice QCD simulation code, combining openQCD 2.4.2
with CUDA/NVHPC modules and CPU/GPU check programs. This project is maintained
separately from upstream openQCD.

[Citation](#citation) ·
[Releases](https://github.com/openQCDonGPU/openQCD-gpu/releases) ·
[Issues](https://github.com/openQCDonGPU/openQCD-gpu/issues) ·
[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

## Get the source

Download a source snapshot from the release page, or clone the repository:

```bash
git clone https://github.com/openQCDonGPU/openQCD-gpu.git
cd openQCD-gpu
```

The GPU check and timing programs are built in `gpu/devel`. The bundled upstream
CPU implementation is in `openQCD-2.4.2/`.

## Toolchain Requirements

The GPU build targets NVIDIA GPUs using NVHPC/CUDA, CUDA-aware MPI, cuBLAS
and hwloc. Set the compiler/library paths and accelerator target for your
installation. The examples below use configurable paths and example targets;
choose values appropriate to the system where you build.

## Repository Layout

```text
.
├── openQCD-2.4.2/        # bundled upstream openQCD 2.4.2 source
├── gpu/
│   ├── include/          # GPU headers
│   ├── modules/          # CUDA/NVHPC GPU modules
│   └── devel/            # GPU checks, timing programs, Makefile, test inputs
├── .github/workflows/    # source checks
├── .clang-format
├── LICENSE.md
└── README.md
```

## Build

The main GPU development build is in `gpu/devel`.

Before building, set the required environment variables for your local toolchain:

```bash
export MPI_HOME=/path/to/mpi
export NVHPC_CUDA_HOME=/path/to/cuda
export CUDA_MATH_LIBS=/path/to/nvhpc/math_libs
export GPU_ARCH_OQCD=sm_86
```

Ensure `nvcc` and the host compiler used by your MPI wrappers are available in
`PATH`. Then build the GPU check and timing programs:

```bash
cd gpu/devel
make
```

Useful optional build flags:

```bash
make GPU_ARCH_OQCD=sm_90
```

## Compile-time `-D` Options

`gpu/devel/Makefile` has separate preprocessor-option variables:

- `C_EXTRA_FLAGS` is passed to the bundled openQCD CPU C modules and the
  GPU flag module written in C.
- `CC_EXTRA_FLAGS` is passed to every CUDA translation unit, including GPU
  modules and check programs.

An assignment on the `make` command line replaces the Makefile default; it
does not append to it. The default CPU flags are
`-DDFL_MODES_DBG -DGCR4V_DBG -DFGCR4VD_DBG`. The default CUDA flags are
`-DAFFINITYREPORT -DWITHHWLOC -DUSE_AW_STREAMS -DSCOPED_GPU_MPI_SYNC`
`-DINNER_DEV_SCALARS -DDOUBLE_AW -DNONBLOCKINGCOMMS -DOQCD_NUM_COM_THREADS=8`.

Always clean before rebuilding with a different flag set. The Makefile does
not encode preprocessor options in object-file dependencies.

```bash
cd gpu/devel
make clean
make CC_EXTRA_FLAGS="-DAFFINITYREPORT -DWITHHWLOC -DNONBLOCKINGCOMMS \
  -DUSE_AW_STREAMS -DSCOPED_GPU_MPI_SYNC -DINNER_DEV_SCALARS \
  -DCOMM_SELFTEST"
```

The tables below catalogue project-controlled macros evaluated by the current
`gpu/devel` target and the CPU modules it links. They exclude header guards,
lattice-geometry constants from `global.h`, and compiler-provided macros.

### Communication, topology, and synchronisation

Pass these through `CC_EXTRA_FLAGS`.

| Macro | Default | Meaning and constraints |
| --- | --- | --- |
| `NONBLOCKINGCOMMS` | enabled | Starts all persistent nearest-neighbour MPI requests and completes them in the separate halo-wait call. Select exactly one communication mode. |
| `BLOCKINGCOMMS` | disabled | Starts each persistent request and waits for it immediately. It is the conservative communication-mode alternative. |
| `THREAD_NONBLOCKINGCOMMS` | disabled | Offloads each directional nonblocking exchange to a configurable thread pool. The program requests `MPI_THREAD_MULTIPLE` and aborts if the MPI library does not provide it. |
| `SCOPED_GPU_MPI_SYNC` | enabled | Uses a default-stream synchronisation before GPU/MPI communication and no extra post-wait device synchronisation. Without it, the code synchronises the whole device before and after communication. |
| `OQCD_NUM_COM_THREADS=<n>` | `8` in the Makefile; `4` source fallback | Sets the worker count for `THREAD_NONBLOCKINGCOMMS`; must be at least one. |
| `CHECK_MPI_BUFFER` | disabled | Tracks and locks the shared device-buffer regions associated with persistent MPI requests; intended to diagnose overlapping-buffer use. |
| `COMM_SELFTEST` | disabled | During GPU geometry initialisation, prints rank-neighbour locality and runs device-buffer `MPI_Sendrecv` bandwidth sweeps. `check_comm_gpu` uses this as its structural-verification pass. |
| `USE_ALLREDUCE` | disabled | Replaces the root `MPI_Reduce` plus `MPI_Bcast` implementation of global sums with in-place `MPI_Allreduce`. This changes the MPI reduction tree and can change floating-point roundoff. |
| `MPI_TIMING` | disabled | Prints `clock()` timings around the GPU communication module's broadcasts and global sums. This is diagnostic output, not a reliable end-to-end performance measurement. |
| `WITHHWLOC` | enabled | Compiles hwloc/CUDA topology discovery and binds a rank to CPU processing units local to its selected GPU. Requires the hwloc headers and library supplied by the build environment. |
| `AFFINITYREPORT` | enabled | Emits CPU/GPU affinity diagnostics, including communication-worker placement when threaded communication is used. |

The source chooses modes in the order `NONBLOCKINGCOMMS`, `BLOCKINGCOMMS`,
then `THREAD_NONBLOCKINGCOMMS`; defining more than one is therefore ambiguous
and unsupported. Do not omit all three: although initialisation prints a
blocking-mode message in that case, the halo-start implementation has no
blocking fallback branch. CUDA-aware MPI is required independently of the
selected mode.

### GPU algorithm, precision, and layout options

Pass these through `CC_EXTRA_FLAGS`.

| Macro | Default | Meaning and constraints |
| --- | --- | --- |
| `DOUBLE_AW` | enabled | Uses double-precision link and spinor intermediates in the GPU little-Dirac `Aw` block and communication paths. This changes storage, memory traffic, and floating-point execution. |
| `SU3_EULER_COMPRESSION` | disabled | Stores GPU gauge links as eight real Euler-parameter fields rather than the uncompressed nine complex fields. |
| `SU3_3RD_ROW_COMPRESSION` | disabled | Stores GPU gauge links as six complex fields and reconstructs the remaining row. |
| `USE_AW_STREAMS` | enabled | Runs `Aw_hop_bulk_gpu()` work in a pool of nonblocking CUDA streams and synchronises/destroys the pool before return. |
| `MAX_AW_STREAMS=<n>` | `64` | Sets the compile-time cap for that stream pool. At run time the pool size is `min(Ns_GPU, n)`; choose a positive value. When `n` is below `Ns_GPU`, successive work items reuse the streams. |
| `INNER_DEV_SCALARS` | enabled | Keeps per-step scalar reductions for the GPU GCR4V and FGCR4VD solvers in device scratch memory before copying results to the host. |
| `NDEBUG` | disabled | Suppresses the `cudaGetLastError()` launch check inside `Aw_hop_bulk_gpu()`. It is a debugging switch, not a numerical option. |

`SU3_EULER_COMPRESSION` and `SU3_3RD_ROW_COMPRESSION` are mutually exclusive;
the GPU headers issue a preprocessor error if both are defined. The Makefile's
`build_matrix` target covers the two communication modes
(`NONBLOCKINGCOMMS`, `THREAD_NONBLOCKINGCOMMS`), the three SU(3) layouts (no
compression, Euler, third-row), and `DOUBLE_AW`.

`DOUBLE_AW`, the two compression flags, `INNER_DEV_SCALARS`, and
`USE_ALLREDUCE` can alter storage or floating-point reduction order. Treat a
new combination as a distinct numerical build: run the relevant GPU checks,
compare with the CPU reference where available, and use residuals or norms
rather than requiring bitwise identity. Performance effects also require a
measurement on the intended MPI/GPU system.

### Debugging and reference-solver output

| Macro | Set in | Default | Meaning |
| --- | --- | --- | --- |
| `DFL_MODES_DBG` | `C_EXTRA_FLAGS` | enabled | Prints CPU deflation-mode generation/update diagnostics and enables its stored-mode debugging path. |
| `GCR4V_DBG` | `C_EXTRA_FLAGS`; also `CC_EXTRA_FLAGS` to trace the GPU counterpart | CPU only by default | Prints GCR4V iteration diagnostics. Define it in both variables when comparing the bundled CPU and GPU solvers. |
| `FGCR4VD_DBG` | `C_EXTRA_FLAGS`; also `CC_EXTRA_FLAGS` to trace the GPU counterpart | CPU only by default | Prints FGCR4VD iteration diagnostics. Define it in both variables when comparing the bundled CPU and GPU solvers. |
| `DFL_MODES_DBG_GPU` | `CC_EXTRA_FLAGS` | disabled | Enables GPU deflation-mode diagnostics and is required by `check_dfl_modes_gpu`. |
| `FGCR_DBG` | `C_EXTRA_FLAGS`; also `CC_EXTRA_FLAGS` to trace the GPU counterpart | disabled | Prints flexible-GCR iteration diagnostics, including the deflated SAP-GCR path. Define it in both variables to trace CPU and GPU paths. |
| `CGNE_DBG` | `C_EXTRA_FLAGS`; also `CC_EXTRA_FLAGS` to trace the GPU counterpart | disabled | Prints CGNE iteration diagnostics. Define it in both variables to trace CPU and GPU paths. |
| `MSCG_DBG` | `C_EXTRA_FLAGS` | disabled | Prints diagnostics from the bundled CPU multi-shift conjugate-gradient solver. |
| `TRACK_FLAGS` | both variables | disabled | Traces callers of CPU and GPU flag-state updates and prints the resulting flag state. |

For example, retain the CPU debug defaults while enabling the GPU
deflation-mode check support:

```bash
cd gpu/devel
make clean
make C_EXTRA_FLAGS="-DDFL_MODES_DBG -DGCR4V_DBG -DFGCR4VD_DBG" \
     CC_EXTRA_FLAGS="-DAFFINITYREPORT -DWITHHWLOC -DNONBLOCKINGCOMMS \
       -DUSE_AW_STREAMS -DSCOPED_GPU_MPI_SYNC -DINNER_DEV_SCALARS \
       -DDFL_MODES_DBG_GPU"
```

### CPU-reference instruction-set and safety options

These macros affect only the bundled C modules, so pass them through
`C_EXTRA_FLAGS`; do not add them to `CC_EXTRA_FLAGS`.

| Macro | Default | Meaning and constraints |
| --- | --- | --- |
| `x64` | disabled | Selects the bundled x86-64 SSE inline-assembly paths. Use only on compatible x86-64 hosts with the alignment assumptions required by those routines. |
| `AVX` | disabled | Selects the x86-64 AVX inline-assembly paths and establishes the `x64` layout configuration. It requires an AVX-capable host CPU and assembler. |
| `FMA3` | disabled | Enables FMA3 instructions in selected CPU linear-algebra and SAP-block routines. It requires `AVX` and FMA3 hardware; fused operations can change CPU-reference roundoff. |
| `P4`, `PM`, `P3` | disabled | Select one legacy cache-prefetch profile in the x86 SSE headers. These tune only CPU inline-assembly prefetch distances; they do not establish a performance result on modern systems. |
| `IGNORE_ERRORS` | disabled | Changes the CPU error handlers from `MPI_Abort()` to logging and continuation. Do not use this for validation or production runs because execution can continue after an invalid state is detected. |

For example, an AVX/FMA CPU-reference build requires both selectors:

```bash
cd gpu/devel
make clean
make C_EXTRA_FLAGS="-DDFL_MODES_DBG -DGCR4V_DBG -DFGCR4VD_DBG -DAVX -DFMA3"
```

The bundled upstream tree also contains `FORCE_DBG`, `MDINT_DBG`, and
`RWRAT_DBG`. They instrument force, molecular-dynamics integration, and
rational-reweighting code respectively, but those modules are not compiled by
the current `gpu/devel` target. Passing these flags to this target has no
effect; document them with a separate upstream main-program build if that
build is added later.

Clean build products with:

```bash
make clean
```

## Generate Test Input Files

The check programs use `.in` files in `gpu/devel`. They can be regenerated from
the current global geometry:

```bash
cd gpu/devel
make infiles
```

Optional parameters are forwarded to `utils/glb_extract.sh`:

```bash
make infiles BC=3 ISW=0
make infiles BC=0 ISW=1 CNFG=my_configuration
```

## Run Tests

Run the full GPU check suite:

```bash
cd gpu/devel
make runtests
```

`make runtests` derives the number of MPI ranks from
`openQCD-2.4.2/include/global.h`. The default launcher includes Open MPI options.
Set `MPIRUNTEST` for your MPI installation and use a rank count matching the
`NPROC0 * NPROC1 * NPROC2 * NPROC3` process grid. For a two-rank build:

```bash
make runtests MPIRUNTEST="mpirun -n 2"
```

Run a single check target:

```bash
make run_check_Dw
make run_check_Aw_gpu
make run_check_dfl_modes_gpu
```

Test logs are written next to the executables as `*.log`.

Some tests read gauge configurations. Supply your own configurations in a format
accepted by the bundled openQCD configuration reader, and adjust the applicable
`.in` file's run name, configuration directory/range, geometry and boundary
parameters to match them. Where a check compares CPU and GPU paths, use the same
configuration and compatible parameters for both paths.

Gauge configurations are supplied by the user; they are not bundled with the
source. Use compatible data and matching geometry and boundary settings.

## Validation and source checks

GPU checks run during development. Public snapshots reuse the validation results
for their source candidate; publishing a snapshot does not rerun the GPU matrix.
See [GPU checks](.github/GPU_CHECKS.md) for local testing and the contribution
route. Hosted formatting and secret checks cover public source changes.

## Formatting

Source formatting is checked with `clang-format` using `.clang-format`.

Check all GPU-port files, excluding the bundled upstream `openQCD-2.4.2` tree:

```bash
./gpu/devel/utils/git-hooks-pre-commit --all
```

Use a specific clang-format binary if needed:

```bash
CLANG_FORMAT=clang-format-17 ./gpu/devel/utils/git-hooks-pre-commit --all
```

## Citation

The GPU port is described in

> Rago, A., & Schaefer, S. (2026). *Porting openQCD to GPU architectures.*
> arXiv:2612.26406. https://arxiv.org/abs/2612.26406
>
> Rago, A., & Schaefer, S. (2026). *openQCD on GPU (Version 1.0.0)*
> [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24935531

For scientific work, cite the paper above and the archived software
version. Record the release tag or commit in reproducibility information.
Cite the upstream openQCD publications relevant to the algorithms used as well.

## Licence

See [LICENSING.md](LICENSING.md) for the project licence and its scope, and
[LICENSE.md](LICENSE.md) for the GPL text. Individual source notices remain
applicable. The bundled upstream code retains its
[COPYING](openQCD-2.4.2/COPYING), [README](openQCD-2.4.2/README) and source notices.

## Contributing and support

Use [issues](https://github.com/openQCDonGPU/openQCD-gpu/issues) for bug reports,
portability questions and reproducible performance observations. Read
[CONTRIBUTING.md](CONTRIBUTING.md) before proposing a change. Contact the
maintainers directly for sensitive reports.

## Authors and acknowledgements

Maintained by Antonio Rago and Stefan Schaefer. See [CREDITS.md](CREDITS.md) for
software authors and upstream acknowledgements.

## Releases

Releases contain source, build instructions and check-program inputs. Build the
executables for your own installation. Accepted contributions are integrated and
validated in development, then included in a later source snapshot. Published
snapshots are fixed; corrections are delivered in a new version.
