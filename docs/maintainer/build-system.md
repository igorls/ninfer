# 构建系统

NInfer builds from its source tree with CMake 3.28+ and C++/CUDA 20.
The fork uses CUDA 13.3 on Windows and Linux; upstream uses CUDA 13.4. Product commands and prerequisites are in the
[README](../../README.md#quick-start); test and measurement workflows live in
[tests](../../tests/README.md) and [benchmarks](../../bench/README.md).

## 编译目标

`NINFER_TARGET` 为每个 build directory 选择一个目标：

| 目标 | 系统 | 后端 / 架构 |
|---|---|---|
| `rtx5090` (default; RTX 5090 and RTX PRO 6000 Blackwell) | Windows 11 / Linux x86-64 | CUDA `sm_120a` |
| `arc_b70` (Intel Arc Pro B70, Xe2-HPG) | Windows 11 / Linux x86-64 | SYCL `intel_gpu_bmg_g31` (Level Zero) |

DGX Spark/SM121a and AArch64 are deferred in this fork. The selector rejects them;
imported target-private sources are not part of a supported build.

平台配置在 CUDA toolchain 检测前解析，验证系统、架构和 build directory 一致性。
修改编译目标或 compiler 使用独立构建目录。维护入口为
[NinferPlatform.cmake](../../cmake/NinferPlatform.cmake)与
[CMakePresets.json](../../CMakePresets.json)。

The same selection generates `<build-dir>/generated/core/target.h` from
[`src/core/platform.h.in`](../../src/core/platform.h.in). Internal consumers explicitly include
`core/target.h`; `ninfer_internal_includes()` supplies its private include root.
`NINFER_TARGET_RTX5090`, `NINFER_TARGET_SPARK`, `NINFER_TARGET_ARC_B70`, `NINFER_BACKEND_CUDA`,
and `NINFER_BACKEND_SYCL` are defined as 0 or 1, so test them with `#if`.
These definitions do not propagate into public headers or third-party targets.

Target identity and capabilities are distinct. The generated target header maps each target to
`NINFER_SHARED_PHYSICAL_MEMORY` and `NINFER_EXPERT_OFFLOAD` independently. Memory planning uses the
former; model offload entry points use the latter. Shared physical memory is not a Spark identity
test, and lack of shared memory does not itself imply CPU expert support. CMake still owns
target-private translation units and dependencies; macros handle small differences within shared
sources, not whole implementation catalogs. Benchmark reference data belongs to
[`bench/common/roofline.h`](../../bench/common/roofline.h), selected by target identity.

小组件直接列源文件，大组件使用明确的 `sources.cmake`。每个实现一个编译 owner，
新增文件显式注册；不递归扫描目录或自动发现 shape。Manifest 按 `CMAKE_CURRENT_LIST_DIR`
定位文件，新增 manifest 不自动要求新增 library。

可共享源码注册一次，target-private route 由各自 manifest 选择。
AVX CPU executor/MoE 只进入 x86 目标；Spark 不编译这些对象。
Op 自己保留 format/shape 分派和调优，CMake 不成为另一套 runtime registry。

配置选项与实际 target 以 [根 CMake](../../CMakeLists.txt)、
[src](../../src/CMakeLists.txt)和[依赖声明](../../cmake/Dependencies.cmake)为准。
模型加载、控制与设备执行保持不同依赖边界；runtime 通过 contracts/support 组织它们，
不让通用 Core/Artifact 依赖模型或 Ops。

`NINFER_ENABLE_DISTRIBUTED` 控制执行组及通信后端。启用时需要 NCCL；Spark 同时编译 Native
RDMA 后端并通过 pkg-config 查找 `libibverbs`。关闭时不发现或链接这些通信依赖。
系统库正常安装，vendor 源码固定在仓库；配置阶段不下载依赖。
编译器、Python 和本地依赖路径放入忽略的 `CMakeUserPresets.json`。

Core, Artifact and Ops are always present. An Ops development build disables both Engine and Apps;
it does not discover FFmpeg, libjpeg, curl, Jinja, XGrammar or spdlog. Engine adds FFmpeg, libjpeg and the frontend
libraries. Apps or Engine tests add product input, logging and serving support, including curl and
spdlog. A Python 3 interpreter is found when tests are enabled. Standalone Python suites and
conversion/evaluation scripts run separately from CMake and CTest.

Shared CPU topology, affinity, worker startup and `TaskPool` belong to the ordinary C++
`ninfer_cpu` library, linked with hwloc >= 2.5 and Threads. The x86 collective executor and CPUID
implementation belong to `ninfer_cpu_executor`, compiled only for `rtx5090`. CPU MoE, model execution
when built with offload, and executor tests/benchmarks link it explicitly. Artifact Host page population uses shared
worker startup/affinity facilities directly, without depending on the arithmetic executor.
Linux direct-file I/O uses liburing >= 2.5. Windows uses its native overlapped-I/O implementation.
Its registered files and buffers are caller-owned; the queue creates no CUDA resources or threads.

CUDA 13.3 and Python 3.11 describe the fork environment, not configuration version gates.
FFmpeg is discovered without a version floor. The libcurl 7.85 minimum follows the use of
`CURLOPT_PROTOCOLS_STR` and `CURLOPT_REDIR_PROTOCOLS_STR`. Actual API support is checked by compilation.

The checked-in presets use `build/` for Blackwell CUDA targets and `build-b70/` for Intel Arc Pro B70:

- `release` / `arc-b70-release`: product binaries;
- `dev` / `arc-b70-dev`: products, tests and benchmarks;
- `ops` / `arc-b70-ops`: Core, Artifact and Ops with their tests and benchmarks.

Use separate build directories when changing compilers or component configuration.

Each has a matching build preset; development presets also have test presets. For example:

```bash
cmake --preset dev
cmake --build build -j
ctest --preset dev
```

Spark 使用 `dgx-spark-*`；分布式另启用对应选项。独立 build tree 防止目标、缓存和产物混用。
具体选项默认值直接查 CMake，测试与测量命令分别见
[tests](../../tests/README.md)和[bench](../../bench/README.md)。

```json
{
  "version": 6,
  "configurePresets": [
    {
      "name": "local-ops",
      "inherits": "ops",
      "binaryDir": "${sourceDir}/build/local-ops",
      "cacheVariables": {
        "CMAKE_CUDA_COMPILER": "/path/to/cuda/bin/nvcc",
        "Python3_EXECUTABLE": "/path/to/python3"
      },
      "environment": {
        "PKG_CONFIG_PATH": "/path/to/deps/lib/pkgconfig:$penv{PKG_CONFIG_PATH}"
      }
    }
  ]
}
```

There is no installed SDK, package export or configure-time dependency download.

## Windows (MSVC)

Windows 11 with Visual Studio 2026 (MSVC 19.51) and CUDA 13.3 is a native build and runtime
platform of this fork. Use the Visual Studio generator and a build directory per configuration:

```powershell
cmake -S . -B build-win -G "Visual Studio 18 2026" -DCMAKE_CUDA_ARCHITECTURES=120a `
  -DFFMPEG_ROOT=<ffmpeg shared distribution> -DCURL_ROOT=<libcurl install> `
  -DHWLOC_ROOT=<hwloc install> -DJPEG_ROOT=<libjpeg-turbo SDK> `
  -DNINFER_BUILD_APPS=ON -DBUILD_TESTING=ON
cmake --build build-win --config Release -j
ctest --test-dir build-win -C Release
```

- FFmpeg and libcurl are located from `FFMPEG_ROOT` and `CURL_ROOT` (their `include/`, `lib/`
  and `bin/`) instead of pkg-config, whose `.pc` files in those distributions describe MinGW
  link lines. `FFMPEG_ROOT` defaults to the LGPL distribution because release builds bundle it;
  never ship a GPL FFmpeg.
- MSVC compiles every source as UTF-8 (`/utf-8`), gives CUDA's host pass the conforming
  preprocessor (`/Zc:preprocessor`, required by CCCL), defines `NOMINMAX`, and disables C++20
  module scanning.
- Windows has no rpath. CTest prepends CUDA, FFmpeg, libjpeg, hwloc and libcurl `bin/` directories to each
  test's `PATH`; a product install ships those DLLs beside the executables.
- Host code that differs by platform keeps both branches in one place: `core/platform.h`
  (process id, terminal detection, calendar time), `core/wide_multiply.h` (exact 64x64-bit
  products; MSVC has no `unsigned __int128`) and `artifact/file_io.cpp` (positional and
  unbuffered reads through `ReadFile`).
- The Artifact materialization test's CUDA fault injection relies on GNU ld `--wrap`; on MSVC
  only its recovery check runs.
- Expert-cache and PLE CUDA error injection require ELF symbol interposition and run on Linux.
  Windows retains their ordinary storage, upload, lifetime and recovery cases; the expert-cache
  executable explicitly reports that its injected CUDA-failure cases are skipped.
- CPU benchmark accounting uses `GetProcessTimes` on Windows and process CPU accounting on Linux.
  Loading reports use peak working set on Windows and peak RSS on Linux, both in KiB; compare
  memory measurements within the same operating system.
- The Visual Studio generator can report success after skipping a stale target. Confirm that an
  edited translation unit's object or library timestamp moved before measuring a binary.
- Visual Studio 18 (MSVC toolset `14.52`) headers currently trigger a `cudafe++` access violation
  (`0xC0000005`) under CUDA 13.3 on `<__msvc_string_view.hpp>`. Until CUDA updates its front-end
  for `14.52`, prepend the MSVC `14.44` (`Visual Studio 2022`) STL include directory ahead of
  `14.52` in `INCLUDE` when building with `14.52` + Ninja, or select the `14.44` / `14.51` toolset.
- On Linux systems with a small `/tmp` tmpfs (`< 3 GiB`), `nvcc -dlink` on `ninfer_ops` can run out
  of space; set `TMPDIR` to a larger filesystem when linking.

## Intel Arc Pro B70 (`NINFER_TARGET=arc_b70`, SYCL / Level Zero)

`NINFER_TARGET=arc_b70` selects the Intel SYCL / Level Zero backend (`NINFER_BACKEND_SYCL=1`,
AOT target `intel_gpu_bmg_g31`) with `ninfer_sycl_library()` applying `-fsycl`,
`-fsycl-targets=intel_gpu_bmg_g31`, and `-Xs "-options -cl-intel-greater-than-4GB-buffer-required"`
so contiguous weight arenas can exceed 4 GiB. `ninfer_core` and `ninfer_ops` own all SYCL and
ESIMD translation units; public and internal headers do not leak `<sycl/sycl.hpp>` to host callers.

- **Windows 11 toolchain**: Visual Studio 2022 Build Tools (`VS2022INSTALLDIR`), Intel oneAPI
  `2026.1.1` DPC++/C++ compiler (`icx`, `IntelLLVM` with MSVC-like CLI), Ninja, and Windows
  dependency roots (`FFMPEG_ROOT`, `CURL_ROOT`, `HWLOC_ROOT`, `JPEG_ROOT`, `Python3_EXECUTABLE`).
- **Supported model and converter recipe**: Muse Glimmer 1.5
  (`MuseGlimmerForConditionalGeneration`, including text, Vision, DFlash2 speculative decoding,
  and SYCL command-graph `DecodeGraph` replay) is enabled by default while CUDA-only model
  families (`NINFER_ENABLE_QWEN3_5`, `NINFER_ENABLE_QWEN4_EXP`, `NINFER_ENABLE_INKLING2`,
  `NINFER_ENABLE_GEMMA_EMBEDDING2`) default to `OFF`. The recommended native integer converter
  recipe is `muse_glimmer_1_5_30b_arc_b70` (`Q4_G64_FP16` text layers, `Q8_G32_FP16` output head /
  Vision layers / DFlash2 projections, `BF16` token embedding and Vision/DFlash2 adapter and conv
  projections); `NVFP4_MUL` and `MXFP8` linear routes remain supported for artifact compatibility.
- **IEEE-precise floating point**: `icx` defaults to `/fp:fast` (enabling MXCSR FTZ/DAZ in
  `main()` and `-ffinite-math-only`), so root `CMakeLists.txt` passes `/fp:precise` on Windows
  (`-fp-model=precise` on Linux) for `IntelLLVM` to match MSVC/GCC/Clang IEEE-754 semantics in
  serving validation (`std::isfinite`/subnormals), runtime logic, and host FP64 oracles.
- **Runtime DLLs**: `cmake/Dependencies.cmake` prepends the oneAPI compiler `bin/` directory to
  `NINFER_RUNTIME_DLL_DIRS` alongside `FFmpeg`, `hwloc`, `libjpeg-turbo`, and `libcurl`. Built
  `arc_b70` product binaries carry zero CUDA/NVIDIA DLL dependencies.

Load the oneAPI environment into PowerShell (`setvars.bat intel64`), then configure, build, and
test using the `arc-b70-*` presets (put local paths in gitignored `CMakeUserPresets.json` or pass
them on the command line):

```powershell
$env:VS2022INSTALLDIR = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
cmd.exe /c '"C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 >nul && set' | ForEach-Object {
  if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') }
}

# Product release binaries (build-b70/)
cmake --preset arc-b70-release `
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx -DCMAKE_MAKE_PROGRAM=<path/to/ninja.exe> `
  -DFFMPEG_ROOT=<ffmpeg> -DCURL_ROOT=<curl> -DHWLOC_ROOT=<hwloc> -DJPEG_ROOT=<libjpeg-turbo>
cmake --build build-b70 -j

# Full dev build (products, Core/Artifact/Ops/Runtime/Serve/Supervisor tests, benchmarks)
cmake --preset arc-b70-dev `
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx -DCMAKE_MAKE_PROGRAM=<path/to/ninja.exe> `
  -DFFMPEG_ROOT=<ffmpeg> -DCURL_ROOT=<curl> -DHWLOC_ROOT=<hwloc> -DJPEG_ROOT=<libjpeg-turbo> `
  -DPython3_EXECUTABLE=<path/to/python.exe>
cmake --build build-b70 -j
ctest --preset arc-b70-dev --output-on-failure
```

## Targets and dependencies

`cmake/Dependencies.cmake` discovers system CUDA (for `rtx5090`) or IntelSYCL (for `arc_b70`), Threads, FFmpeg and conditional curl (as
`ninfer::ffmpeg` and `ninfer::libcurl`), and exposes the repository-pinned JSON/HTTP headers and
conditional spdlog library. External include requirements follow their consuming targets.
`ninfer::httplib` carries `CPPHTTPLIB_ZLIB_SUPPORT` and `CPPHTTPLIB_ZSTD_SUPPORT`, so every
httplib consumer decodes gzip, deflate and zstd request bodies and encodes responses. Windows links
the vendored static `ninfer_zlib` and `ninfer_zstd` (`third_party/zlib`, `third_party/zstd`; see
their `README.ninfer.md`), which add no runtime DLL. Linux links the system `zlib` and `libzstd`
(1.4 or later) through pkg-config, the copies its libcurl and FFmpeg normally load: a second static
copy in the executable would interpose on theirs.
`cmake/NinferTargets.cmake` provides private project includes and the two CUDA archive policies.

`src/CMakeLists.txt` explicitly enters the component directories. Each component's
`CMakeLists.txt` owns its targets, dependency visibility and compile properties:

| Component | Targets |
|---|---|
| `core/` | `ninfer_core` |
| `artifact/` | `ninfer_artifact` |
| `text/` | `ninfer_text`, including bundled utf8proc C source |
| `media/` | `ninfer_media_decode` |
| `ops/` | `ninfer_ops`, `ninfer_nvfp4_non_rdc` |
| `models/` | `ninfer_model_loading`, `ninfer_model_control`, `ninfer_model_execution` |
| `runtime/` | `ninfer_runtime_support`, `ninfer_engine` and its `ninfer::engine` alias |
| `product/` | media acquisition, prompt input and logging libraries |
| `serve/` | `ninfer_serve` |

Component declaration order is not the execution dependency graph: CMake resolves named target
links during generation. Model control and execution can refer to the runtime support target declared
later; support links Core, while Engine links model execution and its control dependencies. The
ownership and dependency contracts are defined by [Engine architecture](engine-architecture.md) and
[Op development](op-development.md).

### Shared-library boundary

Products, tests and benchmarks link the same internal component libraries. These are shared on
Linux and static on Windows:

| Target | Contents |
|---|---|
| `ninfer_cpu` | Portable CPU topology and task pool |
| `ninfer_core` | Storage, transfers, CUDA/SYCL execution and resource primitives |
| `ninfer_ops` | GPU Ops and their host dispatch |
| `ninfer_cpu_executor` | RTX 5090 collective CPU executor |
| `ninfer_moe_cpu` | RTX 5090 CPU MoE dispatch and ISA implementations |

Shared libraries are written to `<build-dir>/lib/`. Apps, tests and benchmarks retain their own
output directories. Build RPATH uses `$ORIGIN` for in-tree dependencies: moving a build's binaries
requires preserving their relative layout with `lib/`. External dependencies retain their discovered
search paths. Running from the build tree needs no `LD_LIBRARY_PATH` setup.

Artifact, model, runtime and test-support targets remain static libraries. The non-RDC CUDA archive
and CPU ISA object libraries are position-independent inputs to their owning shared libraries;
consumers do not embed another copy of them. CPU arithmetic qualification archives remain private
to the tests that select restricted ISA routes.

Project CUDA targets use the shared CUDA host runtime. Each CUDA shared library owns its device
link and registration; host functions connect library boundaries. Device functions and variables do
not form a cross-library interface. Host symbols retain normal C++ linkage, including internal
entries used by existing qualification tests. These are build-tree libraries, not an exported SDK
or a versioned ABI.

`LINK_DEPENDS_NO_SHARED` avoids relinking consumers for shared-library implementation changes.
The build still brings their dependency targets up to date. Header dependencies and link-command
changes rebuild affected consumers normally. Library types are explicit; `BUILD_SHARED_LIBS` does
not select a second NInfer linkage mode. Project defaults are set after third-party declarations.

## Explicit source ownership

Small components list their sources directly. Larger components include local `sources.cmake`
manifests which use `target_sources(<owner> PRIVATE ...)`. Included manifests anchor file paths
with `CMAKE_CURRENT_LIST_DIR`; `include()` does not change `CMAKE_CURRENT_SOURCE_DIR`.

- Every implementation under `src/` has one target owner and one explicit registration.
- Ops register implementations through their owning family manifests. Shared weight-input
  preparation and compile policy are owned by `src/ops/CMakeLists.txt`.
- Linear separates shared kernel and projection manifests. Format manifests list explicit sources
  and shape filenames with their actual `.cpp`/`.cu` extensions.
- Models use `ninfer_model_loading` for definitions and immutable backing,
  `ninfer_model_control` for Sessions, Frontends and context directories, and
  `ninfer_model_execution` for RankPrograms, physical storage, Ops composition and Graphs.
  Native loading, Session, execution and RankProgram manifests own architecture sources;
  `common/qwen/sources.cmake` assigns shared Frontend and Vision sources to their control or
  execution owner. Shared bindings and context/MoE mechanisms have explicit target entries.
  `common/moe/execution.*` owns the shared GPU calls; `schedule.*` bounds model-facing offload
  planning and traversal. `common/moe/offload/` is compiled only for `rtx5090`.
  Runtime startup orchestration links model execution; native startup planners only depend on
  runtime support/contracts. Checkpoints/recipes do not define additional compile owners.
- New files require an explicit manifest edit. New families require an explicit parent include.
  There is no recursive glob, directory discovery or generated shape/dispatch registry.

Adding a source manifest does not require another library. Add a target only for a meaningful
dependency, reuse or compilation boundary. Shape semantics, supported domains and finite
dispatch remain in C++; CMake only selects translation units. A family may explicitly include
`${NINFER_TARGET}/sources.cmake` where target-private implementations exist. Shared sources are
registered once in the parent; a target must not include another target's private route catalog.
No automatic directory scan, missing-file fallback or global shape registry selects implementations.

## CUDA compilation boundaries

`ninfer_core` and `ninfer_ops` enable separable compilation (RDC) and resolve device symbols in
their own shared-library builds. Keep these device-link boundaries explicit; CUDA consumers do
not repeat the Ops device link or embed its fatbins.

`ninfer_ops_non_rdc` disables separable compilation and device-symbol resolution. Its sources have
no external device calls and use whole-translation-unit compilation for instruction support
(such as `setmaxnreg`) or measured register allocation. Their owning family manifests register
these sources into the non-RDC target; host launchers connect them to the normal Ops. All three
CUDA targets retain `-lineinfo`.

Source-list maintenance must preserve language, architecture, RDC mode, device-link ownership
and numerical compiler options. Splitting a manifest does not reduce kernel instantiation work
or justify combining shape translation units or enabling unity builds.

## Consumers and verification

`apps/CMakeLists.txt` explicitly defines the three product executables. Tests and benchmarks
include their domain registrations without creating new CMake subdirectories, preserving
`<build-dir>/tests/`, `<build-dir>/bench/` and CTest working directories. The helpers are local to those
consumers. Tests explicitly name their linked libraries; public-header and pure-host checks keep
their isolated include/link requirements.

Linear, LinearAdd and LinearSwiGLU reuse compiled test support libraries. Oracle options apply
to those libraries themselves as well as the test executables. Test variants, skip return codes,
interop commands and special linker options belong with the affected registrations.
Failure-injection executables export only their replacement symbols through
`ninfer_test_interpose()`. Their replacements call the next shared-library definition through
the test-only `symbol_interpose.h` helper. This exercises calls made inside shared libraries without
adding production fault hooks; link-time `--wrap` does not intercept those calls.

For build-organization changes, compare configured target/source ownership, compile flags,
device links and CTest commands/properties; check the relevant option combinations, build the
affected targets and run their behavioral tests. A shape-source edit should rebuild its own
translation unit plus necessary downstream links. Build-time or inference-speed claims require
measurements at that scope.
