# Native kernels

The native library provides the C++ kernel and device interfaces used by the benchmark and plan executor. Both select a PU and prepare a kernel before execution, then reuse the prepared handle for subsequent calls.

## Backends

| Backend | Implementation |
| --- | --- |
| CPU | Generic FP16 MatMul, packed-layout computation, and other CPU operators |
| GPU | OpenCL kernels, compiled programs, and reusable buffer imports |
| NPU | FP16 MatMul/BMM and selected elementwise operators through an external QNN bridge |

Available routes depend on the device backend. The current planner selects a single processing unit per operator call. See [native adapter coverage](benchmark.md#native-adapter) for the supported graph operations.

## Build options

The default build compiles the generic native sources. The optimized build links `prebuilt/android-arm64/libworkload_optimized.a`, which contains the backend, FP16 CPU MatMul, packed NPU host path, rolling AIO, and persistent memcpy worker implementations.

The optimized archive targets Android arm64-v8a (API 31+) with Android NDK r30. Both builds use the same OpenCL GPU path.

Supply the device's OpenCL and QNN libraries, QNN bridge, and graph assets separately. For build commands, see [optimized benchmarks](benchmark.md#optimized-build) and [runtime templates](runtime.md#runtime-templates).

## Source layout

Paths are relative to `src/training_workload/native/`.

| File | Description |
| --- | --- |
| `include/mobile_ft/core.hpp` | Shared types: `Tensor`, `Operator`, `Trace`, `Allocation`, `View`, `Backend`, `PreparedKernel` |
| `src/backend.cpp` | Route selection, kernel preparation, and execution for CPU/OpenCL/QNN |
| `src/cpu_matmul.cpp`, `cpu_matmul.hpp` | Generic FP16 MatMul and packed-layout CPU computation |
| `src/io.cpp` | 4 KiB-aligned tensor allocation, RPCMem/FD handling, and buffer release |
| `src/trace.cpp`, `common.cpp` | Trace and storage handling, route validation, alignment, JSON and file utilities |
| `cpu_layout_policy.hpp`, `tp_timing.hpp` | CPU layout materialization policy and PU timing types |
| `support/qnn_bridge_abi.h` | QNN bridge graph descriptors, input/output buffers, execution status, and function table |
| `CMakeLists.txt` | Generic and optimized builds |

The generic Direct I/O and memcpy workers live in `benchmark/transfer.cpp`. The optimized build takes those workers from the Android archive. The separate Llama training path is described in [Training step](runtime.md#training-step).
