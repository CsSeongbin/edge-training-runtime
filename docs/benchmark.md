# Device profiling

Device profiling measures operator latency, tensor transfer throughput, and available memory for the [memory planner](planner.md). Export a benchmark bundle using `training-analyze` or `training-capture` with `--benchmark-out <dir>`. The bundle contains the physical kernel specifications, call sequence, C++ benchmark harness, and profile collector.

## Build and run

From the exported benchmark directory, build for Android arm64-v8a with the NDK:

```sh
cmake -S . -B build \
    -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 \
    -DANDROID_STL=c++_shared
cmake --build build
```

Copy the benchmark executable, manifest, and backend library to the device along with the matching NDK `libc++_shared.so` and any device-specific dependencies. Run the following commands on the device:

```sh
# Kernel timings and both idle and overlapped throughput with the bundled adapter
WORKLOAD_NATIVE_CONFIG=./device-config.json \
    ./workload_bench manifest.json ./libworkload_backend.so ./new-scratch.bin 4 3 > diagnostic.json

# Transfer benchmark only
./workload_bench manifest.json --transfer-only ./new-scratch.bin 4 3 > idle.json
```

The default benchmark measures standalone kernel latency and load/offload throughput both at idle and during kernel execution. Pass `--no-overlap` after `COPY_CORE` to collect idle-only transfer rates for a contention-unaware plan. `--overlap` explicitly selects the default. The `--transfer-only` command always measures idle transfers.

The `IO_CORE` and `COPY_CORE` arguments specify CPU affinity for the UFS and memcpy workers, respectively. Set either to `-1` to retain its existing affinity. The benchmark creates a new scratch file on the storage under test rather than opening an existing file. Allow sufficient free space; the write test performs actual storage writes. The harness does not pre-exhaust WriteBooster or change device frequencies.

### Optimized build

The generic build submits Direct I/O requests in batches and collects their completions. Add `-DWORKLOAD_OPTIMIZED=ON` to the CMake configuration to link the prebuilt Android ARM64 objects, which use rolling AIO and persistent memcpy workers.

The `transfer_backend` and `backend` fields in `run.json` identify the selected implementations. Reprofile older results that do not contain these fields. See [Native kernels](native.md#build-options) for the optimized archive requirements.

### Collect the profile

Copy the production backend's `run.json` back to the host and run the collector from the bundle directory.

```sh
python collect.py manifest.json run.json scheduler-input.json
```

The collector writes a scheduler input after validating the device and backend, production graph READY state, memory samples, bidirectional transfer measurements, and at least one measured route for every required kernel. A default run sets `with_overlap: true` and requires overlap samples for every measured route. An idle-only run sets `with_overlap: false`.

The bundled adapter's `diagnostic.json` contains per-kernel and transfer results for inspection. The collector requires production mode, which verifies the full workload's routes and bindings.

### Prepare a resident workload

Export a new bundle with `training-analyze ... --benchmark-out out/device-bench --production-bundle`. This writes `production.json` with the bundle ID, per-call storage bindings, physical storage byte counts, and `assets` offsets. The layout uses one physical allocation per storage and one allocation per shared workspace pool.

Prepare an input image with exactly `asset_bytes` bytes. For each entry in `assets`, place the storage's initial bytes at its listed offset. Use `graph.json` to resolve tensor aliases, dtype, stride, and weight layout. This image uses the all-resident profiling layout. An executable emitted by `training-plan` provides its own asset offsets in `assets.json`.

Add both paths to the device configuration passed through `WORKLOAD_NATIVE_CONFIG`.

```json
{
  "enabled_pus": ["cpu"],
  "memory_backend": "rpcmem",
  "production_layout": "production.json",
  "production_assets": "tensors.bin"
}
```

Run the kernel benchmark command and direct its output to `run.json`. The backend selects one supported route per call signature in the order requested by `enabled_pus`, verifies the layout, and runs a warm-up step with the bound buffers before reporting READY. Per-kernel timing uses separate fixtures and the same prepared routes. The resident buffers remain allocated through the final memory sample. This mode requires enough memory for the complete resident graph.

The bundle ID ties together `graph.json`, `manifest.json`, `run.json`, and `scheduler-input.json`. The graph preserves per-layer backing storage, aliases, and call order. The planner reconstructs the kernel specification for every call and checks it against the measured specification. Re-export older bundle formats and profile with the new manifest.

## Measurement methodology

### Kernel latency

The manifest groups calls by identical operator role, input/output order, shape, dtype, aliasing, layout, chunk geometry, and operator arguments in `kernels`. The `calls` field retains the original execution order and call counts.

Each supported route is warmed up once with prepared inputs, then measured three times from host submission to synchronous completion. By default, the benchmark also repeatedly executes the same kernel while measuring transfer throughput, with three samples per direction for each route.

### Transfer throughput

Loads move data from UFS through staging into a cached RPC working buffer; offloads reverse that path. Read, write, and memcpy stages share a single serial transfer lane.

| Parameter | Default |
| --- | --- |
| Payload size | 24 MiB |
| Direct I/O read request | 4 MiB |
| Direct I/O write request | 256 KiB |
| Rolling AIO queue depth (both directions) | 4 |
| Memcpy chunk | 16 KiB |

The benchmark records storage, memcpy, and end-to-end wall time separately in `run.json`. Throughput is the median of `payload / wall time` across repetitions. The reported rates apply to the tested payload and queue configuration.

### Memory budget

The planner's budget is based on the smaller available-memory sample taken immediately after setup and after kernel warm-up and fixture release, plus the size of already allocated tensors that the plan can reuse.

The backend reports one entry per verified physical backing allocation in `resident_tensor_bytes`. The collector sums those entries. Internal QNN allocations affect the available-memory measurement after setup, as does OS and other process activity. Verify per-session virtual mapping limits separately.

Standalone host memory estimates describe tensor demand and do not substitute for the measured device budget.

## Native adapter

By default, CMake builds `libworkload_backend.so` from the included [native sources](native.md). Set `-DNATIVE_KERNEL_ROOT=/path/to/core` to use a compatible external implementation. Set `WORKLOAD_NATIVE_CONFIG` to the path of the device's runtime configuration JSON.

The adapter connects the following operators where supported by the backend:

- Single-PU dense MatMul and BMM
- Selected elementwise, reduction, and AdamW operators
- Bias-free packed and native projections
- Resident table embedding lookup, matrix transpose copies, and optimizer step counters
- CPU reference kernels for tiled GQA, vocabulary projection, shifted cross-entropy, and associated gradients

`native_lower.hpp` converts Python kernel specifications to C++ `Operator`, `Tensor`, and `View` objects, preserving shape, dtype, stride, and byte offset. Supported projections lower to dense `mm` or packed `hmx_packed_mm`. The plan executor uses the same lowering.

The benchmark prepares routes and kernel handles once and uses them for both warm-up and timing. Diagnostic results list unimplemented routes as empty arrays. Production mode stops before READY if any required operator has no route.

### Implement a backend

Use `backend.hpp` to connect device-specific kernel implementations to the benchmark harness.

| Interface | Contract |
| --- | --- |
| `prepare` | Prepare the model's actual NPU sessions, graphs, buffer imports, and warm-up |
| `routes` | Invoke the actual kernels through completion fences; keep inputs valid for each repetition |
| `release_fixtures` | Release temporary profiling allocations only |
| `Ready.production_graphs_resident` | Set only after verifying production sessions and all final bindings |

READY from a standalone kernel backend is diagnostic only. Mark views and transposes bound during setup as `alias_only` only if their input and output share the same backing allocation and no physical copy occurs. Physical transpose, packing, and copy operations require their own measured cost.

## Measure memory from an existing runtime

If an existing runtime has prepared the model and is waiting at its storage gate, use the benchmark on the same device to measure additional allocatable memory. Save the `SYNTHETIC_READY` JSON emitted by the current runtime as `setup.json`:

```sh
./workload_bench --ready-memory setup.json
```

The measurement checks the session roles and worker PIDs, and compares the device/inode of each reported DMA-BUF file descriptor with the receipt. With a deployment manifest, each session must report its buffers. The legacy input format allows omitted buffer metadata. The reported `additional_tensor_budget_bytes` is the minimum observed headroom across the device and worker cgroups. Measure the actual QNN-mapped byte count separately.

### Custom NPU session layouts

For layouts other than the original four- or six-role configurations, supply a deployment manifest:

```sh
./workload_bench --ready-memory setup.json deployment.json
```

| File | Required fields |
| --- | --- |
| `deployment.json` | `manifest_id`, `session_graphs` (required graph IDs by session role) |
| `setup.json` | Matching `manifest_id`, `ready_boottime_ns`, and per-role `cdsp_sessions` containing `status`, `graphs`, `pid`, and `buffers` |

The declared sessions and graph IDs must match the READY receipt, and the recorded file descriptors and processes must still be live. Multiple sessions may share a host PID. The original single-argument form remains supported.

## Source layout

Paths are relative to `src/training_workload/benchmark/`.

| File | Description |
| --- | --- |
| `bundle.py` | Normalize tensor IDs (`T0`, `T1`, ...) and backing IDs (`S0`, `S1`, ...), construct manifests, export bundles |
| `bench.cpp` | Kernel and transfer timing; READY memory measurements |
| `collect.py` | Profile validation, median measurements, scheduler input |
| `backend.hpp`, `native_backend.cpp` | Backend interface and default native adapter |
| `native_lower.hpp` | Convert kernel specifications to C++ operators and tensor views |
| `transfer.hpp`, `transfer.cpp` | Aligned staging, Direct I/O, AIO, and memcpy workers |
| `CMakeLists.txt`, `json.hpp` | Build configuration and vendored nlohmann/json header |
