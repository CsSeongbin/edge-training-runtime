# Android runtime

`workload_runtime` is a C++ executable for Android arm64-v8a (API 31+). It supports two execution paths:

| Path | Input | Execution |
| --- | --- | --- |
| Plan execution | Embedded plan, device configuration, physical tensor image | One scheduled training step |
| `train` | Llama training package and device configuration | Multiple training steps with loss logging and checkpoints |

The paths share an executable but do not yet share the same training implementation. The `train` path keeps tensors in memory and does not execute the memory planner's offloading or recomputation schedule.

## Llama training

The `train` command supports dense Llama models with batch size 1. Start with the [LoRA quickstart](README.md#fine-tune-a-llama-model-on-android) to prepare a small checkpoint, build the runtime, and run on an Android device.

### Prepare a training package

`training-prepare` reads a local Llama configuration, Safetensors weights, and a JSONL dataset. Text rows use the local tokenizer. For tokenized rows, supply `input_ids` and optionally `labels`, using `-100` for targets to skip. The package contains these files.

| File | Contents |
| --- | --- |
| `training.json` | Model and training configuration |
| `weights.f32` | Model weights in row-major FP32 format |
| `batches.jsonl` | Fixed-length token sequences and labels |

For example, prepare LoRA with rank 8 and alpha 16 on the query and value projections:

```sh
training-prepare --mode lora --model ./llama --dataset out/llama-train.jsonl \
    --seq 16 --lora-targets q_proj v_proj --lora-rank 8 --lora-alpha 16 \
    --seed 42 --shuffle --out out/llama-lora
training-runtime-build out/workload_runtime --ndk "$ANDROID_NDK_HOME"
```

Run these commands on the host with the capture dependencies installed and the model and dataset prepared as in the quickstart. LoRA mode initializes the A/B matrices for the selected projections and keeps the original weights frozen.

### Run and resume training

On the device, with the runtime, training package, and device configuration in the working directory:

```sh
./workload_runtime train llama-lora/training.json llama-device.json --out run --steps 2
./workload_runtime train llama-lora/training.json llama-device.json --out run --steps 5 --resume
```

The CPU LoRA example uses an empty device configuration (`{}`). Use a new output directory for the first run. To resume, supply the same training package and output directory with `--resume`. `--steps` is the target total step count; the second command continues to step five rather than running five more steps.

| Output | Contents |
| --- | --- |
| `run/loss.jsonl` | Per-step loss, step duration, and cumulative elapsed time |
| `run/checkpoint.bin` | Trainable parameters, AdamW moments, step counter, and dataset position |

Training also prints loss and timing to the terminal. Dataset position and seed are used to reproduce sample order and LoRA dropout. On resume, the runtime removes log entries beyond the last completed checkpoint.

### Training step

`train.cpp` implements embedding lookup, decoder layers, LM head, shifted cross-entropy, backward, and AdamW. `Tape` records the dependencies needed for backward.

| Mode | Updated parameters | MatMul backend |
| --- | --- | --- |
| LoRA | A and B matrices | CPU by default; QNN optional |
| Full fine-tuning | All model parameters | Dynamic-input native QNN for forward and backward MatMul |

### Full fine-tuning

Prepare a full fine-tuning package on the host.

```sh
training-prepare --mode full --model ./llama --dataset out/llama-train.jsonl \
    --seq 16 --seed 42 --shuffle --out out/llama-full
```

On the device, create `llama-qnn-device.json` with the path to the device's QNN bridge and a backend library named `libQnnHtp.so`.

```json
{
  "qnn_bridge_library": "/data/local/tmp/libnative_qnn_bridge.so",
  "qnn_backend_library": "libQnnHtp.so"
}
```

Copy the package to the device and run the following command from the directory containing the runtime, package, and configuration.

```sh
./workload_runtime train llama-full/training.json llama-qnn-device.json --out full-run --steps 2
```

The QNN MatMul implementation caches graphs by shape and transpose combination. Each call converts the current row-major weights to FP16 tiles; partial results from split-K computation are accumulated in FP32.

Full fine-tuning has been validated using a host-side QNN ABI test bridge. Execution on Android HTP still needs to be verified. The device-specific QNN configuration and bridge must be supplied separately.

### Current limitations

- The `train` path supports dense, unquantized Llama with batch size 1, bias-free projections, SwiGLU, no attention dropout, and default or Llama 3 RoPE. For Qwen, see [graph generation and capture](graph.md).
- Attention scores and vocabulary logits are materialized by the training implementation. The planner's 512-row tiling, offloading, and activation recomputation are not yet integrated into this path.
- Model weights are kept in FP32, so select a model that fits the available memory along with the training state and intermediate tensors.

## Plan execution

### Build a planned executable

Given a physical graph and a collected device profile, run the following command on the host with `ANDROID_NDK_HOME` set:

```sh
training-plan graph.json scheduler-input.json out
```

The default embedded plan is `fastest`, which minimizes predicted step latency. Use `--runtime-plan minimum_transfer` or `--runtime-plan transfer_only` to select another plan. To generate JSON plans without building an executable, pass `--plan-only`.

### Runtime templates

Build a runtime template once to reuse it across multiple plans:

```sh
training-runtime-build runtime-template --ndk /path/to/ndk
training-runtime-build optimized-template --ndk /path/to/ndk --optimized
training-plan graph.json scheduler-input.json out --runtime-template runtime-template
```

For example, select the minimum-transfer plan for the smoke graph:

```sh
training-runtime-build out/runtime-template
training-plan examples/smoke/graph.json examples/smoke/profile.json out/minimum \
    --runtime-template out/runtime-template --runtime-plan minimum_transfer
```

`training-plan` builds the generic sources or links the Android ARM64 objects according to the transfer backend in the profile. A reused template must also match the benchmark build. The final path printed by the CLI identifies the generated executable.

### Run a plan on the device

Prepare the files described below and copy them to the target device with the executable and required backend dependencies.

```sh
chmod 755 workload_runtime
./workload_runtime --inspect
./workload_runtime device-config.json tensors.bin scratch.new updated-tensors
```

| File | Description |
| --- | --- |
| `device-config.json` | Backend configuration used during device profiling |
| `assets.json` | Generated layout specification for the initial tensor image |
| `tensors.bin` | Input tensors and parameters packed according to `assets.json` |
| `scratch.new` | Temporary Direct I/O file for activation offloading |
| `updated-tensors` | Optional output directory for storage retained at the end of the step |

Use the same device libraries, QNN bridge, and graph assets as the benchmark. Worker affinity can be configured through `runtime_workers.ufs` and `runtime_workers.memcpy` in `device-config.json`.

`assets.json` lists the physical storage IDs, file offsets, and byte lengths of the initial inputs. Construct `tensors.bin` with the exact total length and offsets specified there; offsets are aligned to 4096 bytes. Each weight must use the packed or dense layout required by the graph.

Plans with writes create a new scratch file, which is removed on normal exit or handled exceptions. If `updated-tensors` is supplied, each retained storage is written using its UTF-8 storage ID encoded as hexadecimal for the filename.

The result JSON reports completed operator calls, transfer stages, host step latency in nanoseconds, and the peak of aligned tensor memory accounting. Initial input preparation and output file writes are excluded from step latency.

### Execution model

`package.py` lowers a plan to `alloc`, `free`, `compute`, `transfer`, and `join` events, binds recomputed outputs to consumers, and assigns offsets for the initial tensor image and scratch file. `validate_events()` checks storage lifetimes, staging ownership, and allocation alignment. Packaging also verifies the bundle ID and kernel specifications. The build fails if the aligned tensor peak exceeds the budget.

`build.py` builds the Android ELF, appends the selected plan in the `TWRUN003` format, and emits `assets.json`.

At setup, the runtime prepares the kernel routes and transfer implementation used in profiling. During execution, it reuses the prepared handles. Compute and transfers run on separate workers; `read → copy_in` and `copy_out → write` use a shared staging buffer on one serial transfer lane.

Transfers overlapping a compute call use its actual submission time and the planned offset. A transfer can start earlier if the operator finishes first. Before freeing or reusing storage, the executor waits for work required at that lifetime boundary to complete. Recomputation invokes the original forward kernel and binds its new storage to subsequent consumers.

### Backend coverage

Plan execution uses the same native lowering and CPU reference Attention and Vocab tile kernels as the [benchmark adapter](benchmark.md#native-adapter). Re-export and profile graphs with the new tile layout and signatures before building a plan. An archived plan summary alone does not contain enough information to reconstruct kernel signatures and physical tensor views.

Verify per-session DMA-BUF mappings, QNN internal memory usage, and actual execution latency on the target device. The planner's memory accounting and predicted timings are not substitutes for those measurements.

## Validation

`tests/check_llama_training.py`, `train_host.cpp`, and `qnn_bridge_fixture.cpp` provide a separate small-Llama comparison with PyTorch and a host-side check of the QNN ABI. For both LoRA and full fine-tuning, five uninterrupted steps and a run resumed after step two produced matching final weights and AdamW state.

The test bridge emulates the QNN ABI and FP16 tiles on the CPU. These results do not establish HTP performance or correctness on a physical Android device. See the main [test command](README.md#tests) for the host unit test suite.

## Source layout

Paths are relative to `src/training_workload/runtime/`.

| File | Description |
| --- | --- |
| `prepare.py` | Training package preparation CLI |
| `train.hpp`, `train.cpp` | Llama model, backward tape, MatMul, AdamW, dataset, and checkpoint logic |
| `fp16.hpp` | FP16 conversion |
| `package.py` | Plan event generation, buffer binding, lifetime and alignment validation |
| `build.py` | Android build, embedded plan, and asset manifest |
| `main.cpp` | Runtime entry point, plan executor, and `train` dispatch |
