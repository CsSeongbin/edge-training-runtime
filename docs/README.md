# Edge Training Runtime

A C++ runtime and Python toolchain for on-device LLM fine-tuning on Android. The planner uses device measurements to assign operators to the CPU, GPU, or NPU and schedule tensor transfers and activation recomputation under a memory budget.

The project includes:

- Training graph generation for dense Llama and Qwen models, and training step capture with PyTorch.
- Tensor memory analysis for LoRA and full fine-tuning.
- Kernel profiling across CPU, OpenCL, and QNN backends, including storage transfers during computation.
- Memory-aware execution planning and generation of Android arm64 executables.
- In-memory Llama training with LoRA or full fine-tuning, loss logging, and checkpoint resume.

There are two execution paths. The `train` command runs multiple training steps with model weights and a dataset. The plan execution path runs a single step according to a generated execution plan. Planned offloading and recomputation are not yet integrated into `train`.

## Installation

Use Python 3.11 or 3.12. Run the host commands below from the repository root.

```sh
python -m pip install .
```

Install the additional dependencies for model analysis, PyTorch capture, and training data preparation:

```sh
python -m pip install ".[capture]"
```

To build and run on a device, set `ANDROID_NDK_HOME` to your Android NDK directory. The runtime targets Android arm64-v8a (API 31 or later). The Android training example also requires `adb` and a Bash shell on the host.

## Quickstart

### Generate a sample execution plan

```sh
training-plan examples/smoke/graph.json examples/smoke/profile.json out/smoke --plan-only
```

The smoke example contains two consecutive CPU negation operators and synthetic idle and overlap measurements to exercise planning and buffer bindings.

With the NDK installed, omit `--plan-only` to build an executable with the plan embedded:

```sh
training-plan examples/smoke/graph.json examples/smoke/profile.json out/smoke
```

The executable is written to `out/smoke/workload_runtime` and uses the `fastest` plan by default. See [plan execution](runtime.md#plan-execution) for input files, device commands, and reusable runtime templates.

### Fine-tune a Llama model on Android

Place a small, dense Llama checkpoint in `llama/`. Use the Hugging Face model format: `config.json`, Safetensors weights, and tokenizer files. Include `model.safetensors.index.json` if the weights are sharded.

This example runs CPU LoRA training with FP32 model weights kept in memory. Choose a checkpoint small enough to fit in the device's available memory along with training buffers.

Prepare a small dataset and build the runtime on the host:

```sh
mkdir -p out
cat > out/llama-train.jsonl <<'DATA'
{"text":"A checkpoint preserves the weights and optimizer state."}
{"text":"A resumed run starts from the last saved training step."}
DATA
printf '{}\n' > out/llama-device.json

training-prepare --mode lora --model ./llama --dataset out/llama-train.jsonl \
    --seq 16 --lora-targets q_proj v_proj --lora-rank 8 --lora-alpha 16 \
    --seed 42 --shuffle --out out/llama-lora
training-runtime-build out/workload_runtime --ndk "$ANDROID_NDK_HOME"
```

Copy the training package to the device and run two steps:

```sh
adb shell 'mkdir -p /data/local/tmp/llama-quickstart'
adb push out/workload_runtime out/llama-device.json out/llama-lora /data/local/tmp/llama-quickstart/
adb shell 'cd /data/local/tmp/llama-quickstart && chmod 755 workload_runtime &&
    ./workload_runtime train llama-lora/training.json llama-device.json --out run --steps 2'
```

Resume from the checkpoint and continue to step five:

```sh
adb shell 'cd /data/local/tmp/llama-quickstart &&
    ./workload_runtime train llama-lora/training.json llama-device.json --out run --steps 5 --resume'
adb pull /data/local/tmp/llama-quickstart/run/loss.jsonl out/llama-loss.jsonl
```

Use a new output directory for the initial run and the same training package and directory when resuming. `--steps 5` specifies the final step, not five additional steps. The runtime writes per-step loss and timing to the terminal and `run/loss.jsonl`, and saves training state in `run/checkpoint.bin`.

For full fine-tuning, prepare the package with `training-prepare --mode full` and supply a device configuration with a QNN HTP bridge. See [Llama training](runtime.md#llama-training) for backend requirements and the current validation status.

## Profile and plan a training workload

The following example generates a graph and a device benchmark bundle for Llama 3.2 3B with a sequence length of 1024 and LoRA rank 8:

```sh
training-analyze --model llama-3.2-3b --seq 1024 \
    --weight-mode packed_split --attention-state restore \
    --lora-targets q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --lora-rank 8 --benchmark-out out/device-bench
```

Build the benchmark bundle and profile the kernels and transfers on the target device. Use a production profile after checking the complete graph and binding its model buffers. The bundled backend can produce that profile in all-resident mode for a supported graph that fits in memory. [Production profiling](benchmark.md#prepare-a-resident-workload)

Profiling includes transfers during kernel execution by default. Use `workload_bench` with `--no-overlap` to generate a contention-unaware profile based on idle transfer rates.

```sh
training-collect out/device-bench/manifest.json out/device-bench/run.json out/scheduler-input.json
training-plan out/device-bench/graph.json out/scheduler-input.json out/model
```

The planner produces three plans: a transfer-only baseline, a minimum-transfer plan, and a plan with the lowest predicted step latency. It can also embed one of these plans in an Android executable.

Full-model plan execution requires measured routes for every required kernel and input tensors in the expected physical layouts. The benchmark and plan executor share CPU reference kernels for tiled attention and vocabulary. Additional operator implementations are required for graphs that contain unsupported operations. [Native adapter coverage](benchmark.md#native-adapter)

## Model support

| Model architecture | Graph generation | PyTorch capture | Android `train` |
| --- | --- | --- | --- |
| Dense Llama | Yes | Yes | LoRA / full (batch size 1) |
| Dense Qwen2 | Yes | Yes | No |
| Dense Qwen3 | Yes | Requires a Qwen3-compatible model environment | No |
| MoE, vision, hybrid attention | — | Model-dependent | No |

The graph generator models FP16 training; the current `train` implementation keeps model weights in FP32. The model-dependent capture path records the operations executed for the supplied input. It does not imply native device kernel support.

The Transformers 4.48.0 version pinned by `.[capture]` supports the Qwen3 graph-generation path through its Llama-based model construction. To capture actual Qwen3 operators, use an environment that provides the Qwen3 model class or a local capture factory.

The `train` path does not yet use the planner's tiled attention and vocabulary operations or memory scheduling. Full fine-tuning uses dynamic-input QNN MatMul and has been checked with a host-side QNN ABI fixture; validation on Android HTP is pending.

## Documentation

| Guide | Contents |
| --- | --- |
| [Training graph](graph.md) | Model configurations, PyTorch capture, LoRA, weight layouts, tiling, and memory analysis |
| [Device profiling](benchmark.md) | Android builds, kernel timing, transfer throughput, and memory budgets |
| [Memory planner](planner.md) | Operator placement, offloading, recomputation, and plan search |
| [Android runtime](runtime.md) | Plan execution, Llama training, input formats, and checkpoints |
| [Native kernels](native.md) | C++ interfaces, CPU/OpenCL/QNN backends, and optimized builds |

## Repository layout

```text
src/training_workload/
├── analyze.py       # Model analysis CLI
├── capture_step.py  # PyTorch capture CLI
├── graph/           # Training graph and memory analysis
├── benchmark/       # Device profiling
├── planner/         # Operator and memory scheduling
├── native/          # Kernels and device interfaces
└── runtime/         # Android execution and Llama training
docs/                # Documentation
examples/            # Smoke test and memory analysis examples
inventories/         # Model operator inventories
tests/               # Graph, profiling, planner, and runtime tests
.github/workflows/   # Host tests and Android cross-builds
licenses/            # Third-party licenses
```

See [third-party notices](../THIRD_PARTY.md) for bundled dependencies.

## Tests

```sh
python -m unittest discover -s tests -v
```

The host tests cover graph construction, memory accounting, profiling input validation, recomputation, and runtime bindings. See [runtime validation](runtime.md#validation) for the separate Llama training checks.
