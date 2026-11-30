# Training graphs and memory analysis

The graph module describes a training step as an ordered sequence of operators over physical tensor storage. The graph is used for operator inventories, memory analysis, and [device profiling](benchmark.md).

## Create a graph

Two entry points produce the same graph format and can export a device benchmark bundle with `--benchmark-out`.

| Command | Input | Method |
| --- | --- | --- |
| `training-analyze` | Model configuration and training options | Construct a dense training graph with fake tensors |
| `training-capture` | A PyTorch model and training input | Record an actual forward, backward, and optimizer step |

### Configuration-based graphs

`training-analyze --model` accepts a built-in preset, a local `config.json`, a directory containing that file, or a Hugging Face Hub repository ID (`org/repo`). Only `config.json` is downloaded from the Hub. Use `--revision <commit>` to pin a revision and `--offline` to use the local cache. For gated models, use your existing Hub credentials or a local configuration.

Built-in presets include Llama 3.2 3B, Llama 3.1 8B, Qwen2.5 3B, and Qwen3 0.6B. Support is determined by model architecture rather than a whitelist of parameter counts.

| `model_type` | Architecture |
| --- | --- |
| `llama` | Dense Llama decoder with MHA/GQA, tied embeddings, RoPE, and optional projection bias |
| `qwen2` | Qwen1.5, Qwen2, Qwen2.5, and derivatives using the Qwen2 decoder; Q/K/V bias and per-layer sliding windows |
| `qwen3` | Dense Qwen3 with per-head Q/K RMSNorm before RoPE and explicit `head_dim` |

The graph follows per-layer attention types from `layer_types`, or the older Qwen settings `use_sliding_window`, `sliding_window`, and `max_window_layers`. Diagonal and sliding-window boundary tiles require token-level masks; the kernel specification includes the window size.

The dense graph uses FP16 tensors, direction-specific packed or shared weights, and attention and vocabulary chunks of up to 512 rows. Use PyTorch capture for model-specific behavior such as custom kernels, quantized operations, or attention dropout.

For the Qwen3 architecture, see the [Transformers implementation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py) and [Qwen3-0.6B configuration](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json).

### Capture a PyTorch training step

The capture path records forward, backward, and optimizer calls observed by the PyTorch dispatcher, including tensor shapes, dtypes, strides, and shared backing storage. It follows the operations actually executed by the model, including MoE expert routing, vision encoders, and hybrid attention.

```sh
training-capture --model /models/qwen2-moe/config.json --seq 16 --benchmark-out out/moe
training-capture --model /models/vision/config.json \
    --inputs vision-batch.safetensors --batch 1 --seq 32 --benchmark-out out/vision
```

By default, capture instantiates a model class from the installed Transformers package with randomly initialized, full-size weights and an AdamW optimizer, then runs a training step. The host must have enough memory for the weights, gradients, and optimizer state.

| Option | Description |
| --- | --- |
| `--dtype` | Training precision |
| `--lora-targets`, `--lora-rank` | Target projections and LoRA rank |
| `--warmup-steps 1` | Initialize optimizer state before capturing the following step |
| `--inputs` | Safetensors file containing model inputs and labels under their forward argument names |
| `--factory` | Local Python factory for a custom workload |

The capture includes only the experts and branches exercised by the input. Weight and attention layouts are recorded `as_executed`; capturing packed weights or tiled attention requires a model that actually executes those operations. Fused operator internals, calls bypassing the dispatcher, and driver allocations are not visible to this tracer.

Use a model environment that supports the target architecture. Remote model code is not executed automatically. For custom implementations (including early Qwen), quantization, or nonstandard loss and optimizer functions, use `--factory local_workload.py`. Implement `make_workload(spec, fixture, batch, seq, device)` to return a separate model instance, an optimizer bound to its parameters, and a `forward_loss(model)` function. Capture updates the model parameters, so use a disposable instance.

For Qwen3, the capture environment must supply the Qwen3 model class or a local factory. The pinned Transformers 4.48.0 environment supports Qwen3 graph generation through the Llama-based construction.

Graph generation and capture do not guarantee that the resulting operators have Android kernel implementations. See [Native adapter](benchmark.md#native-adapter) for device coverage.

## Graph representation

`build_training_graph()` constructs the dense model with FP16 fake tensors and inserts explicit physical projection, attention, and vocabulary operations. The recorder in `model.py` observes the remaining PyTorch operations, including RoPE, RMSNorm, MLP, LoRA, and autograd.

Each operator records its role, training phase, and input/output IDs. Tensor records include shape, dtype, stride, backing storage, and offsets measured in elements. The native lowering converts offsets to bytes using the tensor dtype. The capture recorder uses weak references to identify shared storage. Chunked operators also record the batch index or active row range. The fake-tensor recorder skips device lookups.

`count_operators()` and `format_operator_table()` aggregate call counts and statistics by role and shape. Autograd generates only the required input and weight gradients. The `vocab` phase includes vocabulary dX immediately after each chunk's cross-entropy; decoder backward and per-parameter AdamW updates follow. The dense graph models FP16 parameters and gradients with FP32 Adam moments.

### LoRA

`--lora-targets` accepts projection names or quoted module path patterns. `apply_lora()` freezes the original weights and replaces the selected linear layers with `LoRALinear`, adding dropout, A and B projections, scaling, and addition to the base output.

Specify `--lora-rank` when enabling LoRA. Alpha defaults to the rank and dropout defaults to zero. Omitting LoRA options generates a full fine-tuning graph. When LoRA is applied to the LM head, the smaller A output is shared across panels and B is split along the vocabulary dimension.

## Weight layouts

`WeightLayout` handles the seven decoder projections and vocabulary panels. LoRA A/B use separate operator paths. Given a logical weight of shape `[N,K]`:

| `--weight-mode` | Forward | Input gradient (dX) |
| --- | --- | --- |
| `packed_split` | Packed buffer in the `[K,N]` direction | Separate packed buffer in the `[N,K]` direction |
| `native_shared` | Transpose the original weight into a `[K,N]` workspace before MatMul | Original weight or a panel view of it |

A packed FP16 buffer occupies `2 × round_up(K,32) × round_up(N,32)` bytes. Packed weights are keyed by their original tensor, row range, and direction. Reuse is within the same layer and direction; independent weights in different layers occupy separate storage.

Frozen original weights are retained only if an operator such as embedding lookup reads them directly. Trainable weights retain their original layout for AdamW and regenerate the necessary packed layouts after an update. Initial prepacking is an initialization cost.

### Embeddings and vocabulary weights

`--embedding resident` (default) keeps a row-major embedding table in memory. `--embedding storage` models reading the requested rows of a frozen table directly into the output. Executing that graph requires row-read scheduling support. If a tied native LM head needs the original table, one copy remains resident. Native vocabulary panel views use row offsets into the original weight, and a panel requiring transpose gets a temporary output buffer.

The memory report's `weight_arena` lists byte offsets and lengths for independent resident weights, with 128-byte-aligned starting offsets. Graph analysis neither writes actual FP16 weight files nor registers weights with the NPU.

## Tiled operators

`large_op_to_chunks()` installs tiled attention before decoder execution and records vocabulary loss and backward in chunks. Samples are processed one at a time to reuse workspace.

### Attention

For sequence length `S`, the default tile size is `T = min(S,512)`. Use `--short-attention-rows padded` to model a kernel that requires 512 physical rows even for shorter sequences.

There are `n = ceil(S/T)` query blocks. Full causal attention uses the current and preceding key blocks, and sliding-window attention skips blocks outside the window. With full causal attention, `S = 512` has one query/key tile pair and `S = 513` or `1024` has three. At `S = 513`, the last diagonal tile has a valid region of 1 × 1 inside a 512 × 512 workspace.

| `--attention-state` | Saved state and backward computation |
| --- | --- |
| `restore` | Save O and FP32 LSE. In backward, reconstruct the scores from Q and K and recover P with the saved LSE. V and the upstream gradient feed the gradient calculations. |
| `saved_p` | Save the causal P tiles (including diagonal tiles) in FP16 and FP32. Use saved P in backward and compute the softmax gradient across all valid keys for each query. |

With `saved_p`, the probability storage per sample is `6 × Qheads × T²` bytes per scheduled tile pair. Full causal attention has `n(n+1)/2` pairs. For sliding-window attention, count the key blocks intersecting the window for each query block.

`attention_geometry()` accounts for head-batched Q/K/V, scores and partial results, FP32 accumulators, row statistics, and output staging. Per-layer saved state and shared scratch are tracked separately. Scratch is reused across samples rather than replicated by batch size. Other head configurations, short sequences, and partial tiles are host estimates obtained by generalizing the same layout.

The CPU reference backward path reserves separate FP32 arrays for restored probabilities and score gradients. The workspace grows when those arrays exceed the legacy estimate. Saved-P steps reserve room for the score or gradient tiles of the active query block. Re-export the graph to include the tile geometry and updated workspace extents.

### Vocabulary head and loss

Process up to 512 valid rows per sample in the following order: projection, in-place shifted cross-entropy, and input gradient (dX). Projection and dX split the vocabulary dimension into panels of up to 8,192 columns, using the actual width for the final panel.

The last token of each sample has no next-token target and is excluded from the loss. At a chunk boundary, the last token of the previous chunk predicts the first token of the next chunk.

`--vocab-graph-rows` specifies the native graph's row granularity (default: 512). A 256-row logical chunk still uses scratch sized for 512 rows by default. With `--vocab-graph-rows 32` and `S = 129`, the scratch capacity is 160 rows.

Let `C = round_up(min(S,512), graph_rows)`, `V` be the vocabulary size, `H` the hidden size, and `P = 8192` the panel width.

| Workspace | Size (bytes) | Components |
| --- | --- | --- |
| Native FP16 | `2C(V+2P+3H)` | Logits, two input panel buffers, two dX partial buffers, padded input |
| Host | `4(CH+4V+S)+8S` | FP32 dX accumulation, exponentials for four workers, per-row loss, int64 targets |
| GPU CE staging | `8C` | Per-chunk int32 targets and FP32 loss |

`--vocab-ce gpu` (default) includes the GPU staging allocation; `--vocab-ce cpu` omits it. For Llama 3B at sequence length 1024, the combined workspace with GPU CE is 165,908,480 bytes.

Cross-entropy gradients overwrite the logits, and the next chunk reuses the workspace after dX. Final output gradients, trainable weight gradients, and LoRA intermediate tensors are counted separately. Debug reference loss and host tracing memory are excluded.

## Memory analysis

`estimate_memory()` walks the graph to determine the creation and last use of each backing allocation. Views and tied parameters count once. Both input and output storage count at the point where they coexist during an operator call. Resident weights, model buffers, two steady-state FP32 Adam moments, and the step counter remain live throughout the step.

| Report field | Description |
| --- | --- |
| `peak`, `phase_peaks` | Maximum live bytes for the step and each phase, including the responsible operator and memory breakdown |
| `workspace_pools_bytes` | Maximum capacity of each shared attention and vocabulary workspace pool |
| `peak_with_prepared_workspaces` | Combined tensor and workspace peak with both pools retained throughout the step |
| `weight_payload_bytes`, `weight_arena_extent_bytes` | Resident weight payload and arena extent including 128-byte alignment |

A workspace remains occupied during a transpose if data from the previous chunk is still live. Overlapping uses of the same pool are rejected.

These figures describe tensor memory demand before scheduling; changing the target budget does not change the original peak. Duplicate DMA-BUF mappings, internal QNN scratch, driver alignment and reservations, and OS memory are outside this accounting. Measure the device's available budget separately as described in [Memory budget](benchmark.md#memory-budget).

## Source layout

Paths are relative to `src/training_workload/graph/`.

| File | Description |
| --- | --- |
| `../analyze.py` | Configuration-based analysis CLI |
| `../capture_step.py` | PyTorch capture CLI |
| `model.py` | Model resolution, graph construction and capture, LoRA, weight layouts, tiling, and operator inventories |
| `memory.py` | Storage lifetimes, shared workspaces, and peak memory accounting |
| `models/` | Built-in Llama and Qwen model configurations |
