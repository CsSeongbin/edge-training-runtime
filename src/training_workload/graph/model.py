import json
import math
import os
import re
from collections import Counter
from contextlib import contextmanager
from fnmatch import fnmatchcase
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import torch
import transformers
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import HfHubHTTPError, LocalEntryNotFoundError
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map
from torch.utils.weak import WeakTensorKeyDictionary
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.llama.modeling_llama import LlamaRMSNorm, apply_rotary_pos_emb


MODEL_PRESETS = Path(__file__).with_name("models")


# For Hub IDs, use revision="<commit>" to pin a version, or pass a branch or tag.
# Set offline=True to use the local Hub cache without downloading.
def resolve_model(reference, revision=None, offline=False):
    path = Path(reference)
    preset = MODEL_PRESETS / (path.name + ".json")
    if path.is_dir():
        path = path / "config.json"
    elif not path.exists() and reference == path.name and preset.is_file():
        path = preset
    elif (
        not path.exists()
        and reference.count("/") == 1
        and not reference.startswith(".")
    ):
        try:
            path = Path(
                hf_hub_download(
                    reference,
                    "config.json",
                    revision=revision,
                    local_files_only=offline,
                )
            )
        except (HfHubHTTPError, LocalEntryNotFoundError, OSError) as exc:
            raise ValueError(f"Cannot read config.json for {reference}: {exc}") from exc
    if not path.is_file():
        raise ValueError(f"No model config found for {reference}")
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if "config" in data and "checkpoint" in data:
        return data
    checkpoint = (
        (data.get("_name_or_path") or path.parent.name)
        if Path(reference).exists()
        else reference
    )
    return {"checkpoint": checkpoint, "config": data}


# Validate the dense model config and return the attention window for each layer.
# Each entry is a token count for sliding attention or None for full causal attention.
def attention_windows(config):
    family = config.get("model_type")
    if family not in {"llama", "qwen2", "qwen3"}:
        raise ValueError(
            f"{family}: use capture_step.py with the actual model and input fixture"
        )
    classes = config.get("architectures") or []
    expected = {
        "llama": "LlamaForCausalLM",
        "qwen2": "Qwen2ForCausalLM",
        "qwen3": "Qwen3ForCausalLM",
    }
    if (classes and classes != [expected[family]]) or any(
        config.get(k)
        for k in (
            "vision_config",
            "audio_config",
            "num_local_experts",
            "num_experts",
            "attention_dropout",
            "quantization_config",
            "auto_map",
            "attn_output_gate",
        )
    ):
        raise ValueError(
            "This model needs capture_step.py to preserve its execution semantics"
        )
    required = (
        "num_hidden_layers",
        "num_attention_heads",
        "hidden_size",
        "intermediate_size",
        "vocab_size",
        "max_position_embeddings",
    )
    for k in required:
        if type(config.get(k)) is not int or config[k] <= 0:
            raise ValueError(f"Missing or invalid {k}")
    heads = config["num_attention_heads"]
    kv = config.get("num_key_value_heads") or heads
    if (
        type(kv) is not int
        or kv <= 0
        or heads % kv
        or (not config.get("head_dim") and config["hidden_size"] % heads)
    ):
        raise ValueError("Invalid query/KV head geometry")
    if config.get("partial_rotary_factor", 1.0) != 1.0 or config.get("use_mrope"):
        raise ValueError("Nonstandard rotary embedding requires capture_step.py")
    depth = config.get("head_dim") or config["hidden_size"] // heads
    if type(depth) is not int or depth <= 0 or depth % 2:
        raise ValueError("Invalid rotary head dimension")
    layers = config["num_hidden_layers"]
    types = config.get("layer_types")
    if types is None:
        first = config.get("max_window_layers", 28)
        types = [
            (
                "sliding_attention"
                if config.get("use_sliding_window") and i >= first
                else "full_attention"
            )
            for i in range(layers)
        ]
    if len(types) != layers or set(types) - {"full_attention", "sliding_attention"}:
        raise ValueError(
            "Hybrid layers require the actual model step via capture_step.py"
        )
    window = config.get("sliding_window")
    if "sliding_attention" in types and (type(window) is not int or window <= 0):
        raise ValueError("Sliding attention requires a positive sliding_window")
    return [window if kind == "sliding_attention" else None for kind in types]


# weight_mode uses separate packed forward and dX weights (packed_split) or
# shares row-major weights with a forward transpose (native_shared).
# attention_state saves O and LSE and rebuilds P in backward (restore), or saves P (saved_p).
# short_rows uses min(seq, 512) for attention tiles (active) or 512 (padded).
# vocab_ce selects the CPU (cpu) or GPU (gpu) for vocabulary cross-entropy.
# embedding keeps the lookup table in memory (resident) or reads rows from a
# frozen embedding table on storage (storage).
def build_training_graph(
    spec,
    batch,
    seq,
    *,
    weight_mode="packed_split",
    attention_state="restore",
    short_rows="active",
    vocab_graph_rows=512,
    vocab_ce="gpu",
    embedding="resident",
    lora_targets=None,
    lora_rank=None,
    lora_alpha=None,
    lora_dropout=None,
):
    config = spec["config"]
    windows = attention_windows(config)
    if batch < 1 or not 2 <= seq <= config["max_position_embeddings"]:
        raise ValueError("invalid batch or sequence length")
    if weight_mode not in ("packed_split", "native_shared") or attention_state not in (
        "restore",
        "saved_p",
    ):
        raise ValueError("unknown weight or attention policy")
    if short_rows not in ("active", "padded") or vocab_graph_rows not in (
        32,
        64,
        128,
        256,
        512,
    ):
        raise ValueError("invalid short-tile or native vocabulary geometry")
    if embedding not in ("resident", "storage"):
        raise ValueError("unknown embedding policy")
    if vocab_ce not in ("cpu", "gpu"):
        raise ValueError("unknown vocabulary CE backend")
    hf_config = dict(config)
    if config["model_type"] == "qwen3":

        hf_config["model_type"] = "llama"
    if "rope_parameters" in hf_config and hf_config["rope_parameters"]:
        rope = dict(hf_config["rope_parameters"])
        if "rope_theta" in rope:
            hf_config["rope_theta"] = rope.pop("rope_theta")
        if rope.get("partial_rotary_factor", 1) != 1 or "rope_type" not in rope:
            raise ValueError("Nonstandard RoPE requires capture_step.py")
        hf_config["rope_scaling"] = rope
    cfg = AutoConfig.for_model(**hf_config)
    cfg._attn_implementation = "eager"
    with FakeTensorMode(allow_fallback_kernels=False), torch.device("cpu"):
        model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float16).train()
        if config["model_type"] == "qwen3":
            for layer in model.model.layers:
                a = layer.self_attn
                a.q_norm = LlamaRMSNorm(a.head_dim, eps=cfg.rms_norm_eps).to(
                    dtype=torch.float16
                )
                a.k_norm = LlamaRMSNorm(a.head_dim, eps=cfg.rms_norm_eps).to(
                    dtype=torch.float16
                )
        adapters = apply_lora(model, lora_targets, lora_rank, lora_alpha, lora_dropout)
        trace = GraphRecorder()
        layout = WeightLayout(trace, weight_mode)

        for i, layer in enumerate(model.model.layers):
            prefix = f"model.layers.{i}"
            for group, keys in (
                ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
                ("mlp", ("gate_proj", "up_proj", "down_proj")),
            ):
                for key in keys:
                    proj = getattr(getattr(layer, group), key)
                    install_projection(
                        proj.base if isinstance(proj, LoRALinear) else proj,
                        layout,
                        f"{prefix}.{group}.{key}",
                    )
        tokens = torch.empty((batch, seq), dtype=torch.long)
        labels = torch.empty_like(tokens)
        trace.record_tensor(tokens, "input_ids")
        trace.record_tensor(labels, "labels")
        aliases = {
            name: trace.record_tensor(p, name)
            for name, p in model.named_parameters(remove_duplicate=False)
        }
        buffers = [
            trace.record_tensor(buf, name) for name, buf in model.named_buffers()
        ]
        if embedding == "storage":
            table = model.model.embed_tokens.weight
            if table.requires_grad:
                raise ValueError(
                    "storage-row embedding requires frozen embedding weights"
                )

            layout.converted.add(trace.record_tensor(table))

            def gather_rows(ids):
                with trace.placeholders():
                    y = table.new_empty((*ids.shape, table.shape[1]))
                trace.emit_op(
                    "embedding_read_rows",
                    "model.embed_tokens",
                    [trace.record_tensor(ids)],
                    [trace.record_tensor(y)],
                    source=trace.record_tensor(table),
                    row_bytes=2 * table.shape[1],
                )
                return y

            model.model.embed_tokens.forward = gather_rows
        vocab_dims = large_op_to_chunks(
            model,
            trace,
            layout,
            tokens,
            labels,
            attention_state=attention_state,
            short_rows=short_rows,
            windows=windows,
            vocab_graph_rows=vocab_graph_rows,
            vocab_ce=vocab_ce,
        )
        trace.phase = "optimizer"
        step = trace.define_tensor(
            "optimizer.step", [], "int64", "optimizer_state", persistent=True
        )
        trace.emit_op("step_increment", "optimizer", [step], [step])
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                raise ValueError(f"missing gradient for {name}")
            w = aliases[name]
            states = [
                trace.define_tensor(
                    f"{w}/{s}", p.shape, "float32", "optimizer_state", persistent=True
                )
                for s in ("exp_avg", "exp_avg_sq")
            ]
            trace.emit_op(
                "adamw",
                name,
                [w, trace.record_tensor(p.grad), *states, step],
                [w, *states],
            )
            layout.record_refresh(w)
        dims = attention_geometry(
            seq,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            model.model.layers[0].self_attn.head_dim,
            short_rows,
        )
        if any(windows):
            dims["layer_windows"] = windows
            dims["saved_cells_by_layer"] = [
                attention_geometry(
                    seq,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    model.model.layers[0].self_attn.head_dim,
                    short_rows,
                    w,
                )["saved_cells"]
                for w in windows
            ]
        tensors = {**trace.tensors, **trace.synthetic}
        bytes_by_storage = {f"raw/{i}": s.nbytes() for s, i in trace.storages.items()}
        for item in trace.tensors.values():
            item["storage"] = "raw/" + str(item["storage"])
    return dict(
        schema_version=1,
        checkpoint=spec["checkpoint"],
        batch=batch,
        sequence_length=seq,
        config=config,
        training="adapter" if adapters else "full",
        **({"adapters": adapters} if adapters else {}),
        weight_mode=weight_mode,
        embedding=embedding,
        attention=dict(policy=attention_state, short_rows=short_rows, **dims),
        vocabulary=dict(graph_rows=vocab_graph_rows, **vocab_dims),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        parameter_aliases=aliases,
        physical_sources=sorted(layout.converted),
        model_buffers=buffers,
        raw_storage_bytes=bytes_by_storage,
        tensors=tensors,
        operators=trace.ops,
    )


# Run and record one training step. The optimizer updates the supplied model in place.
def capture_training_step(model, optimizer, forward_loss, spec, batch, seq):
    trace = _TrainingStepRecorder()
    aliases = {
        n: trace.record_tensor(v, n)
        for n, v in model.named_parameters(remove_duplicate=False)
    }
    buffers = [trace.record_tensor(v, n) for n, v in model.named_buffers()]

    def state_ids():
        return {
            trace.record_tensor(v)
            for state in optimizer.state.values()
            for v in tree_leaves(state)
            if isinstance(v, torch.Tensor)
        }

    prior_state = state_ids()
    handles = []
    for name, module in model.named_modules():

        def push(module, args, name=name):
            trace.scope.append(name or "model")

        def pop(module, args, result):
            trace.scope.pop()

        handles.append(module.register_forward_pre_hook(push))
        handles.append(module.register_forward_hook(pop))
    try:
        optimizer.zero_grad(set_to_none=True)
        with trace:
            loss = forward_loss(model)
            if loss.ndim != 0:
                raise ValueError("forward_loss must return a scalar")
            trace.phase = "backward"
            loss.backward()
            trace.phase = "optimizer"
            optimizer.step()
    finally:
        for handle in handles:
            handle.remove()
    final_state = state_ids()

    retained = final_state | {
        trace.record_tensor(p.grad) for p in model.parameters() if p.grad is not None
    }
    return dict(
        schema_version=1,
        checkpoint=spec["checkpoint"],
        config=spec["config"],
        batch=batch,
        sequence_length=seq,
        training="captured_step",
        weight_mode="as_executed",
        attention={"policy": "as_executed"},
        vocabulary={"policy": "as_executed"},
        embedding="as_executed",
        torch=str(torch.__version__),
        parameter_aliases=aliases,
        model_buffers=buffers,
        entry_optimizer_state=sorted(prior_state),
        retained_until_end=sorted(retained),
        physical_sources=[],
        raw_storage_bytes=trace.sizes,
        tensors=trace.tensors,
        operators=trace.ops,
    )


def prepare_capture_workload(
    spec, fixture, batch, seq, device, *, dtype=None, adapters=None
):
    cfg_data = spec["config"]
    if cfg_data.get("quantization_config") or cfg_data.get("auto_map"):
        raise ValueError(
            "Use --factory for the deployed quantized or custom architecture"
        )
    classes = cfg_data.get("architectures") or []
    if len(classes) != 1:
        raise ValueError(
            "Supply --factory for a config without one concrete architecture"
        )
    cls = getattr(transformers, classes[0], None)
    if (
        cls is None
        or not isinstance(cls, type)
        or not issubclass(cls, transformers.PreTrainedModel)
    ):
        raise ValueError(
            f"Use the model's installed Transformers version or --factory for {classes[0]}"
        )
    cfg = AutoConfig.for_model(**cfg_data)
    requested = (
        dtype or cfg_data.get("dtype") or cfg_data.get("torch_dtype") or "float32"
    )
    types = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if requested not in types:
        raise ValueError(
            f"Unsupported initialization dtype {requested!r}; use --factory"
        )
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(types[requested])
        with torch.device(device):
            model = cls(cfg).train()
            if adapters:
                model._capture_adapters = apply_lora(model, **adapters)
    finally:
        torch.set_default_dtype(previous)
    if fixture:
        from safetensors.torch import load_file

        inputs = load_file(str(fixture), device=device)
    else:
        if any(
            cfg_data.get(k) for k in ("vision_config", "audio_config", "text_config")
        ):
            raise ValueError(
                "Pass --inputs with the model-specific modalities and labels, or use --factory"
            )
        ids = (
            torch.arange(batch * seq, device=device).reshape(batch, seq)
            % cfg.vocab_size
        )
        inputs = dict(input_ids=ids, labels=ids.clone())
    if "input_ids" in inputs and tuple(inputs["input_ids"].shape) != (batch, seq):
        raise ValueError("input_ids shape disagrees with --batch and --seq")
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), foreach=False
    )
    return model, optimizer, lambda m: m(**inputs).loss


def count_operators(graph):
    counts = Counter((op["phase"], op["op"]) for op in graph["operators"])
    return {
        **{
            k: graph[k]
            for k in (
                "checkpoint",
                "batch",
                "sequence_length",
                "training",
                "weight_mode",
                "attention",
                "vocabulary",
                "embedding",
                "adapters",
            )
            if k in graph
        },
        "operations": [
            dict(phase=p, op=o, calls=n) for (p, o), n in sorted(counts.items())
        ],
    }


def format_operator_table(graph):
    def describe(tensor_id):
        t = graph["tensors"][tensor_id]
        return f"{t['dtype']}[{','.join(map(str, t['shape']))}]"

    rows = Counter()
    for node in graph["operators"]:
        role = re.sub(r"\blayers\.\d+\.", "layers.*.", node["role"])
        key = (
            node["phase"],
            role,
            node["op"],
            ", ".join(map(describe, node["inputs"])),
            ", ".join(map(describe, node["outputs"])),
        )
        rows[key] += 1
    lines = [
        f"# {graph['checkpoint']}",
        "",
        f"Batch {graph['batch']}, sequence length {graph['sequence_length']}, {graph['training']} training.",
        "",
        "| Phase | Module | Operator | Inputs | Outputs | Calls |",
        "|---|---|---|---|---|---:|",
    ]
    for row, count in rows.items():
        lines.append("| " + " | ".join([*row, str(count)]) + " |")
    return "\n".join(lines) + "\n"


class GraphRecorder(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ids = {}
        self.tensors = {}
        self.storages = {}
        self.ops = []
        self.scope = []
        self.phase = "forward"
        self.synthetic = {}
        self.silent = False

    def record_tensor(self, value, name=None):

        if value not in self.ids:
            key = name or f"t{len(self.ids)}"
            self.ids[value] = key
            storage = value.untyped_storage()
            group = self.storages.setdefault(storage, len(self.storages))
            self.tensors[key] = dict(
                shape=list(value.shape),
                dtype=str(value.dtype).removeprefix("torch."),
                storage=group,
                offset=value.storage_offset(),
                stride=list(value.stride()),
            )
        return self.ids[value]

    def arg(self, x):
        if isinstance(x, torch.Tensor):
            return {"tensor": self.record_tensor(x)}
        if isinstance(
            x, (torch.device, torch.dtype, torch.layout, torch.memory_format)
        ):
            return str(x)
        if isinstance(x, float) and not math.isfinite(x):
            return str(x)
        return x

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}

        if self.silent or func == torch.ops.prim.device.default:
            return func(*args, **kwargs)
        operands = tree_leaves((args, kwargs))
        inputs = [
            self.record_tensor(x) for x in operands if isinstance(x, torch.Tensor)
        ]
        out = func(*args, **kwargs)
        node = torch._C._current_autograd_node() if self.phase == "backward" else None
        role = (
            node.metadata.get("role", "autograd")
            if node
            else (self.scope[-1] if self.scope else self.phase)
        )
        self.ops.append(
            dict(
                op=str(func),
                phase=self.phase,
                role=role,
                inputs=inputs,
                args=tree_map(self.arg, args),
                kwargs=tree_map(self.arg, kwargs),
                outputs=[
                    self.record_tensor(x)
                    for x in tree_leaves(out)
                    if isinstance(x, torch.Tensor)
                ],
            )
        )
        return out

    def attach(self, model):
        def finish(module, args, kwargs, result):
            role = self.scope.pop()

            boundary = {
                t.grad_fn
                for t in tree_leaves((args, kwargs))
                if isinstance(t, torch.Tensor)
            }
            values = dict(result) if isinstance(result, dict) else result
            pending = [
                t.grad_fn for t in tree_leaves(values) if isinstance(t, torch.Tensor)
            ]
            while pending:
                node = pending.pop()
                if node is None or node in boundary or "role" in node.metadata:
                    continue
                node.metadata["role"] = role
                pending.extend(n for n, _ in node.next_functions)

        for name, module in model.named_modules():
            module.register_forward_pre_hook(
                lambda m, args, role=name: self.scope.append(role or "model")
            )
            module.register_forward_hook(finish, with_kwargs=True)

    def define_tensor(self, key, shape, dtype, kind, *, persistent=False, **info):
        desc = dict(
            shape=list(shape), dtype=dtype, kind=kind, persistent=persistent, **info
        )
        if key in self.synthetic and self.synthetic[key] != desc:
            raise ValueError(f"inconsistent storage definition: {key}")
        self.synthetic[key] = desc
        return key

    def emit_op(self, op, role, inputs=(), outputs=(), **attrs):
        self.ops.append(
            dict(
                op=op,
                role=role,
                phase=self.phase,
                inputs=list(inputs),
                outputs=list(outputs),
                **attrs,
            )
        )

    def define_workspace(self, pool, size, owner):
        return self.define_tensor(
            f"workspace/{owner}", [size], "uint8", "workspace", pool=pool
        )

    @contextmanager
    def placeholders(self):
        previous = self.silent
        self.silent = True
        try:
            yield
        finally:
            self.silent = previous


class _TrainingStepRecorder(GraphRecorder):
    def __init__(self):
        super().__init__()
        self.ids = WeakTensorKeyDictionary()
        self.sizes = {}

    def record_tensor(self, value, name=None):

        if value.layout != torch.strided:
            raise ValueError(f"Unsupported physical tensor layout {value.layout}")
        storage = value.untyped_storage()
        ref = StorageWeakRef(storage)
        sid = self.storages.setdefault(ref, f"raw/{len(self.storages)}")
        self.sizes[sid] = max(self.sizes.get(sid, 0), storage.nbytes())
        desc = dict(
            shape=list(value.shape),
            dtype=str(value.dtype).removeprefix("torch."),
            storage=sid,
            offset=value.storage_offset(),
            stride=list(value.stride()),
            device=str(value.device),
        )
        key = self.ids.get(value)
        if key is None or self.tensors[key] != desc:
            key = name or f"@tensor/{len(self.tensors)}"
            self.ids[value] = key
            self.tensors[key] = desc
        return key

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if str(func).startswith("profiler._record_function_"):
            return func(*args, **kwargs)
        inputs = [
            self.record_tensor(x)
            for x in tree_leaves((args, kwargs))
            if isinstance(x, torch.Tensor)
        ]

        a, kw = tree_map(self.arg, args), tree_map(self.arg, kwargs)
        result = func(*args, **kwargs)
        outputs = [
            self.record_tensor(x)
            for x in tree_leaves(result)
            if isinstance(x, torch.Tensor)
        ]
        self.ops.append(
            dict(
                op=str(func),
                phase=self.phase,
                role=self.scope[-1] if self.scope else self.phase,
                inputs=inputs,
                outputs=outputs,
                args=a,
                kwargs=kw,
            )
        )
        return result


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        opts = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.A = nn.Linear(base.in_features, rank, bias=False, **opts)
        self.B = nn.Linear(rank, base.out_features, bias=False, **opts)
        nn.init.zeros_(self.B.weight)
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.B(self.A(self.dropout(x))) * self.scale


def apply_lora(model, targets, rank, alpha, dropout):
    if not targets:
        if any(v is not None for v in (rank, alpha, dropout)):
            raise ValueError("adapter parameters require --lora-targets")
        return None
    if rank is None or rank < 1:
        raise ValueError("specify a positive --lora-rank")
    alpha = rank if alpha is None else alpha
    dropout = 0.0 if dropout is None else dropout
    if not math.isfinite(alpha) or alpha <= 0 or not 0 <= dropout < 1:
        raise ValueError("alpha must be positive and finite; dropout must be in [0, 1)")
    projections = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    selected = set()
    for token in targets:
        for pattern in token.split(","):
            matches = {
                n
                for n in projections
                if fnmatchcase(n, pattern) or fnmatchcase(n.rsplit(".", 1)[-1], pattern)
            }
            if not matches:
                raise ValueError(f"no linear module matches {pattern!r}")
            selected.update(matches)
    model.requires_grad_(False)
    for name in sorted(selected):
        parent, _, key = name.rpartition(".")
        setattr(
            model.get_submodule(parent),
            key,
            LoRALinear(projections[name], rank, alpha, dropout),
        )
    return dict(targets=sorted(selected), rank=rank, alpha=alpha, dropout=dropout)


def round_up(n, multiple):
    return (n + multiple - 1) // multiple * multiple


class WeightLayout:
    def __init__(self, trace, mode):
        self.t = trace
        self.mode = mode
        self.packs = {}
        self.converted = set()

    # Return the tensor ID for a forward or dX weight operand.
    # In native_shared mode, forward records a transpose.
    def operand(self, role, weight, direction, start=0, width=None):
        base = self.t.record_tensor(weight)
        rows, cols = weight.shape
        width = rows if width is None else width
        self.converted.add(base)
        shape = (cols, width) if direction == "forward" else (width, cols)
        if self.mode == "packed_split":
            key = f"pack/{base}/{start}+{width}/{direction}"
            self.t.define_tensor(
                key,
                [round_up(s, 32) for s in shape],
                "float16",
                "packed_weights",
                persistent=True,
                layout="n32_k32_pair_v1",
                logical_shape=list(shape),
                source=base,
                source_rows=[start, start + width],
                direction=direction,
            )
            self.packs[key] = base
            return key
        source = base
        if start or width != rows:
            source = self.t.define_tensor(
                f"panel/{base}/{start}+{width}",
                [width, cols],
                "float16",
                "view",
                alias=base,
                offset_elements=start * cols,
            )
        if direction == "dx":
            return source
        key = self.t.define_tensor(
            f"transpose/{len(self.t.ops)}", shape, "float16", "transpose"
        )
        self.t.emit_op("transpose_copy", role, [source], [key])
        return key

    def record_refresh(self, base):
        for key, source in self.packs.items():
            if source == base:
                self.t.emit_op(
                    "repack_updated_weight",
                    base,
                    [base],
                    [key],
                    source_rows=self.t.synthetic[key]["source_rows"],
                )


def install_projection(module, layout, role):
    trace = layout.t

    class Projection(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, bias):
            ctx.save_for_backward(x, w)
            with trace.placeholders():
                out = x.new_empty((*x.shape[:-1], w.shape[0]))
            operand = layout.operand(role, w, "forward")
            inputs = [trace.record_tensor(x), operand]
            if bias is not None:
                inputs.append(trace.record_tensor(bias))
            trace.emit_op(
                "projection_forward", role, inputs, [trace.record_tensor(out)]
            )
            return out

        @staticmethod
        def backward(ctx, dy):
            x, w = ctx.saved_tensors
            with trace.placeholders():
                dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
                dw = torch.empty_like(w) if ctx.needs_input_grad[1] else None
                db = dy.new_empty((w.shape[0],)) if ctx.needs_input_grad[2] else None
            d = trace.record_tensor(dy)
            if dx is not None:
                operand = layout.operand(role, w, "dx")
                trace.emit_op(
                    "projection_dx", role, [d, operand], [trace.record_tensor(dx)]
                )
            if dw is not None:
                trace.emit_op(
                    "projection_dw",
                    role,
                    [d, trace.record_tensor(x)],
                    [trace.record_tensor(dw)],
                )
            if db is not None:
                trace.emit_op("projection_db", role, [d], [trace.record_tensor(db)])
            return dx, dw, db

    if not isinstance(module, nn.Linear):
        raise TypeError(role)
    module.forward = lambda x: Projection.apply(x, module.weight, module.bias)


# Install tiled attention before the decoder runs, then record chunked vocabulary loss and backward.
def large_op_to_chunks(
    model,
    trace,
    layout,
    tokens,
    labels,
    *,
    attention_state,
    short_rows,
    windows,
    vocab_graph_rows,
    vocab_ce,
):
    decoder = model.model
    decoder._update_causal_mask = lambda *args, **kwargs: None
    for index, layer in enumerate(decoder.layers):
        _install_attention(
            layer.self_attn,
            trace,
            f"model.layers.{index}.self_attn",
            attention_state,
            short_rows,
            windows[index],
        )
    trace.attach(model)
    with trace:
        hidden = decoder(
            input_ids=tokens, use_cache=False, return_dict=True
        ).last_hidden_state
        return _record_vocab_loss_and_backward(
            trace, layout, model.lm_head, hidden, labels, vocab_graph_rows, vocab_ce
        )


def _first_key_tile(query, tile, window):
    return max(0, (query * tile - window + 1) // tile) if window else 0


# Report tile dimensions in elements and workspace sizes in bytes.
def attention_geometry(seq, heads, groups, depth, short_rows="active", window=None):
    tile = min(seq, 512) if short_rows == "active" else 512
    blocks = (seq + tile - 1) // tile
    q, kv, scores = heads * tile * depth, groups * tile * depth, heads * tile**2

    forward = (
        8 * q
        + 4 * blocks * kv
        + 4 * scores
        + 12 * heads * tile
        + (2 * depth + 4) * heads * seq
    )
    backward = 10 * q + 12 * blocks * kv + 4 * scores + 4 * heads * tile
    backward = max(backward, 8 * scores + 8 * q + 8 * groups * seq * depth + 4 * heads * tile)
    dense_scratch = (
        6 * q + 4 * blocks * kv + 2 * blocks * scores + 4 * (q + 2 * blocks * kv)
    )
    dense_scratch = max(dense_scratch, 4 * blocks * scores + 8 * q + 8 * groups * seq * depth)
    return dict(
        tile=tile,
        blocks=blocks,
        restore_forward=forward,
        restore_backward=backward,
        saved_p_workspace=dense_scratch,
        saved_cells=heads
        * tile**2
        * sum(q + 1 - _first_key_tile(q, tile, window) for q in range(blocks)),
        **({"window": window} if window else {}),
    )


def _install_attention(module, trace, role, policy, short_rows, window=None):
    class Attention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            b, h, seq, d = q.shape
            dims = attention_geometry(seq, h, k.shape[1], d, short_rows, window)
            ctx.dims = dims
            ctx.geometry = dict(tile=dims["tile"], seq=seq, heads=h, groups=k.shape[1],
                                depth=d, policy=policy, window=window or 0)

            def emit(op, role, inputs, outputs, **attrs):
                trace.emit_op(op, role, inputs, outputs, **ctx.geometry, **attrs)
            with trace.placeholders():
                out = q.new_empty((b, seq, h, d))
            context = trace.record_tensor(out)
            lse = trace.define_tensor(
                role + "/lse",
                [b, h, seq],
                "float32",
                "saved_activation" if policy == "restore" else "activation",
            )
            if policy == "restore":
                saved = [lse]
                size = dims["restore_forward"]
            else:
                saved = [
                    trace.define_tensor(
                        role + "/p." + dt,
                        [b, dims["saved_cells"]],
                        dt,
                        "saved_activation",
                    )
                    for dt in ("float16", "float32")
                ]
                size = dims["saved_p_workspace"]
            ctx.saved_ids = saved
            ctx.save_for_backward(q, k, v, out)
            ws = trace.define_workspace("attention", size, role + "/forward")
            inputs = [trace.record_tensor(t) for t in (q, k, v)]
            for batch, query, key, rows in iter_attention_tiles(b, seq, dims):
                pos = dict(
                    batch=batch,
                    query=query,
                    key=key,
                    active_rows=rows,
                )
                emit(
                    "qk_matmul", role, [inputs[0], inputs[1], ws], [ws], **pos
                )
                if policy == "restore":
                    emit("causal_softmax", role, [ws], [ws], **pos)
                    emit("pv_matmul", role, [ws, inputs[2]], [ws], **pos)
                    emit("pv_accumulate", role, [ws], [ws], **pos)
                elif query == key:
                    emit(
                        "causal_softmax_save_p", role, [ws], [ws, lse, *saved], **pos
                    )
                    for j in range(
                        _first_key_tile(query, dims["tile"], window), query + 1
                    ):
                        emit(
                            "pv_matmul",
                            role,
                            [saved[0], inputs[2], ws],
                            [ws],
                            batch=batch,
                            query=query,
                            key=j,
                        )
                        emit(
                            "pv_accumulate",
                            role,
                            [ws],
                            [ws],
                            batch=batch,
                            query=query,
                            key=j,
                        )
                if query == key:
                    if policy == "restore":
                        emit(
                            "store_query", role, [ws], [ws], batch=batch, query=query
                        )
                        if query + 1 == dims["blocks"]:
                            emit(
                                "publish_attention",
                                role,
                                [ws],
                                [context, lse],
                                batch=batch,
                            )
                    else:
                        emit(
                            "publish_attention",
                            role,
                            [ws],
                            [context],
                            batch=batch,
                            query=query,
                        )
            return out

        @staticmethod
        def backward(ctx, dy):
            q, k, v, out = ctx.saved_tensors
            with trace.placeholders():
                grads = [
                    torch.empty_like(t) if need else None
                    for t, need in zip((q, k, v), ctx.needs_input_grad)
                ]
            names = [trace.record_tensor(t) if t is not None else None for t in grads]

            def emit(op, role, inputs, outputs, **attrs):
                trace.emit_op(op, role, inputs, outputs, **ctx.geometry,
                              grad_k=names[1] is not None, grad_v=names[2] is not None, **attrs)

            ws = trace.define_workspace(
                "attention",
                ctx.dims[
                    "restore_backward" if policy == "restore" else "saved_p_workspace"
                ],
                role + "/backward",
            )
            d = trace.record_tensor(dy)
            for batch, query, key, rows in iter_attention_tiles(
                q.shape[0], q.shape[2], ctx.dims
            ):
                pos = dict(
                    batch=batch,
                    query=query,
                    key=key,
                    active_rows=rows,
                )
                if policy == "restore":
                    if key == _first_key_tile(query, ctx.dims["tile"], window) and (
                        names[0] or names[1]
                    ):
                        emit(
                            "row_delta",
                            role,
                            [trace.record_tensor(out), d, ws],
                            [ws],
                            batch=batch,
                            query=query,
                        )
                    emit(
                        "qk_matmul_restore_p",
                        role,
                        [trace.record_tensor(q), trace.record_tensor(k), ws],
                        [ws],
                        **pos,
                    )
                    emit(
                        "restore_probability", role, [ws, *ctx.saved_ids], [ws], **pos
                    )
                if names[2]:
                    emit(
                        "dv_matmul",
                        role,
                        [d, ws, *(ctx.saved_ids[:1] if policy == "saved_p" else [])],
                        [ws],
                        **pos,
                    )
                    emit("dv_accumulate", role, [ws], [ws], **pos)
                if names[0] or names[1]:
                    emit(
                        "dp_matmul", role, [d, trace.record_tensor(v), ws], [ws], **pos
                    )
                    if policy == "saved_p" and key != query:
                        continue
                    emit(
                        "softmax_backward",
                        role,
                        [ws, *(ctx.saved_ids[1:] if policy == "saved_p" else [])],
                        [ws],
                        **pos,
                    )
                    for j in (
                        range(
                            _first_key_tile(query, ctx.dims["tile"], window), query + 1
                        )
                        if policy == "saved_p"
                        else (key,)
                    ):
                        for name, operand, result in (
                            ("dq", k, names[0]),
                            ("dk", q, names[1]),
                        ):
                            if result:
                                emit(
                                    name + "_matmul",
                                    role,
                                    [trace.record_tensor(operand), ws],
                                    [ws],
                                    batch=batch,
                                    query=query,
                                    key=j,
                                )
                                emit(
                                    name + "_accumulate",
                                    role,
                                    [ws],
                                    [ws],
                                    batch=batch,
                                    query=query,
                                    key=j,
                                )
                if query == key:
                    if names[0]:
                        emit(
                            "publish_dq",
                            role,
                            [ws],
                            [names[0]],
                            batch=batch,
                            query=query,
                        )
                    if query + 1 == ctx.dims["blocks"] and any(names[1:]):
                        emit(
                            "publish_kv_grads",
                            role,
                            [ws],
                            [n for n in names[1:] if n],
                            batch=batch,
                        )
            return tuple(grads)

    def forward(hidden_states, position_embeddings, **kwargs):
        batch, seq, _ = hidden_states.shape

        def heads(proj, norm=None):
            x = proj(hidden_states).view(batch, seq, -1, module.head_dim)
            return (norm(x) if norm is not None else x).transpose(1, 2)

        q = heads(module.q_proj, getattr(module, "q_norm", None))
        k = heads(module.k_proj, getattr(module, "k_norm", None))
        v = heads(module.v_proj)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        out = Attention.apply(q, k, v).reshape(batch, seq, -1)
        return module.o_proj(out), None

    module.forward = forward


def iter_attention_tiles(batch, seq, dims):
    width = dims["tile"]
    for b in range(batch):
        for q in range(dims["blocks"]):
            for k in range(_first_key_tile(q, width, dims.get("window")), q + 1):
                yield b, q, k, [
                    min(width, seq - q * width),
                    min(width, seq - k * width),
                ]


# Report chunk and panel dimensions in elements and workspace sizes in bytes.
def vocab_geometry(seq, vocab, hidden, graph_rows, ce="gpu"):
    capacity = round_up(min(512, seq), graph_rows)
    panel = 8192
    return dict(
        capacity=capacity,
        panel=panel,
        panels=(vocab + panel - 1) // panel,
        native_bytes=capacity * (vocab + 2 * panel + 3 * hidden) * 2,
        ce=ce,
        ce_staging_bytes=8 * capacity if ce == "gpu" else 0,
        host_bytes=4 * (capacity * hidden + 4 * vocab + seq) + seq * 8,
    )


def _record_vocab_loss_and_backward(trace, layout, head, x, labels, graph_rows, ce):
    bsize, seq, hidden = x.shape
    adapted = isinstance(head, LoRALinear)

    z = head.A(head.dropout(x)) if adapted else None
    weight = (head.base if adapted else head).weight
    vocab = weight.shape[0]
    dims = vocab_geometry(seq, vocab, hidden, graph_rows, ce)
    ws = trace.define_workspace(
        "vocab",
        dims["native_bytes"] + dims["host_bytes"] + dims["ce_staging_bytes"],
        "vocab",
    )
    trace.phase = "vocab"
    sources = [x, weight] + ([z, head.B.weight] if adapted else [])
    with trace.placeholders():
        grads = [torch.empty_like(t) if t.requires_grad else None for t in sources]
    loss = trace.define_tensor("loss", [], "float32", "activation")
    xid, lid = trace.record_tensor(x), trace.record_tensor(labels)
    dx, dw, *adapter_grads = [
        trace.record_tensor(g) if g is not None else None for g in grads
    ]
    for b in range(bsize):
        for row in range(0, seq, 512):
            active = min(512, seq - row)
            fields = dict(
                batch=b,
                first_row=row,
                active_rows=active,
                padded_rows=round_up(active, graph_rows),
                valid_next_token_rows=min(active, seq - 1 - row),
                seq=seq,
                vocab=vocab,
                hidden=hidden,
                capacity=dims["capacity"],
            )
            for col in range(0, vocab, dims["panel"]):
                width = min(dims["panel"], vocab - col)
                w = layout.operand("lm_head", weight, "forward", col, width)
                trace.emit_op(
                    "vocab_matmul",
                    "lm_head",
                    [xid, w, ws],
                    [ws],
                    **fields,
                    col=col,
                    width=width,
                )
                if adapted:
                    trace.emit_op(
                        "vocab_adapter_zb_scale_add",
                        "lm_head",
                        [
                            trace.record_tensor(z),
                            trace.record_tensor(head.B.weight),
                            ws,
                        ],
                        [ws],
                        **fields,
                        col=col,
                        width=width,
                        scale=head.scale,
                    )
            trace.emit_op(
                "shifted_cross_entropy_inplace",
                "lm_head",
                [lid, ws] + ([loss] if b or row else []),
                [ws, loss],
                **fields,
            )
            for col in range(0, vocab, dims["panel"]):
                width = min(dims["panel"], vocab - col)
                pos = dict(**fields, col=col, width=width)
                if dx:
                    w = layout.operand("lm_head", weight, "dx", col, width)
                    trace.emit_op(
                        "vocab_dx_panel_accumulate", "lm_head", [ws, w], [ws], **pos
                    )
                if dw:
                    trace.emit_op(
                        "vocab_dw_panel_accumulate", "lm_head", [ws, xid] + ([dw] if b or row else []), [dw], **pos
                    )
                if adapted:
                    trace.emit_op(
                        "vocab_adapter_dz_db_accumulate",
                        "lm_head",
                        [
                            ws,
                            trace.record_tensor(z),
                            trace.record_tensor(head.B.weight),
                        ] + ([adapter_grads[1]] if b or row else [])
                        + ([adapter_grads[0]] if col else []),
                        adapter_grads,
                        **pos,
                        scale=head.scale,
                    )
            if dx:
                trace.emit_op("publish_vocab_dx", "lm_head", [ws], [dx], **fields)
    trace.phase = "backward"
    pairs = [(s, g) for s, g in zip(sources, grads) if g is not None]
    torch.autograd.backward([s for s, _ in pairs], [g for _, g in pairs])
    return dims
