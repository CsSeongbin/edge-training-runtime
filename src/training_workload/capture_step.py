import argparse
import importlib.util
import sys
from pathlib import Path

import torch

from training_workload.benchmark.bundle import export_bundle
from training_workload.graph.memory import estimate_memory
from training_workload.graph.model import (
    capture_training_step as capture_step,
    prepare_capture_workload as make_workload,
    resolve_model,
)


def main():
    parser = argparse.ArgumentParser(description='Capture an actual PyTorch training step for models with data-dependent or multimodal graphs.\n\nRun in the Python environment that already supports the model. Only metadata is\nexported. The default CLI creates disposable random weights; a custom factory\nmay supply its own model, optimizer and forward_loss callable.')
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--lora-targets", nargs="+")
    parser.add_argument("--lora-rank", type=int)
    parser.add_argument("--lora-alpha", type=float)
    parser.add_argument("--lora-dropout", type=float)
    parser.add_argument(
        "--inputs", type=Path, help="safetensors model inputs including labels"
    )
    parser.add_argument(
        "--factory", type=Path, help="trusted local Python file defining make_workload"
    )
    parser.add_argument("--benchmark-out", required=True, type=Path)
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=0,
        help="initialize lazy optimizer state before capture",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be non-negative")
    if args.batch < 1 or args.seq < 2:
        parser.error("invalid batch or sequence length")
    spec = resolve_model(args.model, args.revision, args.offline)
    factory = make_workload
    if args.factory:
        entry = importlib.util.spec_from_file_location("local_workload", args.factory)
        if entry is None or entry.loader is None:
            parser.error("factory must be a Python module")
        mod = importlib.util.module_from_spec(entry)
        sys.modules[entry.name] = mod
        sys.path.insert(0, str(args.factory.resolve().parent))
        entry.loader.exec_module(mod)
        factory = mod.make_workload
    torch.manual_seed(args.seed)
    adapter = dict(
        targets=args.lora_targets,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )
    options = {}
    if args.factory:
        if args.dtype or any(v is not None for v in adapter.values()):
            parser.error(
                "A custom factory owns dtype, trainable parameters and optimizer"
            )
    else:
        options = dict(dtype=args.dtype, adapters=adapter)
    model, opt, loss = factory(
        spec, args.inputs, args.batch, args.seq, args.device, **options
    )
    for _ in range(args.warmup_steps):
        opt.zero_grad(set_to_none=True)
        loss(model).backward()
        opt.step()
    graph = capture_step(model, opt, loss, spec, args.batch, args.seq)
    graph["warmup_steps"] = args.warmup_steps
    graph["fixture_seed"] = args.seed
    if getattr(model, "_capture_adapters", None):
        graph["adapters"] = model._capture_adapters
    report = estimate_memory(graph)
    manifest = export_bundle(args.benchmark_out, graph, report)
    print(
        f"Captured {len(manifest['calls'])} calls and {len(manifest['kernels'])} signatures"
    )


if __name__ == "__main__":
    main()
