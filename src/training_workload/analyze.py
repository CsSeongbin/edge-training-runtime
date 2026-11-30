import argparse
import json
from pathlib import Path
import sys
import re

from training_workload.benchmark.bundle import export_bundle
from training_workload.graph.memory import GIB, estimate_memory
from training_workload.graph.model import (
    build_training_graph,
    count_operators,
    format_operator_table,
    resolve_model,
)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")


def main():
    cli = argparse.ArgumentParser(description='Generate a training operator inventory and estimate physical tensor memory.')
    cli.add_argument("--model", required=True, help="preset, local config.json/directory, or Hugging Face repo ID")
    cli.add_argument("--revision", help="Hub revision for config.json")
    cli.add_argument("--offline", action="store_true", help="use only local files and cached configs")
    cli.add_argument("--seq", type=int, default=1024)
    cli.add_argument("--batch", type=int, default=1)
    cli.add_argument(
        "--weight-mode",
        choices=("packed_split", "native_shared"),
        default="packed_split",
    )
    cli.add_argument(
        "--attention-state", choices=("restore", "saved_p"), default="restore"
    )
    cli.add_argument("--embedding", choices=("resident", "storage"), default="resident")
    cli.add_argument(
        "--short-attention-rows", choices=("active", "padded"), default="active"
    )
    cli.add_argument(
        "--vocab-graph-rows", type=int, choices=(32, 64, 128, 256, 512), default=512
    )
    cli.add_argument("--vocab-ce", choices=("gpu", "cpu"), default="gpu")
    cli.add_argument("--lora-targets", nargs="+")
    cli.add_argument("--lora-rank", type=int)
    cli.add_argument("--lora-alpha", type=float)
    cli.add_argument("--lora-dropout", type=float)
    cli.add_argument("--benchmark-out", type=Path, help="export device benchmark source and workload manifest")
    cli.add_argument("--production-bundle", action="store_true", help="export an all-resident physical binding layout")
    cli.add_argument("--out", type=Path, help="ordered operator and tensor graph JSON")
    cli.add_argument("--inventory", type=Path, help="operator counts JSON")
    cli.add_argument("--table", type=Path, help="shape and role inventory in Markdown")
    cli.add_argument(
        "--memory-report",
        type=Path,
        help="phase peaks and resident weight placement JSON",
    )
    a = cli.parse_args()
    if a.production_bundle and not a.benchmark_out:
        cli.error("--production-bundle requires --benchmark-out")
    try:
        spec = resolve_model(a.model, a.revision, a.offline)
        g = build_training_graph(
            spec,
            a.batch,
            a.seq,
            weight_mode=a.weight_mode,
            attention_state=a.attention_state,
            short_rows=a.short_attention_rows,
            vocab_graph_rows=a.vocab_graph_rows,
            vocab_ce=a.vocab_ce,
            embedding=a.embedding,
            lora_targets=a.lora_targets,
            lora_rank=a.lora_rank,
            lora_alpha=a.lora_alpha,
            lora_dropout=a.lora_dropout,
        )
    except ValueError as e:
        cli.error(str(e))
    report = estimate_memory(g)
    report.update(
        {
            k: g[k]
            for k in (
                "checkpoint",
                "sequence_length",
                "batch",
                "training",
                "weight_mode",
                "attention",
                "vocabulary",
                "embedding",
                "adapters",
            )
            if k in g
        }
    )
    p = report["peak"]
    print(
        f"Live peak {p['bytes']/GIB:.4f} GiB at {p['phase']} / {p['role']} / {p['op']}",
        file=sys.stderr,
    )
    if not any((a.out, a.memory_report, a.table, a.inventory, a.benchmark_out)):
        a.benchmark_out = Path("benchmark-build") / f"{re.sub(r'[^a-zA-Z0-9._-]+', '_', spec['checkpoint'])}-s{a.seq}-{a.weight_mode}"
    if a.benchmark_out:
        manifest = export_bundle(a.benchmark_out, g, report, production=a.production_bundle)
        print(f"Exported {len(manifest['kernels'])} operation signatures to {a.benchmark_out}",
              file=sys.stderr)
    if a.out:
        save(a.out, {**g, "memory": report})
    if a.memory_report:
        save(a.memory_report, report)
    if a.table:
        save(a.table, format_operator_table(g))
    if a.inventory:
        save(a.inventory, count_operators(g))


if __name__ == "__main__":
    main()
