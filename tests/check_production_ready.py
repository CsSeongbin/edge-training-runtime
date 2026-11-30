import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from check_tiled_llama import DTYPES, backing, model
from training_workload.benchmark.bundle import build_manifest, production_layout
from training_workload.benchmark.collect import scheduler_input
from training_workload.graph.memory import estimate_memory
from training_workload.graph.model import apply_lora, build_training_graph
from training_workload.planner.profile import benchmark_problem
from training_workload.planner.search import search
from training_workload.runtime.package import package


def check(runner, root):
    net, spec = model(41)
    targets = ["q_proj", "k_proj", "v_proj"]
    apply_lora(net, targets, 2, 2, 0)
    graph = build_training_graph(spec, 1, 7, weight_mode="native_shared",
                                 lora_targets=targets, lora_rank=2, vocab_ce="cpu",
                                 vocab_graph_rows=32)
    manifest = build_manifest(graph, estimate_memory(graph))
    layout = production_layout(graph, manifest)
    path, binding, assets, config = (root / file for file in
                                    ("manifest.json", "production.json", "tensors.bin", "device.json"))
    path.write_text(json.dumps(manifest))
    binding.write_text(json.dumps(layout))
    config.write_text(json.dumps(dict(enabled_pus=["cpu"], execution_mode="host_test", memory_backend="host_test",
                                      production_layout=str(binding), production_assets=str(assets))))
    buf = bytearray(layout["asset_bytes"])
    values = {graph["parameter_aliases"][n]: v for n, v in net.named_parameters()}
    values.update((n, v) for n, v in net.named_buffers() if n in graph["tensors"])
    values["input_ids"] = values["labels"] = torch.arange(1, 8).reshape(1, -1)
    for key, t in graph["tensors"].items():
        if t.get("kind") == "optimizer_state":
            values[key] = torch.zeros(t["shape"])
    initialized = set()
    for name, value in values.items():
        storage = backing(graph, name)
        if storage not in layout["assets"]:
            continue
        t = graph["tensors"][name]
        dtype = np.dtype(DTYPES[t["dtype"]])
        stride = t.get("stride")
        offset = layout["assets"][storage] + t.get("offset", 0) * dtype.itemsize
        np.ndarray(t["shape"], dtype, buf, offset,
                   strides=None if stride is None else tuple(s * dtype.itemsize for s in stride)
                   )[...] = value.detach().cpu().numpy()
        initialized.add(storage)
    assert set(layout["assets"]) == initialized, set(layout["assets"]) - initialized
    assets.write_bytes(buf)
    env = {**os.environ, "WORKLOAD_NATIVE_CONFIG": str(config)}
    command = [str(runner), str(path)]
    result = json.loads(subprocess.check_output(command, env=env))
    assert result["production_graphs_resident"] is True
    assert set(result["resident_tensor_bytes"]) == set(layout["stores"])
    assert len(result["graphs"]) == sum(spec.get("dispatch") != "alias_only" for spec in manifest["kernels"].values())
    assert all(result["resident_tensor_bytes"][s] >= size for s, size in layout["stores"].items())
    print(f"Production READY: {len(manifest['calls'])} calls, {len(result['graphs'])} prepared routes, "
          f"{len(result['resident_tensor_bytes'])} physical buffers.")
    transfer = manifest["transfer"]
    sample = dict(bytes=transfer["payload_bytes"], wall_ns=20_000_000, storage_ns=15_000_000,
                  memcpy_ns=4_000_000, concurrent_calls=0)
    profile = scheduler_input(manifest, dict(
        result, schema=1, manifest_id=manifest["id"], transfer_config=transfer,
        device="host-test", transfer_backend="direct-aio-batches-v1", with_overlap=False,
        memory={phase: [64 << 20] * 5 for phase in ("before", "ready", "after_warmup")},
        idle={direction: [sample] * 3 for direction in ("load", "offload")}))
    graph["manifest_id"] = manifest["id"]
    work, rates, budget, staging, fixed = benchmark_problem(graph, profile)
    plan = search(work, rates, budget, staging, fixed=fixed, max_plans=1)["fastest"]
    executable = package(graph, profile, work, plan, staging, fixed)
    assert len(executable["calls"]) == len(work.ops)
    print(f"READY -> collect -> plan -> package: {len(executable['calls'])} executable calls "
          "with fixture transfer measurements.")
    binding.write_text(json.dumps({**layout, "manifest_id": "unrelated-bundle"}))
    rejected = subprocess.run(command, env=env, capture_output=True)
    assert rejected.returncode and b"production layout belongs to another bundle" in rejected.stderr
    binding.write_text(json.dumps(layout))
    assets.write_bytes(buf[:-1])
    rejected = subprocess.run(command, env=env, capture_output=True)
    assert rejected.returncode and b"production asset image size mismatch" in rejected.stderr


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runner", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(12)
    with TemporaryDirectory() as directory:
        check(args.runner.resolve(), Path(directory))
