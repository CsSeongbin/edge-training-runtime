import json
from math import prod
from pathlib import Path
import re
from shutil import copyfile
from uuid import uuid4


def kernel_spec(graph, op):
    tensors = graph["tensors"]
    keys = list(dict.fromkeys(op["inputs"] + op["outputs"]))
    names = {key: f"T{i}" for i, key in enumerate(keys)}
    storages = {}

    def backing(key):
        desc = tensors[key]
        if "alias" in desc:
            return backing(desc["alias"])
        return desc.get("storage", key)

    def normalize_kernel_refs(value):
        if isinstance(value, (list, tuple)):
            return [normalize_kernel_refs(v) for v in value]
        if isinstance(value, dict):
            return {k: normalize_kernel_refs(v) for k, v in value.items()}
        if isinstance(value, str):
            return names.get(value, re.sub(r"\blayers\.\d+\.", "layers.*.", value))
        return value

    spec = normalize_kernel_refs(op)
    spec["tensors"] = {}
    for key in keys:
        desc = tensors[key]
        view = {k: normalize_kernel_refs(v) for k, v in desc.items()
                if k not in {"storage", "alias", "source"}}
        sid = backing(key)
        view["storage"] = storages.setdefault(sid, f"S{len(storages)}")
        if "source" in desc:
            view["source_shape"] = tensors[desc["source"]]["shape"]
        spec["tensors"][names[key]] = view
    views = {"aten.t.default", "aten.view.default", "aten._unsafe_view.default",
             "aten.transpose.int", "aten.slice.Tensor", "aten.expand.default",
             "aten.detach.default", "aten.unsqueeze.default"}
    if (op["op"] in views and op["inputs"] and op["outputs"] and
            all(backing(o) == backing(op["inputs"][0]) for o in op["outputs"])):
        spec["dispatch"] = "alias_only"
    return spec


def build_manifest(graph, memory):
    jobs = {}
    ids = {}
    order = []
    for op in graph["operators"]:
        spec = kernel_spec(graph, op)
        canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
        key = ids.setdefault(canonical, f"kernel_{len(ids)}")
        jobs.setdefault(key, spec)
        order.append(key)
    options = {k: graph[k] for k in ("checkpoint", "config", "batch", "sequence_length",
              "attention", "vocabulary", "weight_mode", "embedding", "training",
              "torch", "transformers", "adapters") if k in graph}
    return dict(version=2, id=uuid4().hex, workload=options, kernels=jobs, calls=order,
                graph_file="graph.json",
                peak_bytes=memory["peak"]["bytes"],
                transfer=dict(payload_bytes=24 << 20, memcpy_bytes=16 << 10,
                              load_request_bytes=4 << 20, offload_request_bytes=256 << 10,
                              load_qd=4, offload_qd=4))


def production_layout(graph, manifest):
    tensors = graph["tensors"]
    bytes_per_element = {"float16": 2, "float32": 4, "int64": 8, "uint8": 1}

    def storage(key):
        t = tensors[key]
        if "pool" in t:
            return "@pool/" + t["pool"]
        if "alias" in t:
            return storage(t["alias"])
        return t.get("storage", key)

    size, bindings, initial = {}, [], {}
    written = set()
    for op, key in zip(graph["operators"], manifest["calls"], strict=True):
        ids = list(dict.fromkeys(op["inputs"] + op["outputs"]))
        call = {f"T{i}": storage(t) for i, t in enumerate(ids)}
        bindings.append(call)
        if manifest["kernels"][key].get("dispatch") == "alias_only":
            continue
        for name in ids:
            s = storage(name)
            n = graph["raw_storage_bytes"].get(s)
            if n is None:
                t = tensors[name]
                n = prod(t["shape"]) * bytes_per_element[t["dtype"]]
            size[s] = max(size.get(s, 0), n)
        for name in op["inputs"]:
            s = storage(name)
            if s not in written and not s.startswith("@pool/"):
                initial[s] = None
        written.update(storage(name) for name in op["outputs"])
    if any(n <= 0 for n in size.values()):
        raise ValueError("Production layouts require nonempty physical buffers")
    assets, end = {}, 0
    for s in initial:
        assets[s] = end
        end += (size[s] + 4095) // 4096 * 4096
    return dict(manifest_id=manifest["id"], stores=size, calls=bindings, assets=assets, asset_bytes=end)


def export_bundle(directory, graph, memory, *, production=False):
    manifest = build_manifest(graph, memory)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tagged_graph = {**graph, "manifest_id": manifest["id"]}
    if production:
        layout = production_layout(graph, manifest)
        (directory / "production.json").write_text(json.dumps(layout), encoding="utf-8")
    graph_text = json.dumps(tagged_graph, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (directory / manifest["graph_file"]).write_text(graph_text, encoding="utf-8")
    source = Path(__file__).resolve()
    docs = source.parents[1] / "docs"
    if not docs.is_dir():
        docs = source.parents[3] / "docs"
    for name in ("bench.cpp", "backend.hpp", "transfer.hpp", "transfer.cpp", "json.hpp", "native_backend.cpp", "native_lower.hpp",
                 "collect.py", "CMakeLists.txt", "tiled.hpp", "production.hpp"):
        copyfile(source.with_name(name), directory / name)
    copyfile(docs / "benchmark.md", directory / "README.md")
    native = source.parents[1] / "native"
    for name in (
        "CMakeLists.txt", "src/backend.cpp", "src/common.cpp", "src/cpu_matmul.cpp",
        "src/cpu_matmul.hpp", "src/io.cpp", "src/trace.cpp", "support/qnn_bridge_abi.h",
        "include/mobile_ft/core.hpp", "include/mobile_ft/cpu_layout_policy.hpp", "include/mobile_ft/fp16.hpp",
        "include/mobile_ft/tp_timing.hpp", "third_party/opencl/CL/cl.h",
        "third_party/opencl/CL/cl_ext.h", "third_party/opencl/CL/cl_platform.h",
        "third_party/opencl/CL/cl_version.h", "third_party/licenses/Apache-2.0.txt",
        "third_party/licenses/nlohmann-json-MIT.txt",
    ):
        target = directory / "native" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(native / name, target)
    copyfile(docs / "native.md", directory / "native/README.md")
    object_archive = Path("prebuilt/android-arm64/libworkload_optimized.a")
    if (native / object_archive).is_file():
        target = directory / "native" / object_archive
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(native / object_archive, target)
    (directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False),
                                             encoding="utf-8")
    return manifest
