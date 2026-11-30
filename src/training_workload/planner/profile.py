from collections import defaultdict
from math import prod, isfinite

from training_workload.benchmark.bundle import kernel_spec

from .transfer import Op, Rates, Storage, Workload

DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8,
               "int64": 8, "int32": 4, "int16": 2, "int8": 1, "uint8": 1, "bool": 1}


def phase_rates(row, payload):
    result = {}
    for direction, io, copy in (("load", "read", "copy_in"), ("offload", "write", "copy_out")):
        data = row[direction]


        wall = payload * 1e9 / data["bytes_per_second"]
        io_ns, copy_ns = data["storage_ns"], data["memcpy_ns"]
        if min(io_ns, copy_ns, wall) <= 0 or not isfinite(wall):
            raise ValueError("Expected a measured positive storage and copy duration")
        scale = wall / (io_ns + copy_ns)
        result[io], result[copy] = payload / (scale * io_ns), payload / (scale * copy_ns)
    return result


def benchmark_problem(graph, profile):
    if profile.get("schema") != 2:
        raise ValueError("Generate scheduler-input.json from a current benchmark bundle")
    if not profile.get("manifest_id") or profile["manifest_id"] != graph.get("manifest_id"):
        raise ValueError("Profile and physical graph differ")
    cfg = profile["transfer_config"]
    payload = cfg["payload_bytes"]
    tables = graph["tensors"]
    def sid(k):
        t = tables[k]
        return sid(t["alias"]) if "alias" in t else str(t.get("storage", k))
    sizes = {str(k): v for k, v in graph["raw_storage_bytes"].items()}
    pool, fixed_pool = {}, defaultdict(int)
    immutable, persistent, retain, pin = set(), set(), set(), set()
    for k, t in tables.items():
        s = sid(k)
        if s not in sizes:
            sizes[s] = prod(t["shape"]) * DTYPE_BYTES[t["dtype"]]
        if "pool" in t:
            pool[s] = t["pool"]
            fixed_pool[t["pool"]] = max(fixed_pool[t["pool"]], sizes[s])
        if t.get("persistent"):
            persistent.add(s)
        if t.get("kind") == "packed_weights":
            immutable.add(s)
    params = {sid(k) for k in graph["parameter_aliases"].values()}
    weight_sources = params | immutable
    transposed_weights = {}
    buffers = {sid(k) for k in graph["model_buffers"]}
    state = {sid(k) for k in graph.get("entry_optimizer_state", ())}
    retain.update(sid(k) for k in graph.get("retained_until_end", ()))
    ops, routes, written, used, first_reads = [], {}, set(), set(), set()
    for index, (raw, key) in enumerate(zip(graph["operators"], profile["calls"], strict=True)):
        if kernel_spec(graph, raw) != profile["kernels"][key]:
            raise ValueError(f"Kernel specification mismatch at call {index}")
        reads = tuple(dict.fromkeys(sid(k) for k in raw["inputs"] if sid(k) not in pool))
        writes = tuple(dict.fromkeys(sid(k) for k in raw["outputs"] if sid(k) not in pool))
        choices = profile["kernel_costs"][key]
        if not choices:
            if not set(writes) <= set(reads):
                raise ValueError(f"Missing measured kernel at call {index}")
            continue
        if raw["op"] == "embedding_read_rows":
            raise ValueError("Storage-row embedding requires explicit row-read lane reservations")
        best = min(choices, key=lambda r: r["host_ns"])
        if profile["with_overlap"] and key not in routes:
            routes[key] = phase_rates(best["overlap"], payload)
        if raw["op"] in ("vocab_matmul", "vocab_dx_panel_accumulate", "projection_forward"):
            is_l0 = ".layers.0." in "." + raw["role"] + "."
            if raw["op"] != "projection_forward" or is_l0:
                operands = (transposed_weights.get(s, s) for s in reads)
                pin.update(s for s in operands if s in weight_sources)
        for s in writes:
            transposed_weights.pop(s, None)
        if raw["op"] == "transpose_copy" and len(reads) == len(writes) == 1 and reads[0] in weight_sources:
            transposed_weights[writes[0]] = reads[0]
        first_reads.update(set(reads) - written)
        used.update((*reads, *writes))
        written.update(writes)
        ops.append(Op(f"{index}/{raw['op']}", round(best["host_ns"]), best["pu"], raw["phase"],
                      reads, writes, key, raw["op"]))
    converted = {sid(k) for k in graph["physical_sources"]}
    params -= converted - used
    persistent |= params | buffers | state
    retain |= persistent
    immutable = (params | immutable) - written
    fixed = sum(fixed_pool.values()) + sum(sizes[s] for s in persistent - used)
    stores = {s: Storage(sizes[s], s in persistent | first_reads, s in immutable,
                         s in pin or s in buffers, s in retain) for s in used if sizes[s] > 0}
    if any(s not in stores for op in ops for s in (*op.reads, *op.writes)):
        raise ValueError("Empty physical operands require a no-op route")
    rates = Rates(phase_rates(profile["idle"], payload), routes,
                  dict(read_request_bytes=cfg["load_request_bytes"], write_request_bytes=cfg["offload_request_bytes"],
                       read_depth=cfg["load_qd"], write_depth=cfg["offload_qd"], copy_bytes=cfg["memcpy_bytes"]))
    return Workload(ops, stores), rates, profile["tensor_budget_bytes"], payload, fixed
