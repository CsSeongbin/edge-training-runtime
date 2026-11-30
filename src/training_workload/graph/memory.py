from collections import Counter, defaultdict
from math import prod


GIB = 1 << 30
ITEM_BYTES = {"float16": 2, "float32": 4, "int64": 8, "uint8": 1}


# Count aliased tensors by their backing storage and include shared workspace in the live peak.
def estimate_memory(graph):
    tensors, ops = graph["tensors"], graph["operators"]

    def sid(key):
        item = tensors[key]
        if "alias" in item:
            return sid(item["alias"])
        return item.get("storage", key)

    sizes = dict(graph["raw_storage_bytes"])
    kinds, pinned, pools = {}, set(), {}
    for key, item in tensors.items():
        if "storage" in item or "alias" in item:
            continue
        sizes[key] = prod(item["shape"]) * ITEM_BYTES[item["dtype"]]
        kinds[key] = item["kind"]
        if item.get("persistent"):
            pinned.add(key)
        if "pool" in item:
            pools[key] = item["pool"]
    starts, ends = {}, {}

    reservations = Counter()
    for s, pool in pools.items():
        reservations[pool] = max(reservations[pool], sizes[s])
    for i, op in enumerate(ops):
        for field in ("inputs", "outputs"):
            for key in op[field]:
                s = sid(key)
                starts.setdefault(s, 0 if field == "inputs" and s not in pools else i)
                ends[s] = i
        if op["op"] == "adamw":
            kinds[sid(op["inputs"][1])] = "gradients"
    converted = {sid(k) for k in graph["physical_sources"]}
    parameters = set(graph["parameter_aliases"].values())
    names = {}
    for key in sorted(parameters):
        s = sid(key)

        if s not in converted or s in starts:
            kinds[s] = "parameters"
            names[s] = key
            pinned.add(s)
    for key in graph["model_buffers"]:
        s = sid(key)
        kinds[s] = "model_buffers"
        pinned.add(s)
    for key in graph.get("entry_optimizer_state", ()):
        s = sid(key)
        kinds[s] = "optimizer_state"
        pinned.add(s)
    for key in graph.get("retained_until_end", ()):
        s = sid(key)
        starts.setdefault(s, 0)
        ends[s] = len(ops) - 1
    for s in pinned:
        starts[s] = 0
        ends[s] = len(ops) - 1
    events = defaultdict(Counter)
    scratch_events = Counter()
    pool_intervals = defaultdict(list)
    for s, begin in starts.items():
        if s in pools:
            pool_intervals[pools[s]].append((begin, ends[s]))
            scratch_events[begin] += sizes[s]
            scratch_events[ends[s] + 1] -= sizes[s]
            continue
        kind = kinds.get(s, "activations_inputs_and_temporaries")
        events[begin][kind] += sizes[s]
        events[ends[s] + 1][kind] -= sizes[s]
    phases, prepared = {}, {}

    def record(peaks, current, workspace, i, op):
        size = current.total() + workspace
        phase = op["phase"]
        if phase not in peaks or size > peaks[phase]["bytes"]:
            peaks[phase] = dict(
                bytes=size,
                phase=phase,
                operator_index=i,
                op=op["op"],
                role=op["role"],
                breakdown_bytes={**current, "workspace": workspace},
            )

    for pool, intervals in pool_intervals.items():
        ordered = sorted(intervals)
        if any(right[0] <= left[1] for left, right in zip(ordered, ordered[1:])):
            raise ValueError(f"simultaneous users of shared workspace {pool}")
    current = Counter()
    workspace = 0
    for i, op in enumerate(ops):
        current.update(events.get(i, {}))
        workspace += scratch_events[i]
        record(phases, current, workspace, i, op)
        record(prepared, current, reservations.total(), i, op)

    arena = {}
    offset = 0
    for s in sorted(pinned, key=lambda s: names.get(s, s)):
        if kinds[s] not in ("parameters", "packed_weights"):
            continue
        offset = (offset + 127) // 128 * 128
        arena[names.get(s, s)] = dict(
            storage=s, offset=offset, bytes=sizes[s], kind=kinds[s]
        )
        offset += sizes[s]
    payload = sum(row["bytes"] for row in arena.values())
    return dict(
        scope="physical_live_tensors",
        peak=max(phases.values(), key=lambda x: x["bytes"]),
        phase_peaks=phases,
        peak_with_prepared_workspaces=max(prepared.values(), key=lambda x: x["bytes"]),
        persistent_bytes=sum(sizes[s] for s in pinned),
        workspace_pools_bytes=dict(reservations),
        weight_payload_bytes=payload,
        weight_arena_extent_bytes=offset,
        weight_alignment_padding_bytes=offset - payload,
        weight_arena=arena,
    )


def compare_target(report, target):
    delta = target - report["peak"]["bytes"]
    return dict(
        target_bytes=target,
        fits=delta >= 0,
        excess_bytes=max(0, -delta),
        headroom_bytes=max(0, delta),
    )
