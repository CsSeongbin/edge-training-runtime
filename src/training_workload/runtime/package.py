from bisect import bisect_left
from collections import defaultdict
from dataclasses import asdict
from math import prod

from training_workload.benchmark.bundle import kernel_spec
from training_workload.planner.profile import DTYPE_BYTES
from training_workload.planner.transfer import aligned


def package(graph, profile, work, plan, staging, fixed):
    table = graph["tensors"]
    def backing(key):
        while "alias" in table[key]:
            key = table[key]["alias"]
        return str(table[key].get("storage", key))

    stores = {s: asdict(v) for s, v in work.storages.items()}
    pools = {}
    pool_ids = {}
    for key, desc in table.items():
        if "pool" in desc:
            s = backing(key)
            pool = "@pool/" + desc["pool"]
            if pool in work.storages:
                raise ValueError("Pool name collision")
            pool_ids[s] = pool
            size = graph["raw_storage_bytes"].get(s, prod(desc["shape"]) * DTYPE_BYTES[desc["dtype"]])
            pools[pool] = max(pools.get(pool, 0), size)

    sources = {o.name: o for o in work.ops}
    replay = {r["name"]: r for r in plan["replays"]}
    calls, kernels = [], {}
    access = defaultdict(list)
    for i, item in enumerate(plan["operators"]):
        original = sources[replay.get(item["name"], {}).get("producer", item["name"])]
        index = int(original.name.split("/", 1)[0])
        raw = graph["operators"][index]
        key = profile["calls"][index]
        spec = kernel_spec(graph, raw)
        if spec != profile["kernels"][key]:
            raise ValueError(f"Kernel specification mismatch for {original.name}")
        kernels[key] = spec
        route = min(profile["kernel_costs"][key], key=lambda r: r["host_ns"])
        reads = dict(zip(original.reads, item["reads"], strict=True))
        writes = dict(zip(original.writes, item["writes"], strict=True))
        if any(k in writes and writes[k] != v for k, v in reads.items()):
            raise ValueError("Cannot rebind an in-place operator to two storage versions")
        bindings = {**pool_ids, **reads, **writes}
        for src, dest in writes.items():
            if dest != src:
                stores[dest] = dict(size=stores[src]["size"], initial=False, backed=False, retain=False)
        keys = dict.fromkeys(raw["inputs"] + raw["outputs"])
        calls.append(dict(name=item["name"], key=key, pu=route["pu"], kernel=route["kernel"],
                          buffers={f"T{j}": bindings[backing(k)] for j, k in enumerate(keys)},
                          start=item["start_ns"], end=item["end_ns"]))
        for storage in set(item["reads"] + item["writes"]):
            access[storage].append(i)

    transfers = [dict(t) for t in plan["transfers"]]
    gaps = defaultdict(list)
    for t in transfers:
        gaps[t["storage"], t["before_op"]].append(t)
    holes = defaultdict(list)
    scratch_size = asset_size = 0
    assets, scratch = {}, {}
    for (s, following), steps in gaps.items():
        positions = access[s]
        pos = bisect_left(positions, following)
        if pos == len(positions) or positions[pos] != following:
            raise ValueError("Transfer deadline has no matching consumer")
        previous_end = calls[positions[pos-1]]["end"] if pos else 0
        writes = [t for t in steps if t["kind"] == "write"]
        holes[s].append((writes[-1]["end"] if writes else previous_end,
                         next(t["start"] for t in steps if t["kind"] == "copy_in")))
        if writes and s not in scratch:
            scratch[s] = scratch_size
            scratch_size += aligned(stores[s]["size"])
        for t in steps:
            t["scratch"] = bool(writes)

    events = []
    def event(time, priority, kind, arg):
        events.append((time, priority, kind, arg))
    for pool, size in pools.items():
        stores[pool] = dict(size=size, initial=False, retain=True, backed=False)
        event(0, 3, "alloc", pool)
    for s, positions in access.items():
        desc = stores[s]
        if desc["initial"]:
            assets[s] = asset_size
            asset_size += aligned(desc["size"])
        start = 0 if desc["initial"] else calls[positions[0]]["start"]
        end = plan["step_ns"] if desc["retain"] else calls[positions[-1]]["end"]
        initial = desc["initial"]
        for left, right in sorted(holes[s]):
            if not start <= left <= right <= end:
                raise ValueError(f"Invalid eviction for {s}")
            if start < left:
                event(start, 3, "initial" if initial else "alloc", s)
                event(left, 2, "free", s)
            start, initial = right, False
        if start < end:
            event(start, 3, "initial" if initial else "alloc", s)
            if not desc["retain"]:
                event(end, 2, "free", s)
    for i, call in enumerate(calls):
        event(call["start"], 4, "compute", i)
        event(call["end"], 0, "join_compute", i)
    for i, t in enumerate(transfers):
        event(t["start"], 5, "transfer", i)
        event(t["end"], 1, "join_transfer", i)

    result = dict(schema=3, backend=profile["backend"], manifest_id=profile["manifest_id"],
                transfer_backend=profile["transfer_backend"],
                budget=profile["tensor_budget_bytes"], fixed_unused=fixed-sum(pools.values()),
                staging=staging, protocol=profile["transfer_config"], scratch=scratch,
                scratch_bytes=scratch_size, assets=assets, asset_bytes=asset_size, stores=stores,
                calls=calls, kernels=kernels, transfers=transfers, events=sorted(events))

    validate_events(result)
    return result


def validate_events(p):
    live = set()
    stage_owner = None
    used = p["fixed_unused"] + aligned(p["staging"])
    peak = used
    if p["fixed_unused"] < 0 or not 0 < p["staging"] == aligned(p["staging"]):
        raise ValueError("Invalid fixed or staging allocation")
    for _, _, kind, arg in p["events"]:
        if kind in ("initial", "alloc"):
            if arg in live:
                raise ValueError(f"Overlapping allocation for {arg}")
            live.add(arg)
            used += aligned(p["stores"][arg]["size"])
            peak = max(peak, used)
        elif kind == "free":
            live.remove(arg)
            used -= aligned(p["stores"][arg]["size"])
        elif kind == "compute":
            call = p["calls"][arg]
            if set(call["buffers"].values()) - live:
                raise ValueError(f"Missing working buffer at {call['name']}")
        elif kind == "transfer":
            t = p["transfers"][arg]
            s, k = t["storage"], t["kind"]
            size, offset = t["bytes"], t["offset"]
            if not 0 < size <= p["staging"] or offset < 0:
                raise ValueError(f"Invalid staging span for {s}")
            if k in ("copy_in", "copy_out") and (s not in live or offset+size > p["stores"][s]["size"]):
                raise ValueError(f"Copy outside live tensor {s}")
            if k in ("read", "write") and (size % 4096 or offset % 4096):
                raise ValueError(f"Unaligned Direct I/O for {s}")
            token = (s, offset, t["before_op"])
            if k in ("read", "copy_out") and stage_owner is None:
                stage_owner = (token, "copy_in" if k == "read" else "write", size)
            elif stage_owner and (token, k) == stage_owner[:2]:
                first = stage_owner[2]
                if (k == "copy_in" and aligned(size) != first) or (k == "write" and aligned(first) != size):
                    raise ValueError(f"Storage and memcpy sizes disagree at {s}")
                stage_owner = None
            else:
                raise ValueError(f"Staging is overwritten or missing at {s}")
    if stage_owner is not None or peak > p["budget"]:
        raise ValueError(f"Unfinished staging or aligned tensor peak {peak} exceeds budget {p['budget']}")
    p["aligned_peak_bytes"] = peak
