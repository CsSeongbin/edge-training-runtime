import argparse
import json
from dataclasses import replace
from pathlib import Path

from .__main__ import save
from .search import describe, search
from .transfer import Op, Rates, Storage, Workload, solve


def validate(archive, root, compare_plans=search):
    source = json.loads(archive.read_bytes())
    data = source["metadata"]
    reference = source["summary"]
    raw = json.loads((root / data["graph_source"]).read_bytes())
    compute = json.loads((root / data["compute_source"]).read_bytes())
    profile_path = root / data["transfer_rates"]["source"].replace(chr(92), "/")
    transport = json.loads(profile_path.read_bytes())
    rates = Rates(transport["idle_bytes_per_ns"], transport["bytes_per_ns"], transport["protocol"])
    ops = [Op(**{k: tuple(v) if k in ("reads", "writes") else v
                 for k, v in row.items() if k in Op.__dataclass_fields__}) for row in source["operators"]]
    warm = [r for r in compute["runs"] if r["status"] == "PASS" and r["resident_reuse"]]
    if len(warm) != 1:
        raise ValueError("This validation fixture expects one warm dispatch trace")
    windows = {o.name: o.ns for o in ops}
    for op, counters in zip(raw["timeline"], warm[0]["operator_profile_ns"], strict=True):
        name = op["id"]
        duration = windows[name]
        if op["kind"] == "chunked_vocab_region":
            duration += sum(ns for key, ns in windows.items() if key.startswith(name + "/"))
        if duration != max(1, round(sum(counters))):
            raise ValueError(f"Measured execution time mismatch at {name}")
    storages = {k: Storage(**{f: s[f] for f in Storage.__dataclass_fields__}) for k, s in source["storages"].items()}
    budget = reference["live_budget_bytes"]
    staging = source["transport"]["staging_bytes"]
    original = describe(solve(Workload(ops, storages), rates, budget, staging=staging), (), 0)
    compare = {"peak_bytes": reference["live_peak_bytes"], "stall_ns": reference["planned_wait_ns"],
               "step_ns": reference["model_step_ns"], "load_bytes": reference["stage_bytes"]["read"],
               "offload_bytes": reference["stage_bytes"].get("write", 0)}
    if any(original[k] != v for k, v in compare.items()):
        raise ValueError("Recomputed baseline differs from the archived host plan")
    held = {k for k, s in source["storages"].items() if s["binding"]["role"] == "packed_vocab"}
    l0 = {t["storage"] for t in raw["tensors"].values()
          if t.get("source_weight", "").startswith("layers.0.") and t.get("immutable")
          and t.get("packed_orientation") == "transpose"}
    if len(l0) != 7 or len(held) != 32:
        raise ValueError(f"Unexpected packed weight geometry {len(l0)}, {len(held)}")
    held |= l0
    for s in held:
        storages[s] = replace(storages[s], pinned=True, retain=True)
    result = compare_plans(Workload(ops, storages), rates, budget, staging)
    plan = result["transfer_only"]
    for row in result.values():
        if not isinstance(row, dict) or "transfers" not in row:
            continue
        if any(t["storage"] in held for t in row["transfers"]):
            raise AssertionError("Pinned transfer")
        if any(a["end"] > b["start"] for a, b in zip(row["transfers"], row["transfers"][1:])):
            raise AssertionError("Lane collision")
    result["validation"] = dict(archive=str(archive.relative_to(root)), compute_source=data["compute_source"],
                                measured_dispatches_checked=len(raw["timeline"]), attention=compute["gqa_schedule"],
                                transfer_source=str(profile_path.relative_to(root)), archived_metrics_reproduced=compare,
                                unmatched_overlap_compute_ns=data["transfer_profile_fallback_compute_ns"],
                                warm_no_offload_dispatch_ms=[r["dispatch_ms"] for r in warm],
                                pinned_storages=sorted(held),
                                distinct_load_storages=len({t["storage"] for t in plan["transfers"] if t["kind"] == "read"}))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Reproduce a measured 3B fast-I/O solve and apply the requested residency policy.')
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--max-plans", type=int, help="Limit the host search, including the baseline")
    args = parser.parse_args()
    def compare(w, r, b, s):
        return search(w, r, b, s, max_plans=args.max_plans)
    save(validate(args.archive.resolve(), args.root.resolve(), compare), args.output)
