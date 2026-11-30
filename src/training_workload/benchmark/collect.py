import argparse
import json
import os
from pathlib import Path
from statistics import median
import tempfile


def positive(value):
    if type(value) is not int or value <= 0:
        raise ValueError(f"expected a positive integer, got {value!r}")
    return value


def rates(groups, config, overlap):
    result = {}
    for direction in ("load", "offload"):
        rows = groups[direction]
        if len(rows) < 3:
            raise ValueError(f"missing {direction} repeats")
        samples = []
        for r in rows:
            n = positive(r["bytes"])
            t = positive(r["wall_ns"])
            if (n != config["payload_bytes"] or
                positive(r["storage_ns"]) + positive(r["memcpy_ns"]) > t or
                bool(r["concurrent_calls"]) != overlap):
                raise ValueError(f"invalid {direction} transfer sample")
            samples.append(n * 1e9 / t)
        result[direction] = {"bytes_per_second": median(samples),
                             "wall_ns": median(r["wall_ns"] for r in rows),
                             "storage_ns": median(r["storage_ns"] for r in rows),
                             "memcpy_ns": median(r["memcpy_ns"] for r in rows)}
    return result


def scheduler_input(manifest, run):
    if manifest.get("version") != 2:
        raise ValueError("Re-export the benchmark bundle with the current version")
    manifest_id = manifest["id"]
    if (not isinstance(manifest_id, str) or not manifest_id or run["manifest_id"] != manifest_id
            or run["schema"] != 1 or run["transfer_config"] != manifest["transfer"]):
        raise ValueError("workload/profile mismatch")
    if run.get("production_graphs_resident") is not True:
        raise ValueError("production graph and binding residency not confirmed; "
                         "use a backend that prepares the full workload")
    if not run.get("graphs") or not run.get("device") or not run.get("backend"):
        raise ValueError("missing device, backend or READY graphs")
    transfer_backend = run.get("transfer_backend")
    if not isinstance(transfer_backend, str) or not transfer_backend:
        raise ValueError("missing transfer backend identity")
    os_samples = run["memory"]
    for name in ("before", "ready", "after_warmup"):
        if len(os_samples[name]) < 5 or not all(positive(v) for v in os_samples[name]):
            raise ValueError(f"missing {name} memory sample")
    resident = sum(positive(v) for v in run["resident_tensor_bytes"].values())


    target = min(min(os_samples[k]) for k in ("ready", "after_warmup")) + resident
    budgets = {"tensor_budget_bytes": target, "resident_modeled_bytes": resident,
               "headroom_samples_bytes": os_samples}
    kernels = {}
    missing = []
    if set(run.get("kernels", {})) != set(manifest["kernels"]):
        raise ValueError("missing or unexpected kernel IDs")
    idle = rates(run["idle"], manifest["transfer"], False)
    for key in manifest["kernels"]:
        routes = []
        for row in run["kernels"][key]:
            if row["pu"] not in ("cpu", "gpu", "npu") or not row["kernel"]:
                raise ValueError(f"unidentified route {key}")
            times = row["host_ns"]
            if len(times) < 3 or not all(positive(t) for t in times):
                raise ValueError(f"missing kernel timings {key}")
            route = dict(pu=row["pu"], kernel=row["kernel"], host_ns=median(times))
            if run["with_overlap"]:
                route["overlap"] = rates(row["overlap"], manifest["transfer"], True)
            routes.append(route)
        if not routes and manifest["kernels"][key].get("dispatch") != "alias_only":
            missing.append(f"{manifest['kernels'][key]['op']} ({key[:12]})")
        kernels[key] = routes
    if missing:
        raise ValueError("no measured route for: " + ", ".join(missing))
    return dict(schema=2, manifest_id=manifest_id, device=run["device"], backend=run["backend"],
                kernels=manifest["kernels"], transfer_backend=transfer_backend,
                with_overlap=run["with_overlap"], graphs=run["graphs"], **budgets, idle=idle, kernel_costs=kernels,
                transfer_config=manifest["transfer"], calls=manifest["calls"])


def main():
    parser = argparse.ArgumentParser(description='Validate a completed device run and emit costs in bytes and nanoseconds.')
    for key in ("manifest", "result", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    try:
        manifest, run = (json.loads(p.read_text(encoding="utf-8-sig"))
                         for p in (args.manifest, args.result))
        graph_path = args.manifest.parent / manifest["graph_file"]
        graph = json.loads(graph_path.read_text(encoding="utf-8-sig"))
        if graph.get("manifest_id") != manifest["id"] or len(graph["operators"]) != len(manifest["calls"]):
            raise ValueError("physical graph and benchmark manifest differ")
        profile = scheduler_input(manifest, run)
    except (ValueError, KeyError, TypeError, OSError) as e:
        parser.exit(2, f"Incomplete profile: {e}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False,
                                     encoding="utf-8") as out:
        json.dump(profile, out, allow_nan=False)
    os.replace(out.name, args.output)


if __name__ == "__main__":
    main()
