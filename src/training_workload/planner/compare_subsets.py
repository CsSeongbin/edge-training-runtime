import argparse
from collections import Counter
import json
from pathlib import Path

from .search import describe, recipes, rewrite
from .transfer import solve
from .validate_archive import validate


def vocab_cut_bound(work, base, choices, budget, staging):
    at = next(i for i, op in enumerate(work.ops) if op.name.endswith("/3072/ce"))
    best_case = []
    substitutes = set()
    outputs = {c.outputs[0] for c in choices}
    for c in choices:
        op = work.ops[c.producer]
        result, = c.outputs
        assert c.producer < at < c.first_backward
        if op.kernel == "silu":

            assert all(max(work.accesses[k]) > at and k not in outputs for k in op.reads)
            best_case.append(c)
        else:

            possible = [k for k in op.reads if work.accesses[k][-1] == c.producer
                        and k not in outputs and not work.storages[k].backed
                        and not work.storages[k].retain
                        and work.storages[k].size == work.storages[result].size]
            k = next(k for k in possible if k not in substitutes)
            assert not work.storages[result].backed
            substitutes.add(k)
    relaxed = rewrite(work, best_case)
    clock = relaxed.reference
    assert relaxed.ops[at].name == work.ops[at].name
    at_time = clock.starts[at]
    active = {k: size for k, start, end, size in relaxed.lifetimes(clock, ()) if start <= at_time < end}
    used = set(work.ops[at].reads + work.ops[at].writes)
    assert not substitutes.intersection(active)
    gap = max(0, sum(active.values()) + staging - budget)
    backed = sum(size for k, size in active.items() if k not in used
                 and relaxed.storages[k].backed and not relaxed.storages[k].pinned)

    return dict(op=work.ops[at].name, shortfall_bytes=gap, evictable_backed_bytes=backed,
                lower_bound_bytes=gap + max(0, gap - backed))


def compare(work, rates, budget, staging, trials, verify_all):
    base = solve(work, rates, budget, staging=staging)
    options = recipes(work, base)
    def replay(indices):
        selected = [options[i] for i in indices]
        sol = solve(rewrite(work, selected), rates, budget, staging=staging) if selected else base
        return describe(sol, selected, 0)
    rows = {}
    for trial in trials:
        indices = tuple(trial["indices"])
        if indices != tuple(sorted(set(indices))) or any(i < 0 or i >= len(options) for i in indices):
            raise ValueError("Invalid recipe indices")
        if trial["targets"] != [s for i in indices for s in options[i].outputs]:
            raise ValueError("Recipe catalogue mismatch")
        rows[indices] = trial
    possible = {ix: row for ix, row in rows.items() if row["peak_bytes"] <= budget
                and (not ix or row["total_bytes"] < rows[()]["total_bytes"])}
    least = min(possible, key=lambda ix: (possible[ix]["total_bytes"], possible[ix]["step_ns"]))
    fast = min(possible, key=lambda ix: (possible[ix]["step_ns"], possible[ix]["total_bytes"]))
    checked = {}
    published = {(), least, fast}
    for ix in (rows if verify_all else published):
        plan = replay(ix)
        for key in ("load_bytes", "offload_bytes", "total_bytes", "peak_bytes", "recompute_ns", "stall_ns", "step_ns"):
            if plan[key] != rows[ix][key]:
                raise ValueError(f"Replay mismatch for {ix}, {key}")
        if ix in published:
            checked[ix] = plan
    bound = vocab_cut_bound(work, base, options, budget, staging)
    assert checked[least]["total_bytes"] >= bound["lower_bound_bytes"]
    neighbors = {tuple(sorted(set(least) ^ {i})) for i in range(len(options))}
    return dict(budget_bytes=budget, staging_bytes=staging, candidates=len(options), evaluated=len(rows),
                feasible=sum(row["peak_bytes"] <= budget for row in rows.values()),
                total_subsets=2**len(options), all_resident_peak_bytes=base.baseline_peak,
                candidates_by_kernel=dict(Counter(work.ops[c.producer].kernel for c in options)),
                single_changes_checked=len(neighbors.intersection(rows)),
                single_change_minimum_proven=neighbors.issubset(rows),
                transfer_bound=bound, fastest_proven=(checked[fast]["step_ns"] == work.reference.end),
                minimum_transfer_proven=(checked[least]["total_bytes"] == bound["lower_bound_bytes"]
                                         or len(rows) == 2**len(options)),
                transfer_only=checked[()], lowest_verified_transfer=checked[least], fastest=checked[fast])


def main():
    cli = argparse.ArgumentParser(description='Audit a recorded set of 3B/4096 rematerializations against the verified archive.')
    for key in ("archive", "trials", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--verify-all", action="store_true")
    args = cli.parse_args()
    trials = json.loads(args.trials.read_bytes())
    def run(w, rates, budget, staging):
        return compare(w, rates, budget, staging, trials, args.verify_all)
    result = validate(args.archive.resolve(), Path.cwd().resolve(), run)
    args.output.mkdir(exist_ok=True, parents=True)
    for name in ("transfer_only", "lowest_verified_transfer", "fastest"):
        row = result[name]
        (args.output / (name+".json")).write_text(json.dumps(row, separators=(",", ":")), encoding="utf-8")
        result[name] = {k: v for k, v in row.items() if k not in ("operators", "transfers")}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
