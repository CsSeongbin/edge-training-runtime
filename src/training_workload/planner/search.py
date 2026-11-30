from dataclasses import dataclass, replace
from .rematerialize import ReplayGraph
from collections import defaultdict
from .transfer import Op, Storage, Workload, solve



PURE = frozenset({
    "aten.mm.default", "aten.bmm.default", "aten.mul.Tensor", "aten.add.Tensor",
    "aten.silu.default", "aten.neg.default", "aten.rsqrt.default", "aten.pow.Tensor_Scalar",
    "aten.mean.dim", "aten.cat.default", "aten.clone.default", "aten._to_copy.default",
    "projection_forward", "packed_inline_matmul", "hmx_packed_mm", "mul", "add",
    "silu", "rms_norm", "rope", "lora_zb_scale_add",
})


@dataclass(frozen=True)
class Recipe:
    producer: int
    outputs: tuple
    first_backward: int


def recipes(work, base, pure=PURE):
    offloaded = {e.gap.storage for e in base.evictions if not e.gap.readonly}
    writers = defaultdict(list)
    for i, op in enumerate(work.ops):
        for s in op.writes:
            writers[s].append(i)
    choices = []
    for i, op in enumerate(work.ops):
        if op.phase != "forward" or op.kernel not in pure:
            continue
        if set(op.reads).intersection(op.writes) or any(writers[s] != [i] for s in op.writes):
            continue
        if any(work.storages[s].initial or work.storages[s].retain or work.storages[s].pinned
               for s in op.writes):
            continue
        saved = {s: [j for j in work.accesses[s] if work.ops[j].phase == "backward"]
                 for s in op.writes if s in offloaded}
        saved = {s: js for s, js in saved.items() if js}
        if not saved:
            continue

        for s, uses in saved.items():
            at = uses[0]
            if not any(any(i < w < at for w in writers[arg]) for arg in op.reads):
                choices.append(Recipe(i, (s,), at))
    return choices


def rewrite(work, selected):


    grouped = defaultdict(list)
    for recipe in selected:
        grouped[recipe.producer].append(recipe)
    selected = [Recipe(i, tuple(s for r in group for s in r.outputs),
                       min(r.first_backward for r in group)) for i, group in grouped.items()]
    by_output = {s: r for r in selected for s in r.outputs}
    at = {r: r.first_backward for r in selected}
    for r in sorted(selected, key=lambda r: -r.producer):
        for s in work.ops[r.producer].reads:
            if s in by_output:
                parent = by_output[s]
                at[parent] = min(at[parent], at[r])
    inserts = defaultdict(list)
    for r in sorted(selected, key=lambda r: r.producer):
        inserts[at[r]].append(r)
    ops, stores, aliases = [], dict(work.storages), {}
    for i, op in enumerate(work.ops):
        for r in inserts[i]:
            old = work.ops[r.producer]
            name = f"@recompute/{r.producer}/{old.name}"
            out = tuple(f"{name}/{s}" for s in old.writes)
            if any(s in stores for s in out):
                raise ValueError("Rematerialized storage name collision")
            for s, new in zip(old.writes, out):
                stores[new] = Storage(stores[s].size)
            ops.append(replace(old, name=name, phase="recompute",
                               reads=tuple(aliases.get(s, s) for s in old.reads), writes=out))
            aliases.update({s: new for s, new in zip(old.writes, out) if s in r.outputs})
        ops.append(replace(op, reads=tuple(aliases.get(s, s) for s in op.reads)))
    return Workload(ops, stores)


def describe(solution, selected, fixed):
    sizes = defaultdict(int)
    schedule = []
    for e in solution.evictions:
        for stage in e.stages:
            sizes[stage.kind] += stage.bytes
            schedule.append(dict(storage=e.gap.storage, before_op=e.gap.following,
                                 **{key: getattr(stage, key) for key in ("start", "end", "kind", "bytes", "offset")}))
    clock = solution.clock
    return dict(load_bytes=sizes["read"], offload_bytes=sizes["write"],
                total_bytes=sizes["read"] + sizes["write"],
                recompute_ns=sum(o.ns for o in clock.ops if o.phase == "recompute"),
                stall_ns=sum(clock.waits.values()), step_ns=clock.end, peak_bytes=solution.peak + fixed,
                targets=[s for r in selected for s in r.outputs],
                operators=[dict(name=o.name, start_ns=a, end_ns=b, reads=o.reads, writes=o.writes)
                           for o, a, b in zip(clock.ops, clock.starts, clock.ends)],
                transfers=sorted(schedule, key=lambda s: s["start"]))


def search(work, rates, budget, staging, *, fixed=0, pure=PURE, max_plans=None):
    if max_plans is not None and max_plans < 1:
        raise ValueError("max_plans must include at least the transfer-only plan")
    def plan(w):
        return solve(w, rates, budget - fixed, staging=staging)

    root = plan(work)
    if root.peak + fixed > budget:
        raise ValueError("Transfer-only planning did not reach the tensor budget")
    base = describe(root, (), fixed)
    base["replays"] = []
    smallest = fastest = base
    graph = ReplayGraph(work, pure)
    tried = feasible = reduced = 0
    complete = True


    plans = graph.plans(root) if base["total_bytes"] else (frozenset(),)
    for actions in plans:
        if tried == max_plans:
            complete = False
            break
        tried += 1
        if not actions:
            feasible += 1
            continue
        rebuilt, replays = graph.build(actions)
        sol = plan(rebuilt)
        if sol.peak + fixed > budget:
            continue
        feasible += 1
        row = describe(sol, (), fixed)
        if row["total_bytes"] >= base["total_bytes"]:
            continue
        reduced += 1
        row["replays"] = replays
        row["targets"] = sorted({k for replay in replays for k, users in replay["consumers"].items() if users})
        if (row["total_bytes"], row["step_ns"]) < (smallest["total_bytes"], smallest["step_ns"]):
            smallest = row
        if (row["step_ns"], row["total_bytes"]) < (fastest["step_ns"], fastest["total_bytes"]):
            fastest = row
    return dict(budget_bytes=budget, staging_bytes=staging, fixed_bytes=fixed,
                all_resident_peak_bytes=root.baseline_peak + fixed,
                candidates=len(graph.roots), evaluated=tried, feasible=feasible, reduced=reduced,
                search_scope="backward reads and recursively required deterministic forward producers",
                search_complete=complete, max_plans=max_plans,
                minimum_transfer_proven=complete or smallest["total_bytes"] == 0,
                fastest_proven=complete or fastest["step_ns"] == work.reference.end,
                transfer_only=base, minimum_transfer=smallest, fastest=fastest)
