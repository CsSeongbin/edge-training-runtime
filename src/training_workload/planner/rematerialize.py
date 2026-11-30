from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace

from .transfer import Storage, Workload


def backward_consumer(op):
    if op.phase == "backward":
        return True
    if op.phase in {"loss_backward", "vocab"}:
        return (op.kernel.startswith(("vocab_dx", "vocab_dw", "vocab_adapter_dz", "publish_vocab_dx"))
                or "/dx/" in op.name)
    return False


def verify_versions(reference, rebuilt, replays):
    def initial():
        return {key: (None, key) for key, st in reference.storages.items() if st.initial}

    values = initial()
    inputs, producer_by_name = {}, {}
    for op in reference.ops:
        producer_by_name[op.name] = op
        inputs[op.name] = tuple(values[key] for key in op.reads)
        values.update((key, (op.name, key)) for key in op.writes)
    values = initial()
    sites = {r["name"]: r for r in replays}
    original_index = 0
    for call in rebuilt.ops:
        if call.name in sites:
            site = sites[call.name]
            source = producer_by_name[site["producer"]]
            if site["before"] != reference.ops[original_index].name:
                raise ValueError(f"Wrong replay anchor at {call.name}")
        else:
            source = reference.ops[original_index]
            original_index += 1
            if call.name != source.name or call.writes != source.writes:
                raise ValueError(f"Original call order or output changed at {call.name}")
        if tuple(values[k] for k in call.reads) != inputs[source.name]:
            raise ValueError(f"Incorrect input version at {call.name}")
        if (call.kernel, call.pu, call.profile, call.ns) != (source.kernel, source.pu, source.profile, source.ns):
            raise ValueError(f"Replay route or cost mismatch at {call.name}")
        for key, dest in zip(source.writes, call.writes, strict=True):
            if rebuilt.storages[dest].size != reference.storages[key].size:
                raise ValueError(f"Incorrect replay allocation for {dest}")
            values[dest] = (source.name, key)
    if original_index != len(reference.ops):
        raise ValueError("Incomplete original graph")


class ReplayGraph:

    def __init__(self, work, pure):
        self.work = work
        self.writes = defaultdict(list)
        self.owner = {}
        for i, op in enumerate(work.ops):
            for key in op.writes:
                self.writes[key].append(i)
        for i, op in enumerate(work.ops):
            if op.phase != "forward" or op.kernel not in pure or set(op.reads).intersection(op.writes):
                continue
            values = []
            for key in op.writes:
                st = work.storages[key]
                if st.initial or st.retain or self.writes[key] != [i]:
                    break
                if st.pinned:


                    if work.accesses[key] != [i]:
                        break
                else:
                    values.append(key)
            else:
                self.owner.update((key, i) for key in values)
        self.roots = set()
        for at, op in enumerate(work.ops):
            if backward_consumer(op):
                self.roots.update(self.demands(op, at))

    def demands(self, consumer, at):
        for key in consumer.reads:
            p = self.owner.get(key)
            if p is None or p >= at:
                continue

            for arg in self.work.ops[p].reads:
                history = self.writes[arg]
                j = bisect_right(history, p)
                if j < len(history) and history[j] < at:
                    break
            else:
                yield p, at

    def parents(self, actions):
        return {parent for p, at in actions for parent in self.demands(self.work.ops[p], at)}

    def plans(self, baseline):
        offloaded = {e.gap.storage for e in baseline.evictions if not e.gap.readonly}
        seen, queue = set(), []

        def add(actions):
            plan = frozenset(actions)
            if plan not in seen:
                seen.add(plan)
                queue.append(plan)
                return True
            return False

        add(())
        yield queue[0]
        earliest = {}
        for p, at in sorted(self.roots):
            earliest.setdefault(p, at)
        groups = defaultdict(set)
        for p, at in earliest.items():
            op = self.work.ops[p]
            if offloaded.intersection(op.writes):
                groups[op.kernel].add((p, at))

        def priority(group):
            volume = sum(self.work.storages[k].size for p, _ in group
                         for k in self.work.ops[p].writes if k in offloaded)
            return volume / sum(self.work.ops[p].ns for p, _ in group)

        groups = sorted(groups.values(), key=priority, reverse=True)

        while groups:
            advanced = []
            for group in groups:
                if add(group):
                    yield queue[-1]
                available = {}
                for p, at in sorted(group):
                    available.setdefault(p, at)
                extra = set()
                for p, at in sorted(self.parents(group)):
                    if p not in available or at < available[p]:
                        extra.add((p, at))
                        available[p] = at
                if extra:
                    advanced.append(group | extra)
            groups = advanced
        roots = sorted(self.roots)
        for plan in queue:
            for action in sorted(self.parents(plan)) + roots:
                if action not in plan and add(plan | {action}):
                    yield queue[-1]

    def build(self, actions):
        if any(not (0 <= p < at < len(self.work.ops)) or not backward_consumer(self.work.ops[at])
               for p, at in actions):
            raise ValueError("Invalid replay anchor")
        if not set(actions) <= self.roots | self.parents(actions):
            raise ValueError("Replay has no valid consumer or would read a different input version")
        calls = defaultdict(list)
        for producer, anchor in sorted(actions):
            calls[anchor].append(producer)
        ops, stores = [], dict(self.work.storages)
        alias, replays = {}, []
        for anchor, original in enumerate(self.work.ops):
            for p in calls.get(anchor, ()):
                source = self.work.ops[p]
                name = f"@recompute/{p}/{anchor}/{source.name}"
                outputs = tuple(f"{name}/{k}" for k in source.writes)
                if any(k in stores for k in outputs):
                    raise ValueError("Replay storage name collision")
                reads = tuple(alias.get(k, k) for k in source.reads)
                ops.append(replace(source, name=name, phase="recompute", reads=reads, writes=outputs))
                for key, clone in zip(source.writes, outputs):
                    stores[clone] = Storage(stores[key].size, pinned=stores[key].pinned)
                    if key in self.owner:
                        alias[key] = clone
                replays.append(dict(name=name, producer=source.name, before=original.name,
                                    inputs=reads, bindings=dict(zip(source.writes, outputs))))
            ops.append(replace(original, reads=tuple(alias.get(k, k) for k in original.reads)))
        result = Workload(ops, stores)
        verify_versions(self.work, result, replays)
        for replay in replays:
            replay["consumers"] = {
                key: [result.ops[i].name for i in result.accesses[clone] if clone in result.ops[i].reads]
                for key, clone in replay["bindings"].items()}
        return result, replays
