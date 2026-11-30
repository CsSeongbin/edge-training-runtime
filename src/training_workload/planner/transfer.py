from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
from math import ceil, floor, fsum, isfinite


MIB = 1 << 20
GIB = 1 << 30
ALIGN = 4096
PHASES = ("copy_out", "write", "read", "copy_in")
DEFAULT_PROTOCOL = {"read_request_bytes": 262144, "write_request_bytes": 262144,
                    "read_depth": 1, "write_depth": 1, "copy_bytes": 1048576}


def aligned(size):
    return (size + ALIGN - 1) // ALIGN * ALIGN


@dataclass(frozen=True, slots=True)
class Op:
    name: str
    ns: int
    pu: str
    phase: str
    reads: tuple = ()
    writes: tuple = ()
    profile: str = ""
    kernel: str = ""


@dataclass(frozen=True, slots=True)
class Storage:
    size: int
    initial: bool = False
    backed: bool = False
    pinned: bool = False
    retain: bool = False


@dataclass(frozen=True, slots=True)
class Gap:
    storage: str
    previous: int
    following: int
    bytes: int
    readonly: bool
    upper: int


@dataclass(frozen=True, slots=True)
class Stage:
    kind: str
    start: int
    end: int
    offset: int
    bytes: int


@dataclass(frozen=True, slots=True)
class Eviction:
    gap: Gap
    stages: tuple
    free: int
    reserve: int
    score: int


class Clock:
    def __init__(self, ops, waits=None):
        self.ops = ops
        self.waits = waits or {}
        self.starts, self.ends, self.compute = [], [], [0]
        t = 0
        for index, op in enumerate(ops):
            t += self.waits.get(index, 0)
            self.starts.append(t)
            t += op.ns
            self.ends.append(t)
            self.compute.append(self.compute[-1] + op.ns)
        self.end = t

    def compute_at(self, t):
        index = bisect_right(self.ends, t)
        if index == len(self.ops):
            return self.compute[-1]
        return self.compute[index] + max(0, t - self.starts[index])

    def bounds(self, gap):
        return (self.ends[gap.previous] if gap.previous >= 0 else 0, self.starts[gap.following])


class Curve:

    def __init__(self, windows):
        self.points, self.amounts, self.rates = [0], [0.0], []
        for end, rate in windows:
            if not isfinite(rate) or rate <= 0:
                raise ValueError("Transfer rates must be finite and positive")
            amount = self.amounts[-1] + (end - self.points[-1]) * rate
            if end == self.points[-1]:
                continue
            if self.rates and self.rates[-1] == rate:
                self.points[-1], self.amounts[-1] = end, amount
            else:
                self.points.append(end)
                self.amounts.append(amount)
                self.rates.append(rate)

    def service(self, t):
        i = bisect_right(self.points, t) - 1
        return self.amounts[i] if i == len(self.rates) else self.amounts[i] + (t - self.points[i]) * self.rates[i]

    def service_window(self, start, end):
        first = bisect_right(self.points, start) - 1
        last = bisect_left(self.points, end)
        return fsum((min(end, self.points[i + 1]) - max(start, self.points[i])) * self.rates[i]
                    for i in range(first, last))

    def finish(self, start, size, limit):
        need = self.service(start) + size
        if need > self.service(limit) + 1e-6:
            return None
        index = bisect_left(self.amounts, need)
        if index == len(self.amounts):
            return limit
        t = self.points[index - 1] + (need - self.amounts[index - 1]) / self.rates[index - 1]
        finish = max(start + 1, ceil(t - 1e-5))
        return finish if finish <= limit else None

    def begin(self, end, size, limit):
        remaining = self.service(end) - size
        if remaining + 1e-6 < self.service(limit):
            return None
        index = bisect_right(self.amounts, max(0, remaining)) - 1
        t = self.points[index] + (remaining - self.amounts[index]) / self.rates[index]
        start = min(end - 1, floor(t + 1e-5))
        return start if start >= limit else None


class Rates:
    def __init__(self, idle, measured, protocol=None):
        self.idle = idle
        self.measured = measured
        self.protocol = dict(DEFAULT_PROTOCOL if protocol is None else protocol)
        if set(self.protocol) != set(DEFAULT_PROTOCOL) or any(
                type(value) is not int or value <= 0 for value in self.protocol.values()):
            raise ValueError("Transfer protocol requires positive request sizes and queue depths")
        if any(self.protocol[f"{kind}_request_bytes"] % ALIGN for kind in ("read", "write")):
            raise ValueError("Direct I/O request size must be 4 KiB aligned")
        for row in (idle, *measured.values()):
            if set(row) != set(PHASES) or any(not isfinite(value) or value <= 0 for value in row.values()):
                raise ValueError(f"Expected one positive bytes/ns rate for each phase {PHASES}")

    def curves(self, clock, aware):
        if not aware:
            return {kind: Curve([(clock.end, rate)]) for kind, rate in self.idle.items()}
        windows = {kind: [] for kind in PHASES}
        prev = 0
        for op, start, end in zip(clock.ops, clock.starts, clock.ends):
            if start > prev:
                for kind in PHASES:
                    windows[kind].append((start, self.idle[kind]))
            rates = self.measured.get(op.profile, self.idle)
            for kind in PHASES:
                windows[kind].append((end, rates[kind]))
            prev = end
        return {kind: Curve(window) for kind, window in windows.items()}


class Lane:
    def __init__(self, stages=()):
        self.busy = sorted((stage.start, stage.end) for stage in stages)
        self.starts = [a for a, _ in self.busy]
        self.ends = [b for _, b in self.busy]
        if any(a > b for a, b in zip(self.ends, self.starts[1:])):
            raise ValueError("Overlapping storage/copy stages")

    def free(self, start, end, latest):
        if start >= end:
            return
        first = bisect_right(self.ends, start)
        last = bisect_left(self.starts, end)
        if latest:
            right = end
            for index in range(last - 1, first - 1, -1):
                left = self.ends[index]
                if left < right:
                    yield max(start, left), right
                right = self.starts[index]
            if start < right:
                yield start, right
        else:
            left = start
            for index in range(first, last):
                right = self.starts[index]
                if left < right:
                    yield left, min(end, right)
                left = self.ends[index]
            if left < end:
                yield left, end

    def in_flight_until(self, t):
        index = bisect_left(self.starts, t) - 1
        return self.ends[index] if index >= 0 and self.ends[index] > t else t


def stages_for(lane, curves, size, staging, release, deadline, *, load):
    kinds = ("read", "copy_in") if load else ("copy_out", "write")
    offsets = range(0, size, staging)
    by_chunk = []
    free = lane.free(release, deadline, latest=load)
    slot = next(free, None)
    for offset in reversed(offsets) if load else offsets:
        count = min(staging, size - offset)
        sizes = (aligned(count), count) if load else (count, aligned(count))
        while slot is not None:
            lo, hi = slot
            if load:
                middle = curves[kinds[1]].begin(hi, sizes[1], lo)
                start = curves[kinds[0]].begin(middle, sizes[0], lo) if middle is not None else None
                if start is not None:
                    by_chunk.append((Stage(kinds[0], start, middle, offset, sizes[0]),
                                     Stage(kinds[1], middle, hi, offset, sizes[1])))
                    slot = (lo, start)
                    break
            else:
                middle = curves[kinds[0]].finish(lo, sizes[0], hi)
                end = curves[kinds[1]].finish(middle, sizes[1], hi) if middle is not None else None
                if end is not None:
                    by_chunk.append((Stage(kinds[0], lo, middle, offset, sizes[0]),
                                     Stage(kinds[1], middle, end, offset, sizes[1])))
                    slot = (end, hi)
                    break
            slot = next(free, None)
        else:
            return None
    return tuple(stage for pair in (reversed(by_chunk) if load else by_chunk) for stage in pair)


def place(gap, clock, lane, curves, staging):
    release, deadline = clock.bounds(gap)
    if release >= deadline:
        return None
    writes = () if gap.readonly else stages_for(lane, curves, gap.bytes, staging, release, deadline, load=False)
    if writes is None:
        return None
    free = writes[-1].end if writes else release
    reads = stages_for(lane, curves, gap.bytes, staging, free, deadline, load=True)
    if reads is None:
        return None
    reserve = reads[1].start
    score = gap.bytes * (clock.compute_at(reserve) - clock.compute_at(free))
    return Eviction(gap, writes + reads, free, reserve, score) if score > 0 else None


class Workload:
    def __init__(self, ops, storages):
        self.ops, self.storages = tuple(ops), storages
        if not ops or len({op.name for op in ops}) != len(ops) or any(op.ns <= 0 for op in ops):
            raise ValueError("Expected distinct operators with positive durations")
        accesses = defaultdict(list)
        valid = {name for name, storage in storages.items() if storage.initial}
        for index, op in enumerate(ops):
            for name in dict.fromkeys((*op.reads, *op.writes)):
                if name not in storages or (name in op.reads and name not in valid):
                    raise ValueError(f"Invalid storage at {op.name}: {name}")
                accesses[name].append(index)
            valid.update(op.writes)
        if any(s.size <= 0 or (s.backed and not s.initial) for s in storages.values()):
            raise ValueError("Invalid initial storage size or backing")
        self.accesses = dict(accesses)
        self.reference = Clock(self.ops)
        self.gaps = self._gaps()

    def _gaps(self):
        gaps = []
        for name, positions in self.accesses.items():
            storage = self.storages[name]
            if storage.pinned:
                continue
            readonly = storage.backed
            previous = -1 if storage.initial else positions[0]
            for following in positions if storage.initial else positions[1:]:
                if previous >= 0 and name in self.ops[previous].writes:
                    readonly = False
                t = self.reference.ends[previous] if previous >= 0 else 0
                upper = storage.size * (self.reference.starts[following] - t)
                if upper > 0:
                    gaps.append(Gap(name, previous, following, storage.size, readonly, upper))
                previous = following
        return tuple(sorted(gaps, key=lambda gap: (-gap.upper, gap.storage, gap.previous)))

    def lifetimes(self, clock, evictions):
        holes = defaultdict(list)
        for item in evictions:
            holes[item.gap.storage].append((item.free, item.reserve))
        for name, positions in self.accesses.items():
            storage = self.storages[name]
            begin = 0 if storage.initial else clock.starts[positions[0]]
            end = clock.end if storage.retain else clock.ends[positions[-1]]
            for left, right in sorted(holes[name]):
                if not begin <= left <= right <= end:
                    raise ValueError(f"Invalid eviction lifetime: {name}")
                if begin < left:
                    yield name, begin, left, storage.size
                begin = right
            if begin < end:
                yield name, begin, end, storage.size


def memory_curve(lifetimes, staging, end):
    delta = defaultdict(int, {0: staging, end: -staging})
    for _, lo, hi, size in lifetimes:
        delta[lo] += size
        delta[hi] -= size
    live = 0
    curve = []
    for at, change in sorted(delta.items()):
        live += change
        if not curve or live != curve[-1][1]:
            curve.append((at, live))
    return curve


class Pressure:
    def __init__(self, curve, budget):
        spans = [(a, b) for (a, size), (b, _) in zip(curve, curve[1:]) if size > budget]
        self.starts = [a for a, _ in spans]
        self.ends = [b for _, b in spans]

    def first(self, start, end):
        index = bisect_right(self.ends, start)
        if index < len(self.starts) and self.starts[index] < end:
            return max(start, self.starts[index])
        return None


@dataclass(slots=True)
class Solution:
    clock: Clock
    evictions: list
    curve: list
    baseline_peak: int
    budget: int
    staging: int
    aware: bool

    @property
    def peak(self):
        return max(size for _, size in self.curve)


def _booked(evictions):
    return Lane(replace(first, end=second.end) for item in evictions
                for first, second in zip(item.stages[::2], item.stages[1::2]))


def _shift(clock, items, anchor, wait, rates, aware):
    at = clock.starts[anchor]
    new_clock = Clock(clock.ops, {**clock.waits, anchor: clock.waits.get(anchor, 0) + wait})
    curves = rates.curves(new_clock, aware)
    moved = []
    for item in items:
        stages = []
        for first, second in zip(item.stages[::2], item.stages[1::2]):
            if first.start >= at:
                first, second = (replace(stage, start=stage.start + wait, end=stage.end + wait)
                                 for stage in (first, second))
            elif second.end > at:
                middle = curves[first.kind].finish(first.start, first.bytes,
                                                    first.end + wait if first.end > at else first.end)
                finish = curves[second.kind].finish(middle, second.bytes, second.end + wait) if middle is not None else None
                if finish is None:
                    return None
                first, second = replace(first, end=middle), replace(second, start=middle, end=finish)
            stages.extend((first, second))
        free = (new_clock.bounds(item.gap)[0] if item.gap.readonly
                else max(stage.end for stage in stages if stage.kind == "write"))
        reserve = min(stage.start for stage in stages if stage.kind == "copy_in")
        score = item.gap.bytes * (new_clock.compute_at(reserve) - new_clock.compute_at(free))
        if score <= 0:
            return None
        moved.append(replace(item, stages=tuple(stages), free=free, reserve=reserve, score=score))
    return new_clock, moved, curves


def _wait_option(rates, aware, clock, items, lane, gap, pressure, staging, replaced=None):
    release, deadline = clock.bounds(gap)
    hit = pressure.first(release, deadline)
    if hit is None:
        return None


    pressure_op = max(0, bisect_right(clock.starts, hit) - 1)
    anchors = tuple(dict.fromkeys((pressure_op, gap.following)))
    anchors = tuple(i for i in anchors if clock.starts[i] >= release)
    if not anchors:
        return None
    chunks = ceil(gap.bytes / staging)
    padded = aligned(gap.bytes)
    read = ceil(padded / rates.idle["read"]) + ceil(gap.bytes / rates.idle["copy_in"]) + 2 * chunks
    write = (0 if gap.readonly else ceil(padded / rates.idle["write"])
             + ceil(gap.bytes / rates.idle["copy_out"]) + 2 * chunks)
    proposals = [(anchor,) for anchor in reversed(anchors)]
    if len(anchors) == 2 and write:
        proposals.append(anchors)
    best = None
    for chosen in proposals:
        inflight = sum(lane.in_flight_until(clock.starts[i]) - clock.starts[i] for i in chosen)
        maximum = read + write + inflight
        if best is not None:
            maximum = min(maximum, best[0] - 1)
        if maximum <= 0:
            continue

        def attempt(total):
            planned, moved = clock, items
            remaining = total
            marked = hit
            for anchor in chosen[:-1]:
                first = total * write // (read + write)
                if planned.starts[anchor] <= marked:
                    marked += first
                shifted = _shift(planned, moved, anchor, first, rates, aware)
                if shifted is None:
                    return None
                planned, moved, _ = shifted
                remaining -= first
            if planned.starts[chosen[-1]] <= marked:
                marked += remaining
            shifted = _shift(planned, moved, chosen[-1], remaining, rates, aware)
            if shifted is None:
                return None
            planned, moved, curves = shifted
            item = place(gap, planned, _booked(moved), curves, staging)
            if item is None or not item.free <= marked < item.reserve:
                return None
            if replaced is not None:
                if (item.score <= replaced.score or planned.compute_at(item.free) > clock.compute_at(replaced.free)
                        or planned.compute_at(item.reserve) < clock.compute_at(replaced.reserve)):
                    return None
            return planned, moved, item

        accepted = attempt(maximum)
        if accepted is None:
            continue

        lo, hi = 0, maximum
        while hi - lo > 1000:
            mid = (hi + lo) // 2
            option = attempt(mid)
            if option is None:
                lo = mid
            else:
                hi, accepted = mid, option
        best = (hi, *accepted)
    return best


def solve(work, rates, budget, *, staging=24 * MIB, aware=True, allow_wait=True):
    if staging <= 0 or staging % ALIGN or budget <= staging:
        raise ValueError("Budget must include a positive 4 KiB-aligned staging buffer")
    clock = work.reference
    curves = rates.curves(clock, aware)
    items = []
    selected = set()
    curve = memory_curve(work.lifetimes(clock, ()), staging, clock.end)
    baseline_peak = max(size for _, size in curve)
    while max(size for _, size in curve) > budget:
        pressure = Pressure(curve, budget)
        lane = _booked(items)
        best = None
        blocked = []
        for gap in work.gaps:
            if best is not None and gap.upper < best.score:
                break
            if gap in selected or pressure.first(*clock.bounds(gap)) is None:
                continue
            item = place(gap, clock, lane, curves, staging)
            if item is None or pressure.first(item.free, item.reserve) is None:
                blocked.append(gap)
            elif best is None or item.score > best.score:
                best = item
        if best is None and allow_wait:

            peak = Pressure(curve, max(size for _, size in curve) - 1)
            groups = (peak, pressure)
            tested = set()
            for target in groups:
                best_wait = None
                for gap in blocked:
                    if best_wait is not None and gap.upper < best_wait[-1].score:
                        break
                    hit = target.first(*clock.bounds(gap))
                    if hit is None or (gap, hit) in tested:
                        continue
                    tested.add((gap, hit))
                    option = _wait_option(rates, aware, clock, items, lane, gap, target, staging)
                    if option is not None and (best_wait is None or
                                               (option[-1].score, -option[0]) > (best_wait[-1].score, -best_wait[0])):
                        best_wait = option
                if best_wait is not None:
                    _, clock, items, best = best_wait
                    curves = rates.curves(clock, aware)
                    break
            if best is None:


                for old in sorted(items, key=lambda item: -item.gap.upper):
                    if old.score >= old.gap.upper or peak.first(*clock.bounds(old.gap)) is None:
                        continue
                    others = [item for item in items if item is not old]
                    option = _wait_option(rates, aware, clock, others, _booked(others), old.gap, peak, staging, old)
                    if option is not None:
                        _, clock, items, best = option
                        curves = rates.curves(clock, aware)
                        break
        if best is None:
            break
        selected.add(best.gap)
        items.append(best)
        curve = memory_curve(work.lifetimes(clock, items), staging, clock.end)
    return Solution(clock, items, curve, baseline_peak, budget, staging, aware)
