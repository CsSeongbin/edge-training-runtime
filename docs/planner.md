# Memory planner

`training-plan` takes a physical training graph and a device profile. It selects operator execution routes and schedules tensor offloading, prefetching, and activation recomputation under a memory budget.

```sh
training-plan out/graph.json out/scheduler-input.json out/plans
```

Use `--plan-only` to generate JSON plans without building the Android executable.

## Output files

| File | Description |
| --- | --- |
| `transfer_only.json` | Baseline using offloading and prefetching without activation recomputation |
| `minimum_transfer.json` | Plan with the lowest total read and write volume |
| `fastest.json` | Plan with the lowest predicted step latency |
| `summary.json` | Plan metrics, search status, and the `with_overlap` profile flag |

The minimum-transfer plan breaks ties by step latency; the fastest plan breaks ties by transfer volume. Both compare the baseline with feasible recomputation plans that reduce total read and write volume relative to the baseline.

Each plan contains operator and transfer timelines. The `replays` field identifies the forward operators to recompute, their original consumer positions, the input buffers, and the consumers of each regenerated output.

Step latency is a host-side prediction, not a device measurement. Peak memory is the modeled live storage size, excluding QNN internal allocations and other process memory.

## Scheduling

### Operator placement

`profile.py` checks the bundle ID and matches the kernel specification for every call against the device profile. It selects the single PU with the lowest measured host latency for each operator and converts idle and overlapped transfer measurements into rates for `read`, `write`, `copy_in`, and `copy_out`.

With the default profile (`with_overlap: true`), the planner applies the selected route's overlap rates during the operator and idle rates between operators. Profiles collected with `workload_bench` and `--no-overlap` (`with_overlap: false`) apply idle rates throughout the step.

Aliased tensors count as one backing allocation. The attention and vocabulary workspace pools are each reserved at their maximum size. Vocabulary weights and the forward projection weights of layer 0 are pinned. When a projection uses a materialized transpose of a row-major weight, the planner pins the original backing weight.

The storage-backed embedding lookup path requires separate lane reservations and is not yet supported by the profile converter.

### Tensor offloading and prefetching

`transfer.py` starts from the original tensor lifetimes and inserts transfers to reduce memory usage in intervals that exceed the budget. Candidates are ranked by the amount of memory freed multiplied by the duration of the operator interval over which it can remain free. For a given candidate, offloading is scheduled as early as possible after the previous use and prefetching as late as possible before the next use.

An activation can release its working buffer after `copy_out → write` completes. It is restored by `read → copy_in`. Frozen weights are read from their original file rather than written to scratch. Direct I/O and memcpy share one serial transfer lane; staging and pinned workspace allocations count toward the budget. The solver may insert stalls when otherwise unable to meet the budget.

The transfer-only plan must satisfy the budget before the recomputation search starts.

### Activation recomputation

`rematerialize.py` walks backward from the inputs to backward operators and explicit vocabulary gradient calls to find deterministic forward producers. The search is not restricted to producers of previously offloaded tensors. It considers retaining a producer's inputs, recomputing their producers as well, or expanding multiple dependency branches.

Operations involving RNG, state mutation, or ambiguous aliasing remain outside the replay region. The planner does not snapshot earlier versions of a tensor, so a producer cannot be replayed at a point where a required input version has already been overwritten.

Replays are placed immediately before the original backward consumer. Dependencies execute first, and later consumers may share the regenerated output. The search can also replay the same producer at another consumer position.

All outputs of each replayed operator and its private workspace count toward memory usage. Regenerated storage remains live until its last consumer; long gaps within that lifetime can be scheduled for offloading. An independent value-version checker verifies inputs, execution routes, and output sizes for both original calls and replays.

### Plan search

`search.py` solves the transfer schedule again for each recomputation combination. This accounts for additional input loads, forward-direction packed weights, recomputation latency, and the resulting tensor lifetimes. An intermediate candidate with higher latency or transfer volume does not stop the search over its extensions.

By default, the search evaluates all combinations defined by the producer and consumer-position rules above. For large graphs, use `--max-plans N` to cap the number of host evaluations, including the baseline. A capped search prioritizes producer-type groups of offloaded values and their upstream operators.

If `search_complete` is `false` in `summary.json`, the result is the best plan among those evaluated, not necessarily the best over the entire search space. Zero transfer bytes and the original compute time without transfer stalls provide lower bounds for the two objectives.

## Reproducing archived experiments

### 3B, sequence length 1024

`validate_archive.py` compares per-call timings and summed vocabulary panel timings against the archived 512-tile measurements. It uses the archived fast Direct I/O measurements for reads and writes and the measured memcpy costs in both directions.

The script first reproduces the recorded transfer volume, peak memory, stall time, and step latency using the original inputs and policies. It then pins the 32 vocabulary forward/dX panels and seven forward projection weights in the first layer and regenerates the three plans.

The archived memory budget is 8.3 GiB. New runs use a budget derived from device READY measurements by `collect.py`. For intervals missing overlap measurements in the archive, the script uses idle measurements from the same device; this fallback does not apply to new profiles collected with overlap enabled. The archived dispatch wall time was measured separately without transfers.

### 3B, sequence length 4096

The archived single-producer search uses 77 candidates, an 8.3 GiB budget, and a 24 MiB staging buffer. `evaluated.json` records the evaluated indices and metrics for operator-type groups, layer ranges, single additions/removals, and multi-candidate changes.

With the separately archived inputs available, run:

```sh
python -m training_workload.planner.compare_subsets archives/packed_split-aware.json archives/evaluated.json out/reproduction
```

The default run independently checks archived plans and metrics and solves the plans selected for reporting. Add `--verify-all` to solve every combination in the evaluation list.

The output distinguishes the recorded minimum transfer volume, a local minimum under single-candidate changes, and a global minimum over the full candidate space when established. The lower bound uses the memory deficit at vocabulary cross-entropy, accounting for the original SiLU input lifetime and the separate backward inputs required for Add and RoPE outputs.

## Source layout

Paths are relative to `src/training_workload/planner/`.

| File | Description |
| --- | --- |
| `profile.py` | Profile validation, PU placement, transfer rates, pinned storage |
| `transfer.py` | Memory-constrained transfer scheduling |
| `rematerialize.py` | Replay candidate construction and value-version validation |
| `search.py` | Recomputation search and plan selection |
| `__main__.py` | CLI and plan output |
| `validate_archive.py`, `compare_subsets.py` | Archived experiment reproduction |
