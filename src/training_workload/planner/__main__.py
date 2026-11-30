import argparse
import json
from pathlib import Path
from .profile import benchmark_problem
from .search import search


def save(result, directory):
    directory.mkdir(parents=True, exist_ok=True)
    summary = dict(result)
    for case in ("transfer_only", "minimum_transfer", "fastest"):
        row = result[case]
        (directory / (case + ".json")).write_text(json.dumps(row, separators=(",", ":")), encoding="utf-8")
        summary[case] = {k: v for k, v in row.items() if k not in ("operators", "transfers")}
    (directory / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description='Plan from the benchmark collector output, writing host predictions and schedules.')
    cli.add_argument("--max-plans", type=int, help="Optional limit including the baseline; report coverage")
    emit_mode = cli.add_mutually_exclusive_group()
    emit_mode.add_argument("--plan-only", action="store_true", help="Write the schedules without building the Android executable")
    emit_mode.add_argument("--runtime-template", type=Path, help="Unbound Android arm64 runtime from runtime.build")
    cli.add_argument("--runtime-plan", choices=("fastest","minimum_transfer","transfer_only"), default="fastest")
    for key in ("graph", "profile", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    graph, profile = json.loads(args.graph.read_bytes()), json.loads(args.profile.read_bytes())
    work, rates, budget, staging, fixed = benchmark_problem(graph, profile)
    result = search(work, rates, budget, staging, fixed=fixed, max_plans=args.max_plans)
    result["with_overlap"] = profile["with_overlap"]
    save(result, args.output)
    if not args.plan_only:
        from training_workload.runtime.build import emit
        print(emit(graph, profile, work, result[args.runtime_plan], staging, fixed,
                   args.output, args.runtime_template))


if __name__ == "__main__":
    main()
