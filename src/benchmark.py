"""Measure complete test runs and classifier inference for saved checkpoints."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3, help="test runs per checkpoint (default: 3)")
    parser.add_argument("--checkpoint", type=Path, nargs="+", help="checkpoints to compare (default: all models/*.pth)")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    root = Path(__file__).resolve().parent.parent
    checkpoints = args.checkpoint or sorted((root / "models").glob("*.pth"))
    checkpoints = [path.resolve() for path in checkpoints]
    if not checkpoints:
        parser.error("No checkpoints found in models/")
    for checkpoint in checkpoints:
        if not checkpoint.is_file():
            parser.error(f"Checkpoint does not exist: {checkpoint}")

    results = {checkpoint: [] for checkpoint in checkpoints}
    failures = []
    environment = {**os.environ, "HF_HUB_OFFLINE": "1"}
    print(f"Benchmarking {len(checkpoints)} checkpoints, {args.runs} run(s) each.")
    print(f"{'Run':>3}  {'Model':<39} {'Device':<6} {'Load (s)':>9} "
          f"{'CLIP (s)':>9} {'Score (ms)':>11} {'Total (s)':>10} {'Wall (s)':>9}", flush=True)
    for run in range(1, args.runs + 1):
        # Rotate the order so one checkpoint does not always run first.
        offset = (run - 1) % len(checkpoints)
        order = checkpoints[offset:] + checkpoints[:offset]
        for checkpoint in order:
            start = perf_counter()
            process = subprocess.run(
                [sys.executable, str(root / "src" / "test.py"),
                 "--checkpoint", str(checkpoint), "--timing-json"],
                cwd=root, env=environment, capture_output=True, text=True,
            )
            wall = perf_counter() - start
            timing_lines = [line for line in process.stdout.splitlines() if line.startswith("TIMING_JSON ")]
            if process.returncode or not timing_lines:
                failures.append(checkpoint)
                print(f"Run {run}, {checkpoint.name}: failed", flush=True)
                print(process.stderr.strip() or process.stdout.strip(), flush=True)
                continue
            result = json.loads(timing_lines[-1].removeprefix("TIMING_JSON "))
            result["wall_seconds"] = wall
            results[checkpoint].append(result)
            print(f"{run:3d}  {checkpoint.name:<39} {result['device']:<6} "
                  f"{result['checkpoint_seconds']:9.4f} {result['embedding_seconds']:9.4f} "
                  f"{result['inference_seconds'] * 1000:11.3f} "
                  f"{result['total_seconds']:10.4f} {wall:9.4f}", flush=True)

    print("\nAverage times across successful runs")
    print(f"{'Model':<39} {'Runs':>4} {'Pairs':>5} {'Load (s)':>9} "
          f"{'CLIP (s)':>9} {'Score (ms)':>11} {'Total (s)':>10} {'Wall (s)':>9}")
    for checkpoint, runs in results.items():
        if not runs:
            continue
        print(f"{checkpoint.name:<39} {len(runs):4d} {runs[0]['pairs']:5d} "
              f"{mean(row['checkpoint_seconds'] for row in runs):9.4f} "
              f"{mean(row['embedding_seconds'] for row in runs):9.4f} "
              f"{mean(row['inference_seconds'] for row in runs) * 1000:11.3f} "
              f"{mean(row['total_seconds'] for row in runs):10.4f} "
              f"{mean(row['wall_seconds'] for row in runs):9.4f}")
    print("\nTotal includes checkpoint loading, CLIP preparation and classifier inference.")
    print("Wall includes Python startup, imports and output. Score measures all query-image pairs.")
    print("Runs use locally cached CLIP weights to avoid network delays.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
