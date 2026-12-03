#!/usr/bin/env python3
import argparse
from decimal import Decimal, InvalidOperation
from math import isfinite
from pathlib import Path
import shlex
import subprocess


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
RUNS_PER_GROUP = 3


def positive_decimal(text):
    try:
        value = Decimal(text)
        as_float = float(value)
    except (InvalidOperation, ValueError):
        raise argparse.ArgumentTypeError(f"Expected a positive number, got {text!r}.") from None
    if not isfinite(as_float) or as_float <= 0:
        raise argparse.ArgumentTypeError(f"Expected a positive finite number, got {text!r}.")
    return value


def gamma_range(start, stop, step):
    count = int((stop - start) // step) + 1
    return [start + index * step for index in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=positive_decimal, help="First gamma (default: 0.01).")
    parser.add_argument("--stop", type=positive_decimal, help="Upper gamma bound (default: 0.25).")
    parser.add_argument("--step", type=positive_decimal, help="Gamma increment (default: 0.02).")
    parser.add_argument("--gammas", nargs="+", type=positive_decimal, help="Explicit list of gamma values.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--steps", type=int, help="Integration steps per run (default: CUDA 10000, CPU 0).")
    parser.add_argument("--max-parallel-groups", type=int, default=4, help="Concurrent array groups (default: 4).")
    parser.add_argument("--time", help="Slurm wall time per group.")
    parser.add_argument("--partition", help="Override the Slurm partition.")
    parser.add_argument("--nodelist", help="Override the Slurm node request.")
    parser.add_argument("--dry-run", action="store_true", help="Print the sbatch command without submitting.")
    args = parser.parse_args()

    if args.max_parallel_groups < 1:
        parser.error("--max-parallel-groups must be at least 1.")
    if args.steps is not None and args.steps < 0:
        parser.error("--steps must be nonnegative.")

    if args.gammas is None:
        start = args.start if args.start is not None else Decimal("0.01")
        stop = args.stop if args.stop is not None else Decimal("0.25")
        step = args.step if args.step is not None else Decimal("0.02")
        if stop < start:
            parser.error("--stop must be at least --start.")
        gammas = gamma_range(start, stop, step)
    else:
        if any(value is not None for value in (args.start, args.stop, args.step)):
            parser.error("Use --gammas on its own or specify a range with --start, --stop, and --step.")
        gammas = args.gammas

    last_group = (len(gammas) - 1) // RUNS_PER_GROUP
    command = ["sbatch", f"--array=0-{last_group}%{args.max_parallel_groups}"]
    for option in ("time", "partition", "nodelist"):
        value = getattr(args, option)
        if value is not None:
            command.append(f"--{option}={value}")

    if args.device == "cuda":
        steps = args.steps if args.steps is not None else 10000
        command.extend((str(SCRIPT_DIR / "gamma-sweep.sh"), "cuda", str(steps)))
    else:
        steps = args.steps if args.steps is not None else 0
        command.extend((str(SCRIPT_DIR / "gamma-sweep-cpu.sh"), str(steps)))
    command.extend(format(gamma, "f") for gamma in gammas)

    if args.dry_run:
        print(shlex.join(command))
        return 0

    try:
        return subprocess.run(command, cwd=REPO_ROOT).returncode
    except FileNotFoundError:
        parser.exit(127, "sbatch was not found. Run this command on the Slurm server.\n")


if __name__ == "__main__":
    raise SystemExit(main())
