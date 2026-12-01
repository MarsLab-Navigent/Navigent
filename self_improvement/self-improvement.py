#!/usr/bin/env python3
"""Run the complete offline self-improvement process."""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from engine import run
from task_builder import build_train_tasks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "output")
    args = parser.parse_args(argv)

    output = args.output if args.output.is_absolute() else HERE / args.output
    output.mkdir(parents=True, exist_ok=True)
    task_file = output / "train_tasks.json"
    try:
        build_train_tasks(args.dataset, task_file)
        selected = run(output, task_file, args.dataset)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Selected version: {selected}")
    print(f"Output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
