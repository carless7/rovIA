"""Run several trainings one after another and stop before a given time.

Usage: python scripts/run_queue.py queue.txt --stop-at 2026-12-24T08:45

Each line of the queue file holds the arguments of one `python -m martia.train`. Lines that start with # are
ignored, and runs that already have a result in results/experiments are skipped. A failed run does not stop the
rest. The file is read again before each run, so lines can be added while the queue is working.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path


def pending(queue: Path, tried: set[str]) -> list[str] | None:
    for line in queue.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        arguments = shlex.split(line)
        name = arguments[arguments.index("--name") + 1]
        if name not in tried and not Path(f"results/experiments/{name}.json").exists():
            return arguments
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("queue", type=Path)
    p.add_argument("--stop-at", required=True)
    args = p.parse_args()
    stop_at = datetime.fromisoformat(args.stop_at)
    tried: set[str] = set()
    logs = Path("logs/queue")
    logs.mkdir(parents=True, exist_ok=True)
    while (arguments := pending(args.queue, tried)) is not None:
        left = stop_at - datetime.now()
        if left < timedelta(minutes=10):
            print("no time left for another run", flush=True)
            break
        name = arguments[arguments.index("--name") + 1]
        tried.add(name)
        print(f"[{datetime.now():%H:%M}] start {name}, {left} left", flush=True)
        command = [sys.executable, "-m", "martia.train", *arguments, "--stop-at", args.stop_at]
        with open(logs / f"{name}.log", "w", encoding="utf-8") as log:
            try:
                # The training stops by itself between epochs; this is the safety net.
                code = subprocess.run(command, stdout=log, stderr=log, timeout=left.total_seconds()).returncode
            except subprocess.TimeoutExpired:
                code = "stopped at the time limit"
        print(f"[{datetime.now():%H:%M}] end {name}: {code}", flush=True)
    print("queue finished", flush=True)


if __name__ == "__main__":
    main()
