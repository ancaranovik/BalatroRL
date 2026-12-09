"""Run the independent B4.4 arms and their predeclared evaluations."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
import time

from evaluate_b44 import PANELS
from train_b44 import ARMS, RUNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUNS / "b44_pilot")
    parser.add_argument("--seed", type=int, default=44001)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1 or args.seed < 0:
        parser.error("Need positive threads and a nonnegative seed")
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    folder = Path(__file__).resolve().parent
    common = ["--run-dir", str(root), "--threads", str(args.threads)]
    pending = [(panel, step) for panel in ("development", "final") for step in PANELS[panel][1]]
    with ExitStack() as files:
        processes = {}

        def launch(name, script, options):
            log = files.enter_context((root / f"{name}.log").open("x", encoding="utf-8"))
            processes[name] = subprocess.Popen(
                [sys.executable, "-u", str(folder / script), *common, *options],
                cwd=folder, stdout=log, stderr=subprocess.STDOUT,
            )
            print(f"Started {name} (PID {processes[name].pid})", flush=True)

        try:
            for arm in ARMS:
                launch(arm, "train_b44.py", ["--arm", arm, "--seed", str(args.seed)])
            while pending or processes:
                for name, child in list(processes.items()):
                    code = child.poll()
                    if code is not None:
                        if code:
                            raise RuntimeError(f"{name} exited with code {code}. See {root / (name + '.log')}")
                        print(f"Completed {name}", flush=True)
                        del processes[name]
                if pending:
                    panel, step = pending[0]
                    ready = all((root / arm / f"step_{step:09d}.pt").is_file() for arm in ARMS)
                    if ready:
                        launch(f"{panel}_{step}", "evaluate_b44.py", ["--panel", panel, "--step", str(step)])
                        pending.pop(0)
                    elif not any(arm in processes for arm in ARMS):
                        raise RuntimeError(f"No trainers remain and checkpoint {step} is missing")
                if pending or processes:
                    time.sleep(5)
        finally:
            for child in processes.values():
                if child.poll() is None:
                    child.terminate()
            for child in processes.values():
                child.wait()
    print(f"Completed B4.4 pilot: {root}", flush=True)


if __name__ == "__main__":
    main()
