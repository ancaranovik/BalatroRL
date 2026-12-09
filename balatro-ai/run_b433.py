"""Run the matched PPO versus PPO + state-only H3/H6 pilot."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
import time

RUNS = Path(__file__).resolve().parent / "runs"
ARMS = {"control": 0.0, "auxiliary": 0.1}
ARM_LABELS = {"control": "Clean PPO", "auxiliary": "PPO + state-only"}
MILESTONES = (0, 51_200, 102_400)
# Two original-size updates exercise delayed labels across rollout boundaries.
SMOKE_MILESTONES = (0, 4096)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def latest_step(path):
    last = None
    try:
        with path.open("rb") as stream:
            for line in stream:
                if line.endswith(b"\n") and line.strip():
                    last = line
    except FileNotFoundError:
        return 0
    # The trainer may be in the middle of writing its next JSONL row.
    return json.loads(last)["global_step"] if last is not None else 0


def progress_snapshot(root, smoke):
    milestones = SMOKE_MILESTONES if smoke else MILESTONES
    return format_progress(root, ARM_LABELS, milestones, "smoke" if smoke else "final")


def format_progress(root, arm_labels, milestones, final_panel):
    total = milestones[-1]
    bars = []
    for arm, label in arm_labels.items():
        step = latest_step(root / arm / "metrics.jsonl")
        width = 12
        filled = min(width, width * step // total)
        bar = "#" * filled + "-" * (width - filled)
        bars.append(f"{label} [{bar}] {step:,}/{total:,} ({step / total:.1%})")
    report = root / f"{final_panel}_{total:09d}.json"
    complete = report.is_file()
    if complete:
        bars.append(f"Complete | {report.name}")
    elif all((root / arm / f"step_{total:09d}.pt").is_file() for arm in arm_labels):
        bars.append("Training complete | awaiting evaluation report")
    else:
        evaluated = [step for step in milestones[1:] if (root / f"development_{step:09d}.json").is_file()]
        if evaluated:
            bars.append(f"Development evaluation complete at {evaluated[-1]:,}")
    return " | ".join(bars), complete


def show_progress(root, *, watch, snapshot=progress_snapshot):
    manifest = root / "pilot.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Pilot has not started at {root}")
    smoke = read(manifest)["smoke"]
    previous = None
    try:
        while True:
            current, complete = snapshot(root, smoke)
            if current != previous:
                print(current, flush=True)
                previous = current
            if not watch or complete:
                break
            time.sleep(10)
    except KeyboardInterrupt:
        print("Progress view closed.", flush=True)


def train(root, arm, seed, milestones):
    import torch
    from evaluate_ppo import load_policy
    from train_b44 import SOURCE, SOURCE_SHA256, make_continuation, sha256, train_milestones

    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("Frozen Clean PPO source changed")
    model, checkpoint = load_policy(SOURCE)
    trainer = make_continuation(model, checkpoint, seed, replace(model.config, horizon_aux=True),
                                horizon_coef=ARMS[arm])
    out = root / arm
    out.mkdir(exist_ok=False)
    write(out / "config.json", {
        "source_sha256": SOURCE_SHA256, "arm": arm, "milestones": milestones,
        "config": asdict(trainer.config), "model_config": asdict(trainer.model_config),
        "parameters": sum(p.numel() for p in trainer.model.parameters()),
        "torch": str(torch.__version__),
    })
    train_milestones(trainer, out, milestones)


def read_metrics(path, step):
    from evaluate_b44 import training_summary

    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            rows.append(row)
            if row["global_step"] >= step:
                break
    if not rows or rows[-1]["global_step"] != step or sum(r["rollout_size"] for r in rows) != step:
        raise ValueError(f"Metrics do not match checkpoint at {step}: {path}")
    stats = training_summary(rows)
    h = [r["horizon"] for r in rows if "horizon" in r]
    total_batches = sum(r["optimizer_batches"] for r in h)
    stats["horizon"] = {k: sum(r[k] for r in h) for k in
                        ("games", "rows", "h3_positive_rows", "h6_positive_rows", "optimizer_batches")}
    total_bce = sum(r["bce"] * r["optimizer_batches"] for r in h if r["bce"] is not None)
    stats["horizon"]["mean_bce"] = total_bce / total_batches if total_batches else None
    return stats


def evaluate_pair(root, panel, step, count):
    from evaluate_b44 import arm_summary, paired_uncertainty
    from evaluate_ppo import evaluate, load_policy
    from policy_decoding import DecodingTrace
    from train_b44 import SOURCE_SHA256, sha256

    seeds = [f"B433_{panel.upper()}_{i:08d}" for i in range(count)]
    report = {"panel": panel, "step": step, "seeds": seeds, "decoding": "greedy", "arms": {}}
    results = {}
    matched_config = None
    for arm, coef in ARMS.items():
        folder = root / arm
        checkpoint_path = folder / f"step_{step:09d}.pt"
        metadata = read(folder / "config.json")
        model, checkpoint = load_policy(checkpoint_path)
        config = checkpoint["config"]
        if (checkpoint["global_step"] != step or config != metadata["config"]
                or checkpoint["model_config"] != metadata["model_config"]
                or not model.config.horizon_aux or config["horizon_coef"] != coef
                or metadata["source_sha256"] != SOURCE_SHA256):
            raise ValueError(f"Unexpected checkpoint: {checkpoint_path}")
        candidate_config = {k: v for k, v in config.items() if k != "horizon_coef"}
        if matched_config is None:
            matched_config = candidate_config
        elif matched_config != candidate_config:
            raise ValueError("Arms have different PPO settings")
        trace = DecodingTrace()
        result = evaluate(arm, seeds, model=model, deterministic=True, information_mode=config["information_mode"],
                          deck=config["deck"], stake=config["stake"], max_steps=config["max_steps"],
                          decoding_trace=trace, track_episode_details=True)
        summary = arm_summary(result, trace)
        results[arm] = result
        report["arms"][arm] = {
            "summary": summary, "metadata": metadata, "checkpoint_sha256": sha256(checkpoint_path),
            "training": read_metrics(folder / "metrics.jsonl", step),
            "games": [{**asdict(game), **details} for game, details in
                      zip(result.episodes, result.episode_details, strict=True)],
        }
        print(f"{panel} {arm}: {summary['wins']}/{count} wins | {summary['mean_blinds']:.3f} blinds/game", flush=True)
    report["paired_auxiliary_vs_control"] = paired_uncertainty(results["control"], results["auxiliary"])
    report["uncertainty_note"] = "Paired game bootstrap within one training seed. Sparse wins can give a degenerate interval."
    path = root / f"{panel}_{step:09d}.json"
    write(path, report)
    print(f"Saved {path}", flush=True)


def run(root, seed, smoke):
    from train_b44 import SOURCE_SHA256, sha256

    confirmation = read(RUNS / "b432_confirmation" / "report.json")
    if (confirmation["provenance"]["smoke"] or not confirmation["gate"]["passed"]
            or confirmation["provenance"]["source_sha256"] != SOURCE_SHA256
            or confirmation["coverage"]["games"] != 512):
        raise ValueError("Expected a passed B4.3.2 confirmation on 512 games")
    root.mkdir(parents=True, exist_ok=False)
    write(root / "pilot.json", {
        "source_sha256": SOURCE_SHA256, "b432_report_sha256": sha256(RUNS / "b432_confirmation" / "report.json"),
        "seed": seed, "smoke": smoke, "arms": ARMS,
    })
    print(f"B4.3.3 runs and logs: {root}", flush=True)
    schedule = [("smoke", SMOKE_MILESTONES[-1], 4)] if smoke else [
        ("development", 51_200, 32), ("final", 102_400, 96),
    ]
    with ExitStack() as files:
        processes = {}
        previous_progress = None
        try:
            for arm in ARMS:
                log = files.enter_context((root / f"{arm}.log").open("x", encoding="utf-8"))
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "--run-dir", str(root),
                           "--seed", str(seed), "--arm", arm]
                if smoke:
                    command.append("--smoke")
                processes[arm] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                print(f"Started {arm} (PID {processes[arm].pid}) | {root / (arm + '.log')}", flush=True)
            while schedule or processes:
                for arm, child in list(processes.items()):
                    code = child.poll()
                    if code:
                        raise RuntimeError(f"{arm} exited with code {code}. See {root / (arm + '.log')}")
                    if code == 0:
                        del processes[arm]
                current_progress, _ = progress_snapshot(root, smoke)
                if current_progress != previous_progress:
                    print(current_progress, flush=True)
                    previous_progress = current_progress
                if schedule:
                    panel, step, count = schedule[0]
                    if all((root / arm / f"step_{step:09d}.pt").is_file() for arm in ARMS):
                        print(f"Evaluating {panel} at {step} steps on {count} paired seeds", flush=True)
                        evaluate_pair(root, panel, step, count)
                        schedule.pop(0)
                    elif not processes:
                        raise RuntimeError(f"No trainers remain and checkpoint {step} is missing")
                if schedule or processes:
                    time.sleep(3)
        finally:
            for child in processes.values():
                if child.poll() is None:
                    child.terminate()
            for child in processes.values():
                child.wait()
    print(progress_snapshot(root, smoke)[0], flush=True)
    print(f"Completed B4.3.3 pilot: {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    mode.add_argument("--status", action="store_true", help="Print progress for an existing run")
    mode.add_argument("--watch", action="store_true", help="Watch an existing run until the final report is saved")
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else (43300 if args.smoke else 43301)
    if seed < 0:
        parser.error("Training seed must be nonnegative")
    root = (args.run_dir or RUNS / ("b433_smoke" if args.smoke else "b433_pilot")).resolve()
    if args.status or args.watch:
        show_progress(root, watch=args.watch)
        return
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.arm:
        train(root, args.arm, seed, SMOKE_MILESTONES if args.smoke else MILESTONES)
    else:
        run(root, seed, args.smoke)


if __name__ == "__main__":
    main()
