"""Train matched Two-Policy GAE and semi-Markov Shop PPO for 1M steps each."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from run_b433 import RUNS, format_progress, read, show_progress, write


ARMS = {"control": False, "shop_credit": True}
LABELS = {"control": "Two-Policy GAE", "shop_credit": "Two-Policy Shop credit"}
MILESTONES = (0, 102_400, 250_000, 500_000, 750_000, 1_000_000)
SMOKE_MILESTONES = (0, 2048, 4096)
PROTOCOL = "b44-shop-credit-v1"


def schedule(smoke):
    if smoke:
        return [("development", 2048, 4), ("smoke", 4096, 4)]
    return [("development", step, 48) for step in MILESTONES[1:]] + [("final", MILESTONES[-1], 192)]


def progress_snapshot(root, smoke):
    return format_progress(root, LABELS, SMOKE_MILESTONES if smoke else MILESTONES, "smoke" if smoke else "final")


def log_through(folder, step):
    rows = []
    path = folder / "metrics.jsonl"
    with path.open(encoding="utf-8") as stream:
        total = 0
        for line in stream:
            row = json.loads(line)
            total += row["rollout_size"]
            if row["global_step"] != total:
                raise ValueError(f"Invalid metrics sequence: {path}")
            rows.append(row)
            if total >= step:
                break
    if not rows or total != step:
        raise ValueError(f"Metrics do not match checkpoint at {step}: {path}")
    return rows


def resume_copy(source, root, plan, *, arms=ARMS):
    previous = read(source / "pilot.json")
    if any(previous.get(k) != v for k, v in plan.items()):
        raise ValueError("Previous run settings differ. Use the original seed, threads and mode.")
    shared = [step for step in plan["milestones"]
              if all((source / arm / f"step_{step:09d}.pt").is_file() for arm in arms)]
    if not shared:
        raise ValueError("Previous run has no shared checkpoint")
    resume_step = shared[-1]
    if resume_step == 0:
        return resume_step
    for arm in arms:
        previous_arm, new_arm = source / arm, root / arm
        rows = log_through(previous_arm, resume_step)
        new_arm.mkdir(exist_ok=False)
        shutil.copy2(previous_arm / "config.json", new_arm / "config.json")
        for step in shared:
            name = f"step_{step:09d}.pt"
            shutil.copy2(previous_arm / name, new_arm / name)
        with (new_arm / "metrics.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    return resume_step


def train(root, arm, threads):
    import torch
    from evaluate_ppo import load_policy
    from ppo_trainer import PPOTrainer
    from train_b44 import SOURCE, SOURCE_SHA256, make_continuation, sha256, train_milestones

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    run = read(root / "pilot.json")
    out = root / arm
    step = run["resume_step"]
    if run["source_sha256"] != SOURCE_SHA256 or sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("Frozen Clean PPO source hash mismatch")
    if step:
        trainer = PPOTrainer.load(out / f"step_{step:09d}.pt")
        metadata = read(out / "config.json")
        if (metadata["source_sha256"] != SOURCE_SHA256 or metadata["arm"] != arm
                or trainer.global_step != step or trainer.config.seed != run["seed"]
                or trainer.config.semi_markov_shop_credit != ARMS[arm]
                or asdict(trainer.config) != metadata["config"]
                or asdict(trainer.model_config) != metadata["model_config"]):
            raise ValueError(f"Incompatible resumed checkpoint: {out}")
        resume_row = log_through(out, step)[-1]
    else:
        model, checkpoint = load_policy(SOURCE)
        trainer = make_continuation(model, checkpoint, run["seed"], replace(model.config, policy_routing="phase"),
                                    semi_markov_shop_credit=ARMS[arm])
        out.mkdir(exist_ok=False)
        write(out / "config.json", {
            "source_sha256": SOURCE_SHA256, "arm": arm,
            "config": asdict(trainer.config), "model_config": asdict(trainer.model_config),
            "parameters": sum(p.numel() for p in trainer.model.parameters()),
            "trainable_parameters": trainer.trainable_parameter_count, "torch": str(torch.__version__),
        })
        resume_row = None
    train_milestones(trainer, out, run["milestones"], resume_row=resume_row)


def evaluate_pair(root, panel, step):
    import torch
    from evaluate_b44 import arm_summary, paired_uncertainty, training_summary
    from evaluate_ppo import evaluate, load_policy
    from policy_decoding import DecodingTrace
    from train_b44 import sha256

    run = read(root / "pilot.json")
    count = {(name, s): n for name, s, n in schedule(run["smoke"])}[panel, step]
    torch.set_num_threads(run["threads"])
    torch.set_num_interop_threads(1)
    panel_name = f"SMOKE_{panel.upper()}" if run["smoke"] else panel.upper()
    seeds = [f"B44C_{panel_name}_{i:08d}" for i in range(count)]
    report = {"pilot": run, "panel": panel, "step": step, "seeds": seeds, "decoding": "greedy", "arms": {}}
    results = {}
    matched = None
    for arm, variant in ARMS.items():
        folder = root / arm
        path = folder / f"step_{step:09d}.pt"
        metadata = read(folder / "config.json")
        model, checkpoint = load_policy(path)
        config = checkpoint["config"]
        if (checkpoint["global_step"] != step or config != metadata["config"]
                or config["seed"] != run["seed"] or config["semi_markov_shop_credit"] != variant
                or checkpoint["model_config"] != metadata["model_config"] or model.config.policy_routing != "phase"
                or metadata["source_sha256"] != run["source_sha256"]):
            raise ValueError(f"Unexpected checkpoint: {path}")
        common = ({k: v for k, v in config.items() if k != "semi_markov_shop_credit"}, checkpoint["model_config"])
        if matched is not None and common != matched:
            raise ValueError("Training arms differ beyond Shop credit")
        matched = common
        trace = DecodingTrace()
        result = evaluate(arm, seeds, model=model, deterministic=True, information_mode=config["information_mode"],
                          deck=config["deck"], stake=config["stake"], max_steps=config["max_steps"],
                          decoding_trace=trace, track_episode_details=True)
        results[arm] = result
        summary = arm_summary(result, trace)
        rows = log_through(folder, step)
        training = training_summary(rows)
        credit = Counter()
        for row in rows:
            credit.update(row.get("semi_markov_shop", {}))
        if variant:
            n = sum(credit[k] for k in ("next_shop", "termination", "timeout", "rollout_boundary"))
            if n != training["branches"]["shop"]["samples"]:
                raise ValueError("Shop interval counts disagree with routed samples")
            training["semi_markov_shop"] = {**credit, "mean_elapsed_steps": credit["elapsed_steps_sum"] / n if n else None}
        report["arms"][arm] = {"summary": summary, "training": training, "metadata": metadata,
                               "checkpoint_sha256": sha256(path),
                               "games": [{**asdict(game), **details} for game, details in
                                         zip(result.episodes, result.episode_details, strict=True)]}
        print(f"{arm}: {summary['wins']}/{count} wins | {summary['mean_blinds']:.3f} blinds/game", flush=True)
    report["paired_shop_credit_vs_control"] = paired_uncertainty(results["control"], results["shop_credit"])
    report["uncertainty_note"] = "Paired game bootstrap within one training seed. Sparse wins can give a degenerate interval."
    write(root / f"{panel}_{step:09d}.json", report)


def run(root, seed, threads, smoke, resume_from):
    from train_b44 import SOURCE, SOURCE_SHA256, sha256

    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("Frozen Clean PPO source hash mismatch")
    milestones = SMOKE_MILESTONES if smoke else MILESTONES
    plan = {"protocol": PROTOCOL, "seed": seed, "threads": threads, "smoke": smoke, "source_sha256": SOURCE_SHA256,
            "arms": ARMS, "milestones": list(milestones)}
    root.mkdir(parents=True, exist_ok=False)
    resume_step = resume_copy(resume_from, root, plan) if resume_from is not None else 0
    write(root / "pilot.json", {**plan, "resume_step": resume_step, "resume_from": str(resume_from) if resume_from else None})
    launch_pair(root, threads=threads, smoke=smoke, arms=ARMS, pending=schedule(smoke),
                snapshot=progress_snapshot, script=Path(__file__))


def launch_pair(root, *, threads, smoke, arms, pending, snapshot, script):
    jobs = {}
    print(f"Runs and logs: {root}", flush=True)
    with ExitStack() as files:
        def start(name, options):
            log = files.enter_context((root / f"{name}.log").open("x", encoding="utf-8"))
            command = [sys.executable, "-u", str(script.resolve()), "--run-dir", str(root), *options]
            process_group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {
                "start_new_session": True,
            }
            jobs[name] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, **process_group)
            print(f"Started {name} | {root / (name + '.log')}", flush=True)

        previous = None
        last_progress = time.monotonic()
        try:
            for arm in arms:
                start(arm, ["--arm", arm, "--threads", str(threads)])
            print("Progress counts completed PPO updates. It stays at 0 during setup and the first update.", flush=True)
            while pending or jobs:
                for name, process in list(jobs.items()):
                    code = process.poll()
                    if code:
                        raise RuntimeError(f"{name} exited with code {code}. See {root / (name + '.log')}")
                    if code == 0:
                        print(f"Completed {name}", flush=True)
                        del jobs[name]
                current, _ = snapshot(root, smoke)
                now = time.monotonic()
                if current != previous:
                    print(current, flush=True)
                    previous = current
                    last_progress = now
                elif jobs and now - last_progress >= 30:
                    print(f"{current} | workers active", flush=True)
                    last_progress = now
                if pending and all(name in arms for name in jobs):
                    panel, step, _ = pending[0]
                    if all((root / arm / f"step_{step:09d}.pt").is_file() for arm in arms):
                        start(f"{panel}_{step:09d}", ["--panel", panel, "--step", str(step)])
                        pending.pop(0)
                    elif not jobs:
                        raise RuntimeError(f"No trainers remain and checkpoint {step} is missing")
                if pending or jobs:
                    time.sleep(3)
        except KeyboardInterrupt:
            print(f"Interrupted. Saved checkpoints and logs are preserved in {root}", flush=True)
            raise SystemExit(130) from None
        finally:
            for process in jobs.values():
                if process.poll() is None:
                    process.terminate()
            for process in jobs.values():
                process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume-from", type=Path, help="Copy the most recent common checkpoint into a new run")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    mode.add_argument("--panel", choices=("development", "final", "smoke"), help=argparse.SUPPRESS)
    mode.add_argument("--watch", action="store_true", help="Follow an existing run until the final report is saved")
    mode.add_argument("--status", action="store_true", help="Print progress for an existing run")
    parser.add_argument("--step", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else (44100 if args.smoke else 44101)
    if seed < 0 or args.threads < 1:
        parser.error("Need a nonnegative seed and positive threads")
    root = (args.run_dir or RUNS / ("b44_credit_smoke" if args.smoke else "b44_shop_credit_1m")).resolve()
    if args.watch or args.status:
        show_progress(root, watch=args.watch, snapshot=progress_snapshot)
    elif args.arm:
        train(root, args.arm, args.threads)
    elif args.panel:
        evaluate_pair(root, args.panel, args.step)
    else:
        run(root, seed, args.threads, args.smoke, args.resume_from.resolve() if args.resume_from else None)


if __name__ == "__main__":
    main()
