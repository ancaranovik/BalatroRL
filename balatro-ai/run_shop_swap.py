"""Run the matched public-only PPO pilot for compound Joker swaps."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path

from run_b433 import RUNS, format_progress, read, show_progress, write
from run_b44_credit import launch_pair, log_through, resume_copy
from run_shop_replacement import SOURCE, SOURCE_SHA256, sum_replacements, verify_policy


ARMS = {"control": "phase", "swap": "phase-swap"}
LABELS = {"control": "Shop Credit", "swap": "Shop Credit + compound swap"}
PROTOCOL = "shop-compound-swap-v1"
MILESTONES = (0, 51_200, 102_400)
SMOKE_MILESTONES = (0, 4_096)


def schedule(smoke):
    if smoke:
        return [("smoke", SMOKE_MILESTONES[-1], 8)]
    return [("development", MILESTONES[1], 48), ("final", MILESTONES[-1], 192)]


def progress(root, smoke):
    milestones = SMOKE_MILESTONES if smoke else MILESTONES
    return format_progress(root, LABELS, milestones, "smoke" if smoke else "final")


def validate_source():
    from train_b44 import sha256

    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("Frozen Shop Credit source changed")


def train(root, arm, threads):
    import torch
    from evaluate_ppo import load_policy
    from ppo_trainer import PPOTrainer
    from train_b44 import make_continuation, train_milestones

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    run = read(root / "pilot.json")
    validate_source()
    out = root / arm
    step = run["resume_step"]
    if step:
        trainer = PPOTrainer.load(out / f"step_{step:09d}.pt")
        metadata = read(out / "config.json")
        if (trainer.global_step != step or trainer.config.seed != run["seed"]
                or metadata["source_sha256"] != SOURCE_SHA256 or metadata["arm"] != arm
                or asdict(trainer.config) != metadata["config"]
                or asdict(trainer.model_config) != metadata["model_config"]
                or trainer.model_config.policy_routing != ARMS[arm]):
            raise ValueError(f"Incompatible resumed checkpoint: {out}")
        resume_row = log_through(out, step)[-1]
    else:
        model, checkpoint = load_policy(SOURCE)
        verify_policy(model.config, checkpoint["config"])
        model_config = replace(model.config, policy_routing=ARMS[arm])
        trainer = make_continuation(model, checkpoint, run["seed"], model_config,
                                    semi_markov_shop_credit=True, replacement_epsilons=(0., 0.))
        out.mkdir(exist_ok=False)
        write(out / "config.json", {
            "arm": arm, "source_sha256": SOURCE_SHA256, "config": asdict(trainer.config),
            "model_config": asdict(trainer.model_config), "parameters": trainer.trainable_parameter_count,
            "torch": str(torch.__version__),
        })
        resume_row = None
    train_milestones(trainer, out, run["milestones"], resume_row=resume_row)


def swap_summary(rows):
    stages = defaultdict(Counter)
    for row in rows:
        for ante, counts in row.get("compound_shop_swaps_by_ante", {}).items():
            stages[ante].update(counts)
    if any(r["chosen"] != r["completed"] for r in stages.values()):
        raise ValueError("A compound sale did not complete its committed buy")
    return {ante: dict(counts) for ante, counts in sorted(stages.items())}


def evaluate_pair(root, panel, step):
    import torch
    from evaluate_b44 import arm_summary, paired_uncertainty, training_summary
    from evaluate_ppo import evaluate, load_policy
    from policy_decoding import DecodingTrace
    from train_b44 import sha256

    run = read(root / "pilot.json")
    count = {(p, s): n for p, s, n in schedule(run["smoke"])}[panel, step]
    torch.set_num_threads(run["threads"])
    torch.set_num_interop_threads(1)
    seeds = [f"COMPSWAP_{panel.upper()}_{i:08d}" for i in range(count)]
    report = {"pilot": run, "panel": panel, "step": step, "seeds": seeds, "decoding": "greedy", "arms": {}}
    results = {}
    matched = None
    for arm, routing in ARMS.items():
        out = root / arm
        path = out / f"step_{step:09d}.pt"
        metadata = read(out / "config.json")
        model, checkpoint = load_policy(path)
        config = checkpoint["config"]
        if (checkpoint["global_step"] != step or config != metadata["config"] or config["seed"] != run["seed"]
                or checkpoint["model_config"] != metadata["model_config"] or model.config.policy_routing != routing
                or metadata["source_sha256"] != SOURCE_SHA256):
            raise ValueError(f"Unexpected checkpoint: {path}")
        common = (config, replace(model.config, policy_routing="phase"))
        if matched is not None and common != matched:
            raise ValueError("Pilot arms differ beyond the compound swap model")
        matched = common
        trace = DecodingTrace()
        result = evaluate(arm, seeds, model=model, deterministic=True, information_mode=config["information_mode"],
                          deck=config["deck"], stake=config["stake"], max_steps=config["max_steps"],
                          decoding_trace=trace, track_episode_details=True, track_shop_replacement=True)
        summary = arm_summary(result, trace)
        summary["shop_replacement"] = sum_replacements(row["shop_replacement"] for row in result.episode_details)
        summary["compound_shop_swaps_by_ante"] = swap_summary(result.episode_details)
        rows = log_through(out, step)
        training = training_summary(rows)
        training["compound_shop_swaps_by_ante"] = swap_summary(rows)
        results[arm] = result
        report["arms"][arm] = {"summary": summary, "training": training, "metadata": metadata,
                               "checkpoint_sha256": sha256(path),
                               "games": [{**asdict(g), **d} for g, d in zip(result.episodes, result.episode_details, strict=True)]}
        swaps = sum(r["completed"] for r in summary["compound_shop_swaps_by_ante"].values())
        print(f"{arm}: {summary['by_ante'][6]['reached']}/{count} reach Ante 6 | {swaps} compound swaps", flush=True)
    report["paired_swap_vs_control"] = paired_uncertainty(results["control"], results["swap"])
    write(root / f"{panel}_{step:09d}.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume-from", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    mode.add_argument("--panel", choices=("development", "final", "smoke"), help=argparse.SUPPRESS)
    mode.add_argument("--watch", action="store_true", help="Follow an existing pilot")
    mode.add_argument("--status", action="store_true", help="Print one progress snapshot")
    parser.add_argument("--step", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else (46000 if args.smoke else 46001)
    if seed < 0 or args.threads < 1:
        parser.error("Need a nonnegative seed and positive threads")
    root = (args.run_dir or RUNS / ("shop_swap_smoke" if args.smoke else "shop_swap_100k")).resolve()
    if args.watch or args.status:
        show_progress(root, watch=args.watch, snapshot=progress)
    elif args.arm:
        train(root, args.arm, args.threads)
    elif args.panel:
        evaluate_pair(root, args.panel, args.step)
    else:
        validate_source()
        milestones = SMOKE_MILESTONES if args.smoke else MILESTONES
        plan = {"protocol": PROTOCOL, "seed": seed, "threads": args.threads, "smoke": args.smoke, "arms": ARMS,
                "milestones": list(milestones), "source_sha256": SOURCE_SHA256}
        root.mkdir(parents=True, exist_ok=False)
        step = resume_copy(args.resume_from.resolve(), root, plan, arms=ARMS) if args.resume_from else 0
        write(root / "pilot.json", {**plan, "resume_step": step,
                                    "resume_from": str(args.resume_from.resolve()) if args.resume_from else None})
        launch_pair(root, threads=args.threads, smoke=args.smoke, arms=ARMS, pending=schedule(args.smoke),
                    snapshot=progress, script=Path(__file__))


if __name__ == "__main__":
    main()
