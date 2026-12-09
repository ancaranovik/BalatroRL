"""Run a matched 500k-step Shop credit pilot with Joker replacement exploration."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from run_b433 import RUNS, format_progress, read, show_progress, write
from run_b44_credit import launch_pair, log_through, resume_copy


ARMS = {"control": [0.0, 0.0], "replacement": [0.08, 0.25]}
LABELS = {"control": "Shop credit", "replacement": "Shop credit + Joker replacement exploration"}
MILESTONES = (0, 102_400, 250_000, 500_000)
SMOKE_MILESTONES = (0, 2048, 4096)
SOURCE = RUNS / "b44_shop_credit_1m" / "shop_credit" / "step_001000000.pt"
SOURCE_SHA256 = "7914297ea859444284b28b8bcf2477d74087509914de35534d7efffae1412248"
PROTOCOL = "shop-replacement-exploration-v1"
RATE_KEYS = ("replacement_sell_epsilon", "replacement_buy_epsilon")


def schedule(smoke):
    if smoke:
        return [("smoke", SMOKE_MILESTONES[-1], 4)]
    return [("development", s, 48) for s in MILESTONES[1:]] + [("final", MILESTONES[-1], 192)]


def progress_snapshot(root, smoke):
    return format_progress(root, LABELS, SMOKE_MILESTONES if smoke else MILESTONES, "smoke" if smoke else "final")


def verify_policy(model_config, config):
    if (model_config.policy_routing != "phase" or model_config.joker_rules or model_config.horizon_aux
            or config["information_mode"] != "public-v2" or config["counterfactual_coef"]
            or config["investment_only"] or not config["semi_markov_shop_credit"]):
        raise ValueError("Expected the clean Shop credit architecture and training setup")


def train(root, arm, threads):
    import torch
    from evaluate_ppo import load_policy
    from ppo_trainer import PPOTrainer
    from train_b44 import make_continuation, sha256, train_milestones

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    run = read(root / "pilot.json")
    if run["source_sha256"] != SOURCE_SHA256 or sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("Frozen Shop credit source changed")
    step, out = run["resume_step"], root / arm
    resume_row = None
    if step:
        trainer = PPOTrainer.load(out / f"step_{step:09d}.pt")
        metadata = read(out / "config.json")
        config = asdict(trainer.config)
        if (metadata["source_sha256"] != SOURCE_SHA256 or metadata["arm"] != arm
                or trainer.global_step != step or config["seed"] != run["seed"]
                or config != metadata["config"] or asdict(trainer.model_config) != metadata["model_config"]
                or [config[k] for k in RATE_KEYS] != ARMS[arm] or not config["track_shop_replacement"]):
            raise ValueError(f"Incompatible resumed checkpoint: {out}")
        verify_policy(trainer.model_config, config)
        resume_row = log_through(out, step)[-1]
    else:
        model, cp = load_policy(SOURCE)
        verify_policy(model.config, cp["config"])
        if cp["global_step"] != 1_000_000:
            raise ValueError("Unexpected source step")
        trainer = make_continuation(model, cp, run["seed"], model.config, semi_markov_shop_credit=True,
                                    replacement_epsilons=ARMS[arm])
        out.mkdir(exist_ok=False)
        write(out / "config.json", {
            "arm": arm, "source_sha256": SOURCE_SHA256, "config": asdict(trainer.config),
            "model_config": asdict(trainer.model_config), "parameters": trainer.trainable_parameter_count,
            "torch": str(torch.__version__),
        })
    train_milestones(trainer, out, run["milestones"], resume_row=resume_row)


def sum_replacements(records):
    from shop_replacement import replacement_report

    counts, pairs = Counter(), Counter()
    for record in records:
        counts.update({k: v for k, v in record.items() if k != "pairs"})
        for pair in record["pairs"]:
            pairs[(pair["sell"], pair["buy"])] += pair["count"]
    if counts["replacements"] != sum(pairs.values()):
        raise ValueError("Replacement counts disagree with observed pairs")
    return replacement_report(counts, pairs)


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
    seeds = [f"JOKERSWAP_{panel.upper()}_{i:08d}" for i in range(count)]
    report = {"pilot": run, "panel": panel, "step": step, "seeds": seeds, "decoding": "greedy",
              "replacement_exploration_at_evaluation": False, "arms": {}}
    results, matched = {}, None
    for arm, rates in ARMS.items():
        folder = root / arm
        path = folder / f"step_{step:09d}.pt"
        metadata = read(folder / "config.json")
        model, cp = load_policy(path)
        config = cp["config"]
        verify_policy(model.config, config)
        if (cp["global_step"] != step or config != metadata["config"] or config["seed"] != run["seed"]
                or cp["model_config"] != metadata["model_config"] or metadata["source_sha256"] != SOURCE_SHA256
                or not config["track_shop_replacement"] or [config[k] for k in RATE_KEYS] != rates):
            raise ValueError(f"Unexpected checkpoint: {path}")
        common = ({k: v for k, v in config.items() if k not in RATE_KEYS}, cp["model_config"])
        if matched is not None and common != matched:
            raise ValueError("Training arms differ beyond replacement exploration")
        matched = common
        trace = DecodingTrace()
        result = evaluate(arm, seeds, model=model, deterministic=True, information_mode=config["information_mode"],
                          deck=config["deck"], stake=config["stake"], max_steps=config["max_steps"],
                          decoding_trace=trace, track_episode_details=True, track_shop_replacement=True)
        summary = arm_summary(result, trace)
        summary["shop_replacement"] = sum_replacements(row["shop_replacement"] for row in result.episode_details)
        rows = log_through(folder, step)
        training = training_summary(rows)
        training["shop_replacement"] = sum_replacements(row["shop_replacement"] for row in rows)
        results[arm] = result
        report["arms"][arm] = {"summary": summary, "training": training, "metadata": metadata,
                               "checkpoint_sha256": sha256(path),
                               "games": [{**asdict(g), **detail} for g, detail in
                                         zip(result.episodes, result.episode_details, strict=True)]}
        print(f"{arm}: {summary['wins']}/{count} wins | {summary['mean_blinds']:.3f} blinds/game | "
              f"{summary['shop_replacement']['replacements']} replacements", flush=True)
    report["paired_replacement_vs_control"] = paired_uncertainty(results["control"], results["replacement"])
    write(root / f"{panel}_{step:09d}.json", report)


def run(root, seed, threads, smoke, resume_from):
    from train_b44 import sha256

    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("Frozen Shop credit source changed")
    milestones = SMOKE_MILESTONES if smoke else MILESTONES
    plan = {"protocol": PROTOCOL, "seed": seed, "threads": threads, "smoke": smoke, "arms": ARMS,
            "milestones": list(milestones), "source_sha256": SOURCE_SHA256}
    root.mkdir(parents=True, exist_ok=False)
    step = resume_copy(resume_from, root, plan, arms=ARMS) if resume_from is not None else 0
    write(root / "pilot.json", {**plan, "resume_step": step, "resume_from": str(resume_from) if resume_from else None})
    launch_pair(root, threads=threads, smoke=smoke, arms=ARMS, pending=schedule(smoke),
                snapshot=progress_snapshot, script=Path(__file__))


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
    mode.add_argument("--watch", action="store_true", help="Follow an existing run")
    mode.add_argument("--status", action="store_true", help="Show a single progress snapshot")
    parser.add_argument("--step", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else (45000 if args.smoke else 45001)
    if seed < 0 or args.threads < 1:
        parser.error("Need a nonnegative seed and positive threads")
    root = (args.run_dir or RUNS / ("shop_replacement_smoke" if args.smoke else "shop_replacement_500k")).resolve()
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
