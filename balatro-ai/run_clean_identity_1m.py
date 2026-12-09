"""Continue Clean PPO and Clean Identity in parallel for 1M steps each."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from run_b433 import RUNS, format_progress, read, show_progress, write
from run_b44_credit import MILESTONES, SMOKE_MILESTONES, launch_pair, log_through, resume_copy, schedule


ARMS = {"baseline": "Clean PPO", "identity": "Clean Identity"}
SOURCE_STEP = 2_000_000
SOURCES = {
    "baseline": (RUNS / "clean_pair_2m/baseline/step_002000000.pt",
                 "1358f2242e2dc010f04b870b8cc8d15e899b76182c4924afc8deb1d2cb6462fd"),
    "identity": (RUNS / "clean_pair_2m/identity/step_002000000.pt",
                 "37f5099c7a4667defae53bace78f06bb166cf64b17d4d76cf5c13b3c7183d9ad"),
    "shop_credit_reference": (RUNS / "b44_shop_credit_1m/shop_credit/step_001000000.pt",
                              "7914297ea859444284b28b8bcf2477d74087509914de35534d7efffae1412248"),
}
PROTOCOL = "clean-identity-continuation-v1"


def progress_snapshot(root, smoke):
    return format_progress(root, ARMS, SMOKE_MILESTONES if smoke else MILESTONES, "smoke" if smoke else "final")


def verify_model(model_config, config, arm):
    if (config["information_mode"] != "public-v2" or config["counterfactual_coef"]
            or config["investment_only"] or config.get("horizon_coef") or model_config.horizon_aux):
        raise ValueError(f"Unexpected PPO settings: {arm}")
    if arm == "shop_credit_reference":
        if (model_config.policy_routing != "phase" or model_config.joker_rules
                or not config.get("semi_markov_shop_credit")):
            raise ValueError("Invalid frozen Shop credit reference")
        return
    identity = arm == "identity"
    if (model_config.policy_routing != "shared" or model_config.joker_rules != identity
            or model_config.joker_rule_mode != ("v2-identity" if identity else "v1")
            or config.get("semi_markov_shop_credit")):
        raise ValueError(f"Invalid clean checkpoint: {arm}")


def train(root, arm, threads):
    import torch
    from evaluate_ppo import load_policy
    from ppo_trainer import PPOTrainer
    from train_b44 import make_continuation, sha256, train_milestones

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    run = read(root / "pilot.json")
    out, step = root / arm, run["resume_step"]
    source_path, source_hash = SOURCES[arm]
    if run["sources"][arm] != source_hash or sha256(source_path) != source_hash:
        raise ValueError(f"Frozen checkpoint hash mismatch: {source_path}")
    if step:
        trainer = PPOTrainer.load(out / f"step_{step:09d}.pt")
        metadata = read(out / "config.json")
        if (metadata["source_sha256"] != source_hash or metadata["arm"] != arm
                or trainer.global_step != step or trainer.config.seed != run["seed"]
                or asdict(trainer.config) != metadata["config"]
                or asdict(trainer.model_config) != metadata["model_config"]):
            raise ValueError(f"Incompatible resumed checkpoint: {out}")
        verify_model(trainer.model_config, asdict(trainer.config), arm)
        resume_row = log_through(out, step)[-1]
    else:
        model, checkpoint = load_policy(source_path)
        verify_model(model.config, checkpoint["config"], arm)
        if checkpoint["global_step"] != SOURCE_STEP:
            raise ValueError(f"Expected the 2M clean checkpoint: {source_path}")
        trainer = make_continuation(model, checkpoint, run["seed"], model.config)
        out.mkdir(exist_ok=False)
        write(out / "config.json", {
            "arm": arm, "source_sha256": source_hash, "source_step": SOURCE_STEP,
            "config": asdict(trainer.config), "model_config": asdict(trainer.model_config),
            "parameters": sum(p.numel() for p in trainer.model.parameters()),
            "trainable_parameters": trainer.trainable_parameter_count, "torch": str(torch.__version__),
        })
        resume_row = None
    train_milestones(trainer, out, run["milestones"], resume_row=resume_row)


def evaluate_pair(root, panel, step):
    import torch
    from jackdaw.env.action_space import FREE_ACTION_TYPES
    from evaluate_b44 import arm_summary, paired_uncertainty, training_summary
    from evaluate_ppo import evaluate, load_policy
    from policy_decoding import DecodingTrace
    from train_b44 import sha256

    run = read(root / "pilot.json")
    count = {(name, s): n for name, s, n in schedule(run["smoke"])}[panel, step]
    torch.set_num_threads(run["threads"])
    torch.set_num_interop_threads(1)
    split = f"SMOKE_{panel.upper()}" if run["smoke"] else panel.upper()
    seeds = [f"CLEAN3M_{split}_{i:08d}" for i in range(count)]
    report = {"pilot": run, "panel": panel, "step": step, "seeds": seeds, "decoding": "greedy", "arms": {}}
    results, matched = {}, None
    reference = "shop_credit_reference"
    agents = (*ARMS, reference) if panel in ("final", "smoke") else tuple(ARMS)
    for arm in agents:
        folder = root / arm
        path = folder / f"step_{step:09d}.pt" if arm in ARMS else SOURCES[arm][0]
        model, checkpoint = load_policy(path)
        config = checkpoint["config"]
        verify_model(model.config, config, arm)
        fingerprint = sha256(path)
        if arm in ARMS:
            metadata = read(folder / "config.json")
            if (checkpoint["global_step"] != step or config != metadata["config"]
                    or config["seed"] != run["seed"] or checkpoint["model_config"] != metadata["model_config"]
                    or metadata["source_sha256"] != run["sources"][arm]):
                raise ValueError(f"Unexpected checkpoint: {path}")
            common = (config, {k: v for k, v in checkpoint["model_config"].items()
                               if k not in ("joker_rules", "joker_rule_mode")})
            if matched is not None and common != matched:
                raise ValueError("Training arms differ beyond Identity architecture and lineage")
            matched = common
            training = training_summary(log_through(folder, step))
        else:
            if fingerprint != run["sources"][arm] or checkpoint["global_step"] != 1_000_000:
                raise ValueError(f"Unexpected frozen reference: {path}")
            if any(config[key] != matched[0][key] for key in ("deck", "stake", "max_steps", "information_mode")):
                raise ValueError("Frozen reference must use matched evaluation settings")
            metadata = {"checkpoint": str(path), "role": "frozen_reference", "total_training_steps": 3_000_000,
                        "config": config, "model_config": checkpoint["model_config"]}
            training = None
        trace = DecodingTrace()
        result = evaluate(arm, seeds, model=model, deterministic=True, information_mode=config["information_mode"],
                          deck=config["deck"], stake=config["stake"], max_steps=config["max_steps"],
                          decoding_trace=trace, track_episode_details=True)
        results[arm] = result
        summary = arm_summary(result, trace)
        reorder_actions = sum(result.actions.get(action.name, 0) for action in FREE_ACTION_TYPES)
        summary["reorder_actions"] = reorder_actions
        summary["reorder_rate"] = reorder_actions / summary["total_steps"]
        report["arms"][arm] = {"summary": summary, "training": training, "metadata": metadata,
                               "checkpoint_sha256": fingerprint,
                               "games": [{**asdict(game), **details} for game, details in
                                         zip(result.episodes, result.episode_details, strict=True)]}
        print(f"{arm}: {summary['wins']}/{count} wins | {summary['mean_blinds']:.3f} blinds/game", flush=True)
    pairs = [("baseline", "identity")]
    if reference in results:
        pairs.extend((("baseline", reference), ("identity", reference)))
    report["paired"] = {f"{b}_vs_{a}": paired_uncertainty(results[a], results[b]) for a, b in pairs}
    report["uncertainty_note"] = ("Paired game bootstrap. The frozen Shop credit comparison is descriptive across "
                                  "training seeds and policy histories.")
    write(root / f"{panel}_{step:09d}.json", report)


def run(root, seed, threads, smoke, resume_from):
    from train_b44 import sha256

    for path, expected in SOURCES.values():
        if sha256(path) != expected:
            raise ValueError(f"Frozen checkpoint hash mismatch: {path}")
    milestones = SMOKE_MILESTONES if smoke else MILESTONES
    plan = {"protocol": PROTOCOL, "seed": seed, "threads": threads, "smoke": smoke, "arms": list(ARMS),
            "milestones": list(milestones), "sources": {arm: digest for arm, (_, digest) in SOURCES.items()}}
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
    parser.add_argument("--resume-from", type=Path, help="Copy the most recent common checkpoint into a new run")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    mode.add_argument("--panel", choices=("development", "final", "smoke"), help=argparse.SUPPRESS)
    mode.add_argument("--watch", action="store_true", help="Follow an existing run until the final report is saved")
    mode.add_argument("--status", action="store_true", help="Print progress for an existing run")
    parser.add_argument("--step", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else (44200 if args.smoke else 44201)
    if seed < 0 or args.threads < 1:
        parser.error("Need a nonnegative seed and positive threads")
    root = (args.run_dir or RUNS / ("clean_identity_1m_smoke" if args.smoke else "clean_identity_1m")).resolve()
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
