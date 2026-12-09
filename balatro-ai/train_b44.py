"""Train one independent arm of the B4.4 clean PPO screening pilot."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import file_digest
import json
from pathlib import Path
import time

import torch

from evaluate_ppo import load_policy
from ppo_trainer import PPOConfig, PPOTrainer, RewardConfig


RUNS = Path(__file__).resolve().parent / "runs"
SOURCE = RUNS / "clean_pair_2m" / "baseline" / "step_002000000.pt"
SOURCE_STEP = 2_000_000
SOURCE_SHA256 = "1358f2242e2dc010f04b870b8cc8d15e899b76182c4924afc8deb1d2cb6462fd"
ARMS = {"shared": "shared", "phase": "phase", "capacity": "public-hash"}
MILESTONES = (0, 51_200, 102_400)
SMOKE_MILESTONES = (0, 512)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def make_arm(source_model, checkpoint, arm: str, seed: int) -> PPOTrainer:
    return make_continuation(source_model, checkpoint, seed,
                             replace(source_model.config, policy_routing=ARMS[arm]))


def make_continuation(source_model, checkpoint, seed, model_config, *, horizon_coef=0.0,
                      semi_markov_shop_credit=False, replacement_epsilons=None):
    raw = checkpoint["config"]
    config = PPOConfig(**{**raw, "reward_config": RewardConfig(**raw["reward_config"])})
    add_shop_swap = (source_model.config.policy_routing == "phase"
                     and model_config == replace(source_model.config, policy_routing="phase-swap"))
    if (config.information_mode != "public-v2" or config.counterfactual_coef or config.investment_only
            or ((source_model.config.policy_routing != "shared" or source_model.config.joker_rules) and not add_shop_swap
                and model_config != source_model.config)):
        raise ValueError("Continuation requires a clean public-v2 full-joint checkpoint")
    config = replace(config, seed=seed, track_policy_phases=True, horizon_coef=horizon_coef,
                     semi_markov_shop_credit=semi_markov_shop_credit)
    if replacement_epsilons is not None:
        sell, buy = replacement_epsilons
        config = replace(config, track_shop_replacement=True, replacement_sell_epsilon=sell,
                         replacement_buy_epsilon=buy)
    trainer = PPOTrainer(config, model_config)
    source_weights = source_model.state_dict()
    weights = trainer.model.state_dict()
    for name in weights:
        if not name.startswith(("horizon_head.", "swap_head.")):
            weights[name] = source_weights[name if name in source_weights else name.removeprefix("second_branch.")]
    trainer.model.load_state_dict(weights)

    # Preserve the source Adam hyperparameters, step counters and moments for
    # every copy, including the shared encoder. Loading binds by target order.
    old_optimizer = checkpoint["optimizer"]
    old_group, = old_optimizer["param_groups"]
    old_ids = dict(zip(dict(source_model.named_parameters()), old_group["params"], strict=True))
    new_group, = trainer.optimizer.state_dict()["param_groups"]
    state = {}
    for name, new_id in zip(dict(trainer.model.named_parameters()), new_group["params"], strict=True):
        if name.startswith(("horizon_head.", "swap_head.")):
            continue
        old_id = old_ids[name if name in old_ids else name.removeprefix("second_branch.")]
        if old_id in old_optimizer["state"]:
            state[new_id] = deepcopy(old_optimizer["state"][old_id])
    trainer.optimizer.load_state_dict({"state": state, "param_groups": [{**old_group, "params": new_group["params"]}]})
    return trainer


def train_milestones(trainer, out, milestones, *, resume_row=None):
    if resume_row is None:
        trainer.save(out / "step_000000000.pt")
        cumulative_wall = cumulative_cpu = 0.0
    else:
        if resume_row["global_step"] != trainer.global_step:
            raise ValueError("Checkpoint and metrics disagree at resume")
        cumulative_wall = resume_row["cumulative_wall_seconds"]
        cumulative_cpu = resume_row["cumulative_cpu_seconds"]
    with (out / "metrics.jsonl").open("a" if resume_row else "x", encoding="utf-8", buffering=1) as log:
        for target in (step for step in milestones if step > trainer.global_step):
            while trainer.global_step < target:
                steps = min(trainer.config.rollout_steps, (target - trainer.global_step) // trainer.config.num_envs)
                started, cpu_started = time.perf_counter(), time.process_time()
                stats = trainer.train_update(steps)
                wall, cpu = time.perf_counter() - started, time.process_time() - cpu_started
                cumulative_wall += wall
                cumulative_cpu += cpu
                stats.update(wall_seconds=wall, cpu_seconds=cpu, cumulative_wall_seconds=cumulative_wall,
                             cumulative_cpu_seconds=cumulative_cpu, next_episode=trainer.collector.next_episode)
                log.write(json.dumps(stats, allow_nan=False) + "\n")
                print(f"{out.name} {trainer.global_step}/{milestones[-1]} | {stats['rollout_size'] / wall:.1f} steps/s",
                      flush=True)
            trainer.save(out / f"step_{target:09d}.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seed", type=int, default=44001)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.seed < 0:
        parser.error("Need positive threads and a nonnegative seed")
    milestones = SMOKE_MILESTONES if args.smoke else MILESTONES
    root = args.run_dir or RUNS / ("b44_smoke" if args.smoke else "b44_pilot")
    out = root / args.arm
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    source_hash = sha256(SOURCE)
    if source_hash != SOURCE_SHA256:
        raise ValueError("Frozen Clean PPO 2M checkpoint hash mismatch")
    source, checkpoint = load_policy(SOURCE)
    if checkpoint["global_step"] != SOURCE_STEP:
        raise ValueError("Unexpected source step")
    trainer = make_arm(source, checkpoint, args.arm, args.seed)
    del source, checkpoint
    out.mkdir(parents=True, exist_ok=False)
    config = {
        "arm": args.arm, "milestones": milestones, "source": str(SOURCE), "source_sha256": source_hash,
        "source_step": SOURCE_STEP, "config": asdict(trainer.config), "model_config": asdict(trainer.model.config),
        "parameters": sum(p.numel() for p in trainer.model.parameters()),
        "trainable_parameters": trainer.trainable_parameter_count, "threads": args.threads,
        "device": str(trainer.model.device), "torch": str(torch.__version__),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    train_milestones(trainer, out, milestones)


if __name__ == "__main__":
    main()
