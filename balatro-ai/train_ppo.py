"""Command-line entry point for CPU PPO experiments."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch

from ppo_trainer import PPOConfig, PPOTrainer, model_versions
from reward_function import REWARD_VERSIONS, REWARD_FORKS
from actor_critic import ModelConfig
from counterfactual_learning import SAMPLING_MODES
from action_interface import INFORMATION_MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8192, help="additional environment steps")
    parser.add_argument("--information-mode", choices=INFORMATION_MODES, default=None,
                        help="public modes require fresh lineage or matching resume; legacy is historical")
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None, help="steps per environment per update")
    parser.add_argument("--minibatch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    for name in ("learning_rate", "gamma", "gae_lambda", "clip_range", "value_coef", "entropy_coef", "max_grad_norm", "target_kl"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=None)
    parser.add_argument("--type-exploration", type=float, default=None,
                        help="uniform probability mixture over legal action types during PPO training")
    parser.add_argument("--outside-shop-exploration", type=float, default=None,
                        help="override the training exploration floor outside Shop; Shop keeps --type-exploration")
    parser.add_argument("--shop-type-temperature", type=float, default=None,
                        help="training action-type temperature in Shop before exploration; 1 is control")
    parser.add_argument("--counterfactual-coef", type=float, default=None,
                        help="B3.15 shop counterfactual preference coefficient; 0 disables")
    parser.add_argument("--counterfactual-sampling", choices=SAMPLING_MODES, default=None,
                        help="uniform (B3.15) or ante/type-balanced (B3.16) shop sampling")
    parser.add_argument("--deck", default=None, help="Jackdaw deck key, e.g. b_red")
    parser.add_argument("--stake", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="episode action limit")
    parser.add_argument("--reward", choices=tuple(REWARD_VERSIONS), default=None)
    variants = ("raw", "score", "score-jokers", "score-jokers-attention", "score-jokers-attention-reorder-memory",
                "score-jokers-attention-reorder-memory-investment")
    parser.add_argument("--variant", choices=variants, default=None)
    parser.add_argument("--identity", action="store_true", help="fresh B3.19 identity residual on investment architecture")
    parser.add_argument("--investment-only", action="store_true",
                        help="freeze inherited weights on an E4-to-B3.1 fork; preserved on resume")
    paired = parser.add_mutually_exclusive_group()
    paired.add_argument("--residual-control", action="store_true",
                        help="fork B3.1-R with its existing training mask and identical settings")
    paired.add_argument("--unfreeze-critic", action="store_true",
                        help="fork B3.1-R to train investment plus critic, with other weights frozen")
    paired.add_argument("--full-joint", action="store_true",
                        help="fork restricted B3.1 to train all parameters with a lower explicit learning rate")
    parser.add_argument("--separate-grad-clip", action="store_true",
                        help="for fresh training or supported forks, clip each trainable group separately")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--run-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path)
    source.add_argument("--fork-from", type=Path, help="branch from a checkpoint into a NEW run directory")
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--checkpoint-at", type=int, nargs="+", default=[],
                        help="save at exact absolute action-count milestones (may shorten a rollout)")
    parser.add_argument("--replay-every", type=int, default=100,
                        help="save one sampled episode per N training seeds; 0 disables sampled replay")
    parser.add_argument("--top-replays", type=int, default=10,
                        help="retain top N progress and score replays; 0 disables top boards")
    args = parser.parse_args()
    if min(args.steps, args.threads, args.checkpoint_every) < 1:
        parser.error("steps, threads and checkpoint-every must be positive")
    if args.replay_every < 0 or args.top_replays < 0:
        parser.error("replay counts must be nonnegative")
    if args.fork_from and args.information_mode is not None:
        parser.error("Cannot change information protocol by forking legacy weights")
    if args.identity and (args.resume or args.fork_from or args.variant != variants[-1]):
        parser.error("--identity requires fresh investment architecture; resume inherits it")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    overrides = {name: getattr(args, name) for name in ("num_envs", "rollout_steps", "minibatch_size", "epochs", "seed",
                 "learning_rate", "gamma", "gae_lambda", "clip_range", "value_coef", "entropy_coef", "max_grad_norm",
                 "target_kl", "deck", "stake", "max_steps", "type_exploration", "outside_shop_exploration", "shop_type_temperature", "counterfactual_coef", "counterfactual_sampling", "information_mode")
                 if getattr(args, name) is not None}
    if args.reward is not None:
        overrides["reward_profile"] = args.reward
    attention_fork = bool(args.fork_from and args.variant == "score-jokers-attention")
    memory_fork = bool(args.fork_from and args.variant == "score-jokers-attention-reorder-memory")
    investment_fork = bool(args.fork_from and args.variant == variants[-1])
    if args.investment_only and not investment_fork:
        parser.error("--investment-only requires --fork-from an E4 checkpoint and the investment variant; resume inherits it")
    paired_fork = args.residual_control or args.unfreeze_critic
    if args.full_joint and (not args.fork_from or args.variant is not None or args.investment_only
                            or args.learning_rate is None or set(overrides) != {"learning_rate"}):
        parser.error("--full-joint requires --fork-from and --learning-rate; inherits all other settings")
    if args.separate_grad_clip and (args.resume or (args.fork_from and not (args.unfreeze_critic or args.full_joint))):
        parser.error("--separate-grad-clip is available for fresh training or supported forks; resume inherits the setting")
    if args.separate_grad_clip and not (args.resume or args.fork_from):
        overrides["separate_grad_clip"] = True
    if paired_fork and (not args.fork_from or args.variant is not None or args.investment_only or overrides):
        parser.error("Residual control/critic fork requires --fork-from and inherits all other settings")
    exploration_fork = bool(args.fork_from and args.type_exploration is not None)
    phase_fork = bool(args.fork_from and args.outside_shop_exploration is not None)
    credit_fork = bool(args.fork_from and (args.gamma is not None or args.gae_lambda is not None))
    rollout_fork = bool(args.fork_from and args.rollout_steps is not None)
    temperature_fork = bool(args.fork_from and args.shop_type_temperature is not None)
    counterfactual_fork = bool(args.fork_from and args.counterfactual_coef is not None)
    if args.fork_from:
        if args.counterfactual_sampling is not None and not counterfactual_fork:
            parser.error("Counterfactual sampling fork requires --counterfactual-coef")
        if counterfactual_fork and (not set(overrides) <= {"counterfactual_coef", "counterfactual_sampling"} or args.variant is not None
                                    or args.investment_only or paired_fork or args.full_joint or args.separate_grad_clip):
            parser.error("Counterfactual fork changes only --counterfactual-coef and optional --counterfactual-sampling")
        if temperature_fork and (set(overrides) != {"shop_type_temperature"} or args.variant is not None
                                 or args.investment_only or paired_fork or args.full_joint or args.separate_grad_clip):
            parser.error("Shop-temperature fork changes only --shop-type-temperature; all other settings are inherited")
        if rollout_fork and (set(overrides) != {"rollout_steps"} or args.variant is not None
                             or args.investment_only or paired_fork or args.full_joint or args.separate_grad_clip):
            parser.error("Rollout-length fork changes only --rollout-steps; all other settings are inherited")
        if investment_fork and (credit_fork or phase_fork or exploration_fork or args.reward is not None):
            parser.error("Investment fork inherits reward, exploration and credit horizon")
        if memory_fork and (credit_fork or phase_fork or exploration_fork or args.reward is not None):
            parser.error("Reorder memory fork inherits reward, exploration and credit horizon")
        if credit_fork and (phase_fork or exploration_fork or attention_fork or args.reward is not None):
            parser.error("Credit-horizon fork changes gamma/lambda only; inherits reward and exploration")
        if phase_fork and (exploration_fork or attention_fork or args.reward is not None):
            parser.error("Phase-aware fork inherits Shop floor, architecture and reward; omit --type-exploration, --variant and --reward")
        if exploration_fork and (attention_fork or args.reward is not None):
            parser.error("Exploration fork inherits architecture and reward; omit --variant and --reward")
        if attention_fork and args.reward is not None:
            parser.error("Attention fork inherits the reward; do not specify --reward")
        if not args.full_joint and not paired_fork and not investment_fork and not memory_fork and not attention_fork and not exploration_fork and not phase_fork and not credit_fork and not rollout_fork and not temperature_fork and not counterfactual_fork and args.reward not in {target for _,target in REWARD_FORKS}:
            parser.error("--fork-from requires a supported fork (including explicit shop-temperature control)")
        if args.run_dir.exists() and any(args.run_dir.iterdir()):
            parser.error("Fork requires a new or empty run directory")
    if args.resume or args.fork_from:
        trainer = PPOTrainer.load(args.resume or args.fork_from,
                                  fork_reward_profile=args.reward if args.fork_from else None,
                                  fork_attention=attention_fork,
                                  fork_reorder_memory=memory_fork,
                                  fork_investment_relations=investment_fork,
                                  fork_investment_only=args.investment_only,
                                  fork_unfreeze_critic=args.unfreeze_critic,
                                  fork_separate_grad_clip=args.separate_grad_clip,
                                  fork_full_joint_lr=args.learning_rate if args.full_joint else None,
                                  fork_type_exploration=args.type_exploration if exploration_fork else None,
                                  fork_outside_shop_exploration=args.outside_shop_exploration if phase_fork else None,
                                  fork_gamma=args.gamma if credit_fork else None,
                                  fork_gae_lambda=args.gae_lambda if credit_fork else None,
                                  fork_rollout_steps=args.rollout_steps if rollout_fork else None,
                                  fork_shop_type_temperature=args.shop_type_temperature if temperature_fork else None,
                                  fork_counterfactual_coef=args.counterfactual_coef if counterfactual_fork else None,
                                  fork_counterfactual_sampling=args.counterfactual_sampling if counterfactual_fork else None)
        if args.variant is not None and trainer.model_config.variant != args.variant:
            parser.error("Cannot change model variant when resuming")
        for name, value in overrides.items():
            if getattr(trainer.config, name) != value:
                parser.error(f"Cannot override checkpoint setting {name} on resume")
    else:
        trainer = PPOTrainer(PPOConfig(**overrides), ModelConfig(
            score_features=args.variant in variants[1:],
            score_jokers=args.variant in variants[2:],
            relation_attention=args.variant in variants[3:],
            reorder_memory=args.variant in variants[4:],
            investment_relations=args.variant == variants[-1], joker_rules=args.identity,
            joker_rule_mode="v2-identity" if args.identity else "v1"))
    c = trainer.config
    if args.residual_control and (not c.investment_only or c.unfreeze_critic or not trainer.model_config.investment_relations):
        parser.error("Residual control requires a residual-only B3.1-R source")
    if args.steps % c.num_envs:
        parser.error(f"--steps must be divisible by num_envs ({c.num_envs})")
    if any(s<=0 or s%c.num_envs for s in args.checkpoint_at):
        parser.error("Checkpoint milestones must be positive and divisible by num_envs")
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    log_path = run_dir / "metrics.jsonl"
    metadata = {"versions": {**model_versions(trainer.model_config), "reward": trainer.reward_version}, "config": asdict(c),
                "model_config": asdict(trainer.model_config), "torch": str(torch.__version__), "device": "cpu"}
    if any(run_dir.iterdir()):
        previous = json.loads(config_path.read_text()) if config_path.exists() else None
        if previous is not None:
            previous["model_config"] = asdict(ModelConfig(**previous["model_config"]))
            previous["config"].setdefault("type_exploration", 0.0)
            previous["config"].setdefault("outside_shop_exploration", None)
            previous["config"].setdefault("shop_type_temperature", 1.0)
            previous["config"].setdefault("investment_only", False)
            previous["config"].setdefault("unfreeze_critic", False)
            previous["config"].setdefault("separate_grad_clip", False)
            previous["config"].setdefault("counterfactual_coef", 0.0)
            previous["config"].setdefault("counterfactual_sampling", "uniform")
            previous["config"].setdefault("information_mode", "legacy")
        if not args.resume or previous != metadata:
            parser.error("Run directory is not empty; choose a new directory or resume a matching run")
        if log_path.exists():
            last = next((json.loads(line) for line in reversed(log_path.read_text().splitlines()) if line.strip()), None)
            if last is not None and last["global_step"] != trainer.global_step:
                parser.error("Checkpoint is not at the end of this log; resume into a new run directory")
    config_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    fork_path = run_dir / "fork.json"
    relative_checkpoints = counterfactual_fork or temperature_fork or rollout_fork or args.full_joint or (args.fork_from is not None and
        args.reward in {"progress-efficient-escalating", "progress-ante-weighted", "progress-score-reserve"})
    checkpoint_origin_update = trainer.update_count if relative_checkpoints else 0
    if args.resume and fork_path.exists():
        prior_fork = json.loads(fork_path.read_text(encoding="utf-8"))
        checkpoint_origin_update = prior_fork.get("checkpoint_origin_update",
            prior_fork["source_update"] if prior_fork.get("full_joint_fork") else 0)
    if args.fork_from:
        fork_path.write_text(json.dumps({
            "source_checkpoint": str(args.fork_from.resolve()),
            "source_step": trainer.global_step, "source_update": trainer.update_count,
            "checkpoint_origin_update": checkpoint_origin_update,
            "reward": trainer.reward_version,
            "model_variant": trainer.model_config.variant, "attention_fork": attention_fork,
            "reorder_memory_fork": memory_fork,
            "investment_relations_fork": investment_fork,
            "investment_only": c.investment_only,
            "residual_control_fork": args.residual_control,
            "critic_unfreeze_fork": args.unfreeze_critic, "unfreeze_critic": c.unfreeze_critic,
            "separate_grad_clip": c.separate_grad_clip,
            "full_joint_fork": args.full_joint, "learning_rate": c.learning_rate,
            "exploration_fork": exploration_fork, "type_exploration": c.type_exploration,
            "phase_exploration_fork": phase_fork, "outside_shop_exploration": c.outside_shop_exploration,
            "shop_temperature_fork": temperature_fork, "shop_type_temperature": c.shop_type_temperature,
            "credit_horizon_fork": credit_fork, "gamma": c.gamma, "gae_lambda": c.gae_lambda,
            "rollout_length_fork": rollout_fork, "rollout_steps": c.rollout_steps,
            "counterfactual_fork": counterfactual_fork, "counterfactual_coef": c.counterfactual_coef,
            "counterfactual_sampling": c.counterfactual_sampling,
            "optimizer_inherited": True}, indent=2), encoding="utf-8")
    exploration_label = "-phase-exploration" if c.outside_shop_exploration is not None else "-exploration" if c.type_exploration else ""
    credit_label = "-long-credit" if c.outside_shop_exploration is not None and (c.gamma,c.gae_lambda)!=(.995,.95) else ""
    training_label = "-residual-critic" if c.unfreeze_critic else "-residual-only" if c.investment_only else ""
    if c.separate_grad_clip:
        training_label += "-splitclip"
    if c.shop_type_temperature != 1:
        training_label += f"-shopT{c.shop_type_temperature:g}"
    if c.counterfactual_coef:
        training_label += f"-cf{c.counterfactual_coef:g}"
        if c.counterfactual_sampling != "uniform":
            training_label += f"-{c.counterfactual_sampling}"
    trainer.collector.configure_replays(run_dir/"replays",args.replay_every,
                                       agent=f"{trainer.model_config.variant}{training_label}{exploration_label}{credit_label}-{c.reward_profile}",
                                       top_k=args.top_replays)
    target = trainer.global_step + args.steps
    start_time = time.perf_counter()
    start_step = trainer.global_step
    print(f"CPU PPO: {c.num_envs} envs, starting at {start_step}, target {target}", flush=True)
    print(f"Shop training type temperature: {c.shop_type_temperature:g} (before mixing); outside shop: 1", flush=True)
    if c.counterfactual_coef:
        print(f"Counterfactual shop preference coefficient: {c.counterfactual_coef:g}", flush=True)
        print(f"Counterfactual shop sampling: {c.counterfactual_sampling}", flush=True)
    if c.investment_only:
        mode = "Investment + critic" if c.unfreeze_critic else "Investment-only"
        print(f"{mode}: {trainer.trainable_parameter_count:,} trainable parameters; other weights frozen", flush=True)
    elif trainer.model_config.investment_relations:
        print(f"Full joint: {trainer.trainable_parameter_count:,} trainable parameters; learning rate {c.learning_rate:g}", flush=True)
    if c.separate_grad_clip:
        groups = "investment, critic" if c.investment_only else "investment, critic, backbone"
        print(f"Separate gradient clipping: {groups}; each <= {c.max_grad_norm}", flush=True)
    while trainer.global_step < target:
        boundary = min([target] + [s for s in args.checkpoint_at if trainer.global_step < s <= target])
        count = min(c.rollout_steps, (boundary - trainer.global_step) // c.num_envs)
        stats = trainer.train_update(count)
        stats["elapsed_sec"] = time.perf_counter() - start_time
        stats["steps_per_sec"] = (trainer.global_step - start_step) / max(stats["elapsed_sec"], 1e-9)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(stats, allow_nan=False) + "\n")
        # Latest is overwritten only by a successfully completed update.
        trainer.save(run_dir / "latest.pt")
        if (trainer.update_count - checkpoint_origin_update) % args.checkpoint_every == 0 or trainer.global_step == target or trainer.global_step in args.checkpoint_at:
            trainer.save(run_dir / f"step_{trainer.global_step:09}.pt")
        print(json.dumps(stats, allow_nan=False), flush=True)
        if (run_dir / "STOP").exists():
            print("STOP detected; saved completed update. Remove STOP before resuming.", flush=True)
            break


if __name__ == "__main__":
    main()
