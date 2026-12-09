"""Frozen-policy evaluation on independent, shared Balatro seeds.

Compare random factored selections, an untrained actor, and saved PPO policies.
No optimizer calls, no hidden game data, and no training seeds.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from action_interface import random_decision, INFORMATION_MODES, INFORMATION_CONTRACTS
from actor_critic import FactoredActorCritic, ModelConfig
from factored_environment import FactoredEnvironment
from ppo_trainer import VERSIONS, model_versions
from reward_function import ProgressReward, RewardConfig, REWARD_VERSION, REWARD_VERSIONS
from visible_heuristic import visible_heuristic
from replay_recording import EpisodeReplay, TopReplayArchive, safe_name
from policy_decoding import DecodingConfig, DecodingTrace
from shop_replacement import ReplacementTracker, replacement_report


EVALUATION_VERSION = "heldout-factored-v1"


def evaluation_seeds(split: str, count: int, offset: int = 0) -> list[str]:
    if split not in {"validation", "test"} or count < 1 or offset < 0:
        raise ValueError("Invalid evaluation split, count or offset")
    # Disjoint namespaces from TRAIN_{seed}_{counter}. Stable across policies,
    # machines and checkpoint selection. Test is reserved for final evaluation.
    prefix = "VAL" if split == "validation" else "TEST"
    return [f"{prefix}_{i:08d}" for i in range(offset, offset + count)]


def load_policy(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    versions = checkpoint["versions"]
    model_config = ModelConfig(**checkpoint["model_config"])
    if any(versions.get(k) != v for k, v in model_versions(model_config).items()):
        raise ValueError(f"Incompatible checkpoint version: {path}")
    config = checkpoint["config"]
    if config.get("information_mode", "legacy") != "legacy" and checkpoint.get("information_contract") != INFORMATION_CONTRACTS[config["information_mode"]]:
        raise ValueError("Public information contract mismatch")
    expected = REWARD_VERSIONS[config["reward_profile"]]
    if versions.get("reward") != expected:
        raise ValueError(f"Incompatible reward version: {path}")
    model = FactoredActorCritic(model_config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


@dataclass(frozen=True)
class EvalEpisode:
    agent: str
    seed: str
    ante: int
    blinds: int
    bosses: int
    won: bool
    truncated: bool
    steps: int
    episode_return: float


@dataclass(frozen=True)
class EvalResult:
    episodes: tuple[EvalEpisode, ...]
    actions: dict[str, int]
    elapsed_seconds: float
    policy_seconds: float
    environment_seconds: float
    repeated_reorders: int = 0
    cleared_hands: tuple[int, ...] = ()
    remaining_hands: tuple[int, ...] = ()
    episode_details: tuple[dict, ...] = ()


@torch.no_grad()
def evaluate(agent: str, seeds: list[str], *, model: FactoredActorCritic | None = None,
             deterministic: bool = False, batch_size: int = 8, deck: str = "b_red",
             stake: int = 1, max_steps: int = 2000, policy_seed: int = 777, heuristic: bool = False,
             replay_dir: Path | None = None, checkpoint_step: int | None = None,
             decoding: DecodingConfig | None = None, decoding_trace: DecodingTrace | None = None,
             information_mode: str = "legacy", track_episode_details: bool = False,
             track_shop_replacement: bool = False) -> EvalResult:
    if not seeds or len(set(seeds)) != len(seeds) or batch_size < 1 or max_steps < 1:
        raise ValueError("Need distinct seeds, positive batch and episode limit")
    if any(s.startswith("TRAIN_") for s in seeds):
        raise ValueError("Training seeds are not evaluation seeds")
    if model is not None and model.training:
        raise ValueError("Set the frozen evaluation model to eval()")
    if model is not None and heuristic:
        raise ValueError("Choose model or heuristic, not both")
    shop_swap = model is not None and model.config.shop_swap
    if shop_swap and information_mode != "public-v2":
        raise ValueError("Compound Joker swaps require public-v2 evaluation")
    if track_shop_replacement and not track_episode_details:
        raise ValueError("Replacement telemetry requires episode details")
    if (decoding is not None or decoding_trace is not None) and (model is None or deterministic and decoding is not None):
        raise ValueError("Factor decoding needs a model and cannot be combined with deterministic=True")
    episodes, actions = [], Counter()
    episode_details = []
    policy_time = env_time = 0.0
    repeated_reorders = 0
    cleared_hands, remaining_hands = [], []
    leaderboard = TopReplayArchive(Path(replay_dir)/safe_name(agent),10) if replay_dir is not None else None
    start = time.perf_counter()
    rng = np.random.default_rng(policy_seed)
    # Isolate evaluation randomness from any training process embedding this call.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(policy_seed)
        for begin in range(0, len(seeds), batch_size):
            chunk = seeds[begin:begin+batch_size]
            envs = [FactoredEnvironment(back_keys=[deck], stakes=[stake], max_steps=max_steps, information_mode=information_mode,
                                        reward_fn=ProgressReward()) for _ in chunk]
            t0 = time.perf_counter()
            states = [env.reset(seed=s) for env, s in zip(envs, chunk, strict=True)]
            recorders = [EpisodeReplay(replay_dir,seed=seed,agent=agent,env=env,state=state,
                metadata={"mode":"factor-decoding" if decoding is not None else "greedy" if deterministic else "sampled" if model else "heuristic" if heuristic else "random",
                          "decoding":asdict(decoding) if decoding is not None else None,
                          "versions":model_versions(model.config) if model is not None else VERSIONS,"deck":deck,"stake":stake,"max_steps":max_steps,
                          "reward_profile":"progress","reward_config":asdict(RewardConfig()),
                          "checkpoint_step":checkpoint_step,"policy_seed":policy_seed,"information_mode":information_mode})
                for seed,env,state in zip(chunk,envs,states)] if replay_dir is not None else [None]*len(chunk)
            env_time += time.perf_counter() - t0
            active = list(range(len(chunk)))
            lengths = [0] * len(chunk)
            if track_episode_details:
                details = [dict(reached=set(), cleared=set(), phases=Counter(), purchases=Counter(),
                                repeated_reorders=0, bosses=0) for _ in chunk]
                if shop_swap:
                    for row in details:
                        row["compound_shop_swaps_by_ante"] = {}
            if track_shop_replacement:
                trackers = [ReplacementTracker() for _ in chunk]
                for row in details:
                    row.update(replacements=Counter(), replacement_pairs=Counter())
            finished = {}
            while active:
                t0 = time.perf_counter()
                out = None
                if heuristic:
                    choices = [visible_heuristic(states[i], rng) for i in active]
                elif model is None:
                    choices = [random_decision(states[i].actions, rng) for i in active]
                else:
                    policy_states = [envs[i].swap_policy_state() if shop_swap else states[i] for i in active]
                    out = model.act(policy_states, deterministic=deterministic,
                                    decoding=decoding, decoding_trace=decoding_trace)
                    choices = out.decisions
                policy_time += time.perf_counter() - t0
                t0 = time.perf_counter()
                remaining = []
                for j, (i, decision) in enumerate(zip(active, choices, strict=True)):
                    actions[decision.action_type.name] += 1
                    if track_episode_details:
                        row = details[i]
                        view = envs[i].player_view
                        ante = view["game"]["ante"]
                        if shop_swap and (policy_states[j].shop_swap_pairs or policy_states[j].committed_shop_buy is not None):
                            swaps = row["compound_shop_swaps_by_ante"].setdefault(str(ante), Counter())
                            swaps["opportunities"] += int(bool(policy_states[j].shop_swap_pairs))
                            swaps["chosen"] += int(decision.shop_buy_target is not None)
                            swaps["completed"] += int(policy_states[j].committed_shop_buy is not None)
                        row["reached"].add(ante)
                        row["phases"][view["phase"]] += 1
                        action = decision.action_type.name
                        if action in ("BuyCard", "BuyAndUse", "OpenBooster", "RedeemVoucher"):
                            row["purchases"][action] += 1
                        if track_shop_replacement:
                            tracker = trackers[i]
                            tracker.record(view, decision, tracker.options(view, states[i].actions),
                                           row["replacements"], row["replacement_pairs"])
                    r = envs[i].step(decision)
                    repeated_reorders += int(r.repeated_reorder)
                    if r.error:
                        raise RuntimeError(f"Evaluation engine failure on {chunk[i]}: {r.error}")
                    if track_episode_details:
                        if r.bosses_beaten > row["bosses"]:
                            row["cleared"].add(ante)
                        row["bosses"] = r.bosses_beaten
                        row["repeated_reorders"] += int(r.repeated_reorder)
                        if track_shop_replacement:
                            tracker.observe_result(r, row["replacements"])
                    if r.hands_used_on_clear is not None:
                        cleared_hands.append(r.hands_used_on_clear)
                        remaining_hands.append(r.hands_left_on_clear)
                    lengths[i] += 1
                    if recorders[i] is not None:
                        recorders[i].record(states[i],decision,r,
                            log_probability=float(out.log_probs[j]) if out is not None else None,
                            value=float(out.values[j]) if out is not None else None,
                            path_entropy=float(out.path_entropies[j]) if out is not None else None,
                            policy_step=checkpoint_step)
                    if r.terminated or r.truncated:
                        if recorders[i] is not None:
                            recorder=recorders[i]
                            path=recorder.finish()
                            leaderboard.consider({"seed":chunk[i],"won":r.won,"ante":r.ante,
                                "blinds":r.blinds_beaten,"bosses":r.bosses_beaten,"steps":lengths[i],
                                "total_score":recorder.total_score,"peak_hand_score":recorder.peak_score,
                                "first_policy_step":checkpoint_step,"last_policy_step":checkpoint_step},lambda:path)
                        finished[i] = EvalEpisode(agent, chunk[i], r.ante, r.blinds_beaten,
                            r.bosses_beaten, r.won, r.truncated and not r.terminated,
                            lengths[i], r.episode_return)
                    else:
                        states[i] = r.state
                        remaining.append(i)
                active = remaining
                env_time += time.perf_counter() - t0
            episodes.extend(finished[i] for i in range(len(chunk)))
            if track_episode_details:
                episode_details.extend({
                    "reached_antes": sorted(row["reached"]), "cleared_antes": sorted(row["cleared"]),
                    "phase_samples": dict(row["phases"]), "purchases": dict(row["purchases"]),
                    "repeated_reorders": row["repeated_reorders"],
                    **({"compound_shop_swaps_by_ante": row["compound_shop_swaps_by_ante"]} if shop_swap else {}),
                    **({"shop_replacement": replacement_report(row["replacements"], row["replacement_pairs"])}
                       if track_shop_replacement else {}),
                } for row in details)
    return EvalResult(tuple(episodes), dict(sorted(actions.items())), time.perf_counter()-start,
                      policy_time, env_time, repeated_reorders, tuple(cleared_hands), tuple(remaining_hands),
                      tuple(episode_details))


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not 0 <= wins <= n or n == 0:
        raise ValueError("Invalid binomial counts")
    p = wins/n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n))/denom
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/denom
    return max(0., center-half), min(1., center+half)


def summarize(result: EvalResult) -> dict:
    rows = result.episodes
    n = len(rows)
    wins = sum(r.won for r in rows)
    blinds = np.array([r.blinds for r in rows], dtype=float)
    steps = sum(r.steps for r in rows)
    ante_distribution = Counter(r.ante for r in rows)
    return {"episodes": n, "wins": wins, "win_rate": wins/n, "win_rate_ci95_wilson": wilson_interval(wins,n),
            "mean_ante": float(np.mean([r.ante for r in rows])), "max_ante": max(r.ante for r in rows),
            "mean_blinds": float(blinds.mean()), "blinds_sem": float(blinds.std(ddof=1)/math.sqrt(n)) if n>1 else None,
            "mean_bosses": float(np.mean([r.bosses for r in rows])),
            "first_blind_clear_rate": float(np.mean(blinds>0)), "truncated_rate": sum(r.truncated for r in rows)/n,
            "mean_episode_return": float(np.mean([r.episode_return for r in rows])), "mean_steps": steps/n,
            "total_steps": steps, "ante_distribution": dict(sorted(ante_distribution.items())),
            "repeated_reorders": result.repeated_reorders,
            "repeated_reorder_rate": result.repeated_reorders/steps,
            "one_hand_clears": sum(h == 1 for h in result.cleared_hands),
            "one_hand_clear_rate": sum(h == 1 for h in result.cleared_hands)/len(result.cleared_hands) if result.cleared_hands else None,
            "mean_hands_used_on_clear": float(np.mean(result.cleared_hands)) if result.cleared_hands else None,
            "mean_hands_left_on_clear": float(np.mean(result.remaining_hands)) if result.remaining_hands else None,
            "action_counts": result.actions, "action_fractions": {k: v/steps for k,v in result.actions.items()},
            "elapsed_seconds": result.elapsed_seconds, "steps_per_sec": steps/max(result.elapsed_seconds,1e-9),
            "policy_seconds": result.policy_seconds, "environment_seconds": result.environment_seconds}


def paired_blind_difference(baseline: EvalResult, candidate: EvalResult) -> dict:
    a = {e.seed: e.blinds for e in baseline.episodes}
    b = {e.seed: e.blinds for e in candidate.episodes}
    if set(a) != set(b):
        raise ValueError("Paired comparisons require exactly the same seeds")
    diff = np.array([b[s]-a[s] for s in a], dtype=float)
    # Percentile paired bootstrap; descriptive with small sample sizes.
    rng = np.random.default_rng(123)
    boot = rng.choice(diff, size=(2000,len(diff)), replace=True).mean(axis=1)
    return {"mean_blind_difference": float(diff.mean()), "ci95_paired_bootstrap": np.quantile(boot,[.025,.975]).tolist(),
            "better": int((diff>0).sum()), "tied": int((diff==0).sum()), "worse": int((diff<0).sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, action="append", default=[])
    p.add_argument("--information-mode", choices=INFORMATION_MODES, default=None,
                   help="evaluate with a declared interface (default inherits common training mode)")
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--episodes", type=int, default=64)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--policy-seed", type=int, default=777)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--deck", default="b_red")
    p.add_argument("--stake", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--modes", nargs="+", choices=["sampled", "greedy"], default=["sampled", "greedy"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--no-replays", action="store_true", help="do not save per-episode play traces")
    args = p.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        p.error("Choose a new or empty output directory")
    if min(args.threads,args.batch_size,args.max_steps,args.episodes) < 1:
        p.error("threads, batch-size, max-steps and episodes must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    seeds = evaluation_seeds(args.split, args.episodes, args.seed_offset)
    models = []
    checkpoint_info = []
    for path in args.checkpoint:
        model, metadata = load_policy(path)
        variant = model.config.variant
        if metadata["config"].get("unfreeze_critic", False):
            variant += "-residual-critic"
            if metadata["config"].get("separate_grad_clip", False):
                variant += "-splitclip"
        elif metadata["config"].get("investment_only", False):
            variant += "-residual-only"
        elif metadata["config"].get("separate_grad_clip", False):
            variant += "-joint-splitclip"
        if metadata["config"].get("outside_shop_exploration") is not None:
            variant += "-phase-exploration"
            if (metadata["config"]["gamma"],metadata["config"]["gae_lambda"]) != (.995,.95):
                variant += "-long-credit"
        elif metadata["config"].get("type_exploration", 0):
            variant += "-exploration"
        if metadata["config"]["reward_profile"] == "progress-anti-loop":
            variant += "-anti-loop"
        elif metadata["config"]["reward_profile"] == "progress-efficient":
            variant += "-efficient"
        elif metadata["config"]["reward_profile"] == "progress-efficient-escalating":
            variant += "-efficient-escalating"
        elif metadata["config"]["reward_profile"] == "progress-ante-weighted":
            variant += "-ante-weighted"
        elif metadata["config"]["reward_profile"] == "progress-score-reserve":
            variant += "-score-reserve"
        label = f"ppo_{metadata['global_step']}_{variant}_{len(models)}"
        models.append((label, model, metadata["global_step"]))
        checkpoint_info.append({"label": label, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                "steps": metadata["global_step"], "training_config": metadata["config"],
                                "model_config": metadata["model_config"], "versions": metadata["versions"]})
    # Match initialization of first checkpoint; use defaults if none supplied.
    init_config = models[0][1].config if models else ModelConfig()
    init_seed = int(checkpoint_info[0]["training_config"]["seed"]) if models else 0
    torch.manual_seed(init_seed)
    untrained = FactoredActorCritic(init_config).eval()
    trained_modes = {c["training_config"].get("information_mode", "legacy") for c in checkpoint_info}
    if args.information_mode is None and len(trained_modes) > 1:
        p.error("Mixed training information modes require an explicit evaluation interface")
    options = dict(batch_size=args.batch_size, deck=args.deck, stake=args.stake, max_steps=args.max_steps, policy_seed=args.policy_seed,
                   information_mode=args.information_mode or next(iter(trained_modes), "legacy"))
    replay_dir = None if args.no_replays else args.out_dir/"replays"
    results = {"random": evaluate("random", seeds, replay_dir=replay_dir, **options)}
    results["visible_heuristic"] = evaluate("visible_heuristic", seeds, heuristic=True, replay_dir=replay_dir, **options)
    for name in ("random", "visible_heuristic"):
        stats = summarize(results[name])
        print(f"{name}: blinds={stats['mean_blinds']:.3f} ante={stats['mean_ante']:.3f} wins={stats['wins']} steps/s={stats['steps_per_sec']:.1f}", flush=True)
    for label, model, checkpoint_step in [("untrained", untrained,0), *models]:
        for mode in dict.fromkeys(args.modes):
            name = f"{label}_{mode}"
            results[name] = evaluate(name, seeds, model=model, deterministic=mode=="greedy",
                                     replay_dir=replay_dir, checkpoint_step=checkpoint_step, **options)
            stats = summarize(results[name])
            print(f"{name}: blinds={stats['mean_blinds']:.3f} ante={stats['mean_ante']:.3f} wins={stats['wins']} steps/s={stats['steps_per_sec']:.1f}", flush=True)
    model_version_set = {m.config.version for _, m, _ in models} | {init_config.version}
    report_versions = {**VERSIONS, "model": next(iter(model_version_set)) if len(model_version_set) == 1 else "mixed"}
    report = {"evaluation_version": EVALUATION_VERSION, "versions": report_versions, "split": args.split,
              "seeds": seeds, "seed_offset": args.seed_offset, "options": options, "checkpoints": checkpoint_info,
              "reward_for_all_agents": REWARD_VERSION, "summaries": {k:summarize(v) for k,v in results.items()},
              "replays": None if args.no_replays else "replays/",
              "paired_vs_random": {k:paired_blind_difference(results["random"],v) for k,v in results.items() if k!="random"},
              "paired_vs_untrained": {k:paired_blind_difference(results[f"untrained_{k.rsplit('_',1)[-1]}"],v)
                                        for k,v in results.items() if k.startswith("ppo_")}}
    # Direct matched-seed comparisons between checkpoints in the same policy mode.
    from itertools import combinations
    report["paired_checkpoints"] = {
        f"{right}_minus_{left}": paired_blind_difference(results[left], results[right])
        for left, right in combinations((k for k in results if k.startswith("ppo_")), 2)
        if left.rsplit("_",1)[-1] == right.rsplit("_",1)[-1]
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    rows = [asdict(e) for result in results.values() for e in result.episodes]
    with (args.out_dir/"episodes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
