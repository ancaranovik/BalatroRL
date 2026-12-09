"""Measure legal Joker swaps against keeping the build in fresh frozen-policy games."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from jackdaw.env import ActionType as A

import analyze_counterfactual as cf
from factored_environment import FactoredEnvironment
from replay_recording import observation_digest
from reward_function import RewardConfig, make_reward
from run_b433 import write
from run_shop_replacement import SOURCE, SOURCE_SHA256
from shop_replacement import compound_pairs
from train_b44 import sha256


HORIZONS = (1, 3, 6)
PANELS = ("development", "confirmation")
STAGES = {"early": (1, 2, 3), "late": (4, 5)}
PAIR_CAP = 4
DEFAULT_OUT = SOURCE.parents[2] / "analysis_shop_swap_horizons"


def step(env, action, target=None):
    return cf.checked_step(env, env._state.actions.make_decision(action, entity_target=target))


def score_suffix(env, root_blinds):
    result = step(env, A.NextRound)
    while (result.blinds_beaten - root_blinds < HORIZONS[-1]
           and not result.terminated and not result.truncated):
        decision = cf.MODEL.act([result.state], deterministic=True).decisions[0]
        result = cf.checked_step(env, decision)
    return {
        "future_blinds": result.blinds_beaten - root_blinds,
        "won": result.won,
        "truncated": result.truncated and not result.terminated,
    }


def item_context(card, price):
    return {k: card.get(k) for k in ("key", "edition", price)}


def compare_swaps(root, pairs, pair_rng):
    signature = cf.state_signature(root)
    view = root.player_view
    shops = view["shop"]["jokers"]
    initial_blinds = root.blinds_beaten
    selected = sorted(pair_rng.choice(len(pairs), min(PAIR_CAP, len(pairs)), replace=False).tolist())
    hold = score_suffix(cf.clone_env(root), initial_blinds)
    outcomes = []
    for k in selected:
        sell, buy = pairs[k]
        branch = cf.clone_env(root)
        sale = step(branch, A.SellJoker, sell)
        if sale.terminated or sale.truncated or branch.player_view["phase"] != "shop":
            raise RuntimeError("Sale ended the shop before the selected purchase")
        after = branch.player_view["shop"]["jokers"]
        if buy >= len(after) or after[buy].get("id") != shops[buy].get("id"):
            raise RuntimeError("The selected shop item changed after selling")
        purchase = step(branch, A.BuyCard, buy)
        if purchase.terminated or purchase.truncated:
            raise RuntimeError("Expected the shop to be active after the purchase")
        outcomes.append({
            "sell_slot": sell, "buy_slot": buy,
            "sell": item_context(view["jokers"][sell], "sell_cost"),
            "buy": item_context(shops[buy], "cost"),
            **score_suffix(branch, initial_blinds),
        })
    if cf.state_signature(root) != signature:
        raise RuntimeError("An intervention altered the frozen root")
    return {
        "ante": view["game"]["ante"], "root_step": root._env.episode_length,
        "observation_sha256": observation_digest(root._state.observation),
        "dollars": view["game"]["dollars"], "initial_blinds": initial_blinds,
        "legal_pairs": len(pairs), "hold": hold, "swaps": outcomes,
    }


@torch.inference_mode()
def one_game(job):
    panel_index, index, seed, stages = job
    config = cf.CONFIG
    env = FactoredEnvironment(back_keys=[config["deck"]], stakes=[config["stake"]],
                              max_steps=config["max_steps"], information_mode=config["information_mode"],
                              reward_fn=make_reward(config["reward_profile"], RewardConfig(**config["reward_config"])))
    state = env.reset(seed=seed)
    roots = {}
    last_ante = max(max(antes) for antes in stages.values())
    while env.player_view["game"]["ante"] <= last_ante and len(roots) < len(stages):
        decision = cf.MODEL.act([state], deterministic=True).decisions[0]
        if decision.action_type == A.NextRound:
            view = env.player_view
            ante = view["game"]["ante"]
            stage = next((name for name, antes in stages.items() if ante in antes), None)
            if stage is not None and stage not in roots and env._env.episode_length + 3 <= config["max_steps"]:
                pairs = compound_pairs(view, state.actions)
                if pairs:
                    roots[stage] = (cf.clone_env(env), pairs)
        result = cf.checked_step(env, decision)
        if result.terminated or result.truncated:
            break
        state = result.state
    trials = {}
    for stage_index, stage in enumerate(stages):
        if stage in roots:
            root, pairs = roots[stage]
            rng = np.random.default_rng([43753, panel_index, index, stage_index])
            trials[stage] = compare_swaps(root, pairs, rng)
    return {"seed": seed, "roots": trials}


def reaches(result, horizon):
    return int(result["won"] or result["future_blinds"] >= horizon)


def summarize(games, stages):
    summary = {}
    for stage in stages:
        roots = [game["roots"][stage] for game in games if stage in game["roots"]]
        if not roots:
            summary[stage] = {"roots": 0}
            continue
        draws = np.random.default_rng(43754).integers(len(roots), size=(10000, len(roots)))
        stats = {}
        for h in HORIZONS:
            hold = np.array([reaches(row["hold"], h) for row in roots])
            swap = np.array([np.mean([reaches(branch, h) for branch in row["swaps"]]) for row in roots])
            best = np.array([max(reaches(branch, h) for branch in row["swaps"]) for row in roots])
            worst = np.array([min(reaches(branch, h) for branch in row["swaps"]) for row in roots])
            difference = swap - hold
            stats[f"h{h}"] = {
                "hold_rate": float(hold.mean()), "mean_pair_rate": float(swap.mean()),
                "mean_pair_minus_hold": float(difference.mean()),
                "ci95": np.quantile(difference[draws].mean(axis=1), [.025, .975]).tolist(),
                "roots_any_rescue": int(np.count_nonzero(best > hold)),
                "roots_any_harm": int(np.count_nonzero(worst < hold)),
            }
        summary[stage] = {
            "roots": len(roots), "trials": sum(len(r["swaps"]) for r in roots),
            "hold_truncations": sum(r["hold"]["truncated"] for r in roots),
            "swap_truncations": sum(c["truncated"] for r in roots for c in r["swaps"]),
            "horizons": stats,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--games", type=int, default=64, help="Games per panel")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Use separate smoke-test seeds")
    parser.add_argument("--ante5-only", action="store_true", help="Sample only eligible Ante 5 shops on separate seeds")
    args = parser.parse_args()
    if args.games < 1 or args.workers < 1:
        parser.error("Games and workers must be positive")
    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("Frozen Shop Credit checkpoint changed")
    stages = {"ante5": (5,)} if args.ante5_only else STAGES
    namespace = "COMPSWAPH_SMOKE" if args.smoke else "COMPSWAPH_V1"
    if args.ante5_only:
        namespace += "_ANTE5"
    out = args.out_dir or (DEFAULT_OUT.with_name(DEFAULT_OUT.name + "_ante5") if args.ante5_only else DEFAULT_OUT)
    panels = {panel: [f"{namespace}_{panel.upper()}_{i:08d}" for i in range(args.games)] for panel in PANELS}
    out.mkdir(parents=True, exist_ok=False)
    write(out / "protocol.json", {
        "checkpoint": str(SOURCE), "checkpoint_sha256": SOURCE_SHA256,
        "source_code_sha256": sha256(Path(__file__)), "panels": panels, "stages": stages,
        "horizons": HORIZONS, "pairs_per_root_cap": PAIR_CAP,
        "root_rule": "first eligible recorded greedy shop exit in each stage, then continue greedily",
        "pair_rule": "uniform sampling without replacement before branch outcomes",
        "primary_metric": f"confirmation {'Ante 5' if args.ante5_only else 'late-stage'} H3 mean sampled pair minus keep",
        "worlds": "one fixed latent world per root, fresh game seeds across roots",
        "outcome_rule": "reached threshold or won; unmet threshold on timeout is a failure",
    })
    with ProcessPoolExecutor(args.workers, initializer=cf.init_worker, initargs=(SOURCE,)) as pool:
        for panel_index, (panel, seeds) in enumerate(panels.items()):
            jobs = [(panel_index, i, seed, stages) for i, seed in enumerate(seeds)]
            print(f"{panel} 0/{len(seeds)}", flush=True)
            games = []
            for i, game in enumerate(pool.map(one_game, jobs), 1):
                games.append(game)
                if i % 8 == 0 or i == len(seeds):
                    print(f"{panel} {i}/{len(seeds)}", flush=True)
            summary = summarize(games, stages)
            write(out / f"{panel}.json", {"summary": summary, "games": games})
            print(f"Saved {out / (panel + '.json')}", flush=True)


if __name__ == "__main__":
    main()
