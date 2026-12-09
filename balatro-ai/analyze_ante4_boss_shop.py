"""Measure the effect of one upgrade in the shop before the Ante 4 boss."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path
import random
import time

import numpy as np
import torch
from jackdaw.env import ActionType as A

import evaluate_shop_swap_critic as ab
from analyze_ante67_shop_upgrades import SOURCE_RUN, status
from analyze_counterfactual import action_key, checked_step, clone_env
from analyze_violet_vessel_shop import CAP, Option, act, canonical_shop, options_for, scenarios
from replay_recording import observation_digest
from run_b433 import read, write
from shop_future_sampling import sample_shop_future
from train_b44 import sha256


OUT = ab.RUNS / "analysis_ante4_boss_shop"
EARLY_CRITIC = ab.OFFLINE_RUN / "critics.pt"
STANDARD = Option("standard", {"kind": "standard"}, ())
ARMS = ("standard", "selected")
METRICS = ("reached_ante5", "reached_ante6", "truncated")
SMOKE_INDICES = (10, 31, 56)


def baseline_turn(env, rng):
    """Apply the same greedy actor and swap rule as the frozen full-game evaluator."""
    state = env._state
    decision = ab.cf.MODEL.act([state], deterministic=True).decisions[0]
    ante = env.player_view["game"]["ante"]
    if (decision.action_type == A.NextRound and ante in ab.ANTES
            and env._env.episode_length + 3 <= ab.cf.CONFIG["max_steps"]):
        pairs = ab.compound_pairs(env.player_view, state.actions)
        if pairs:
            indices = sorted(rng.choice(len(pairs), min(ab.PAIR_CAP, len(pairs)), replace=False).tolist())
            candidates = [pairs[i] for i in indices]
            features, data = ab.public_features(env, candidates)
            predictions = ab.CRITIC(ab.root_inputs({"public_state": features, "pairs": data}, "pair")).tolist()
            selected = ab.choice(predictions, "pair")
            if selected:
                i, j = candidates[selected - 1]
                offer_id = env.player_view["shop"]["jokers"][j]["id"]
                sale = act(env, A.SellJoker, i)
                if sale.terminated or sale.truncated or env.player_view["phase"] != "shop":
                    raise RuntimeError("Baseline sale did not leave the shop open")
                if env.player_view["shop"]["jokers"][j]["id"] != offer_id:
                    raise RuntimeError("Baseline offer changed after selling")
                buy = act(env, A.BuyCard, j)
                if buy.terminated or buy.truncated or env.player_view["phase"] != "shop":
                    raise RuntimeError("Baseline purchase did not leave the shop open")
                return act(env, A.NextRound)
    return checked_step(env, decision)


def prefix(seed, policy_index):
    config = ab.cf.CONFIG
    env = ab.FactoredEnvironment(back_keys=[config["deck"]], stakes=[config["stake"]],
                                 max_steps=config["max_steps"], information_mode=config["information_mode"],
                                 reward_fn=ab.ProgressReward())
    env.reset(seed=seed)
    rng = np.random.default_rng([ab.POLICY_RNG, policy_index])
    while True:
        view = env.player_view
        # During shopping the engine still displays Big, the blind just cleared.
        if view["phase"] == "shop" and view["game"]["ante"] == 4 and view["game"]["blind_on_deck"] == "Big":
            return env, rng.bit_generator.state
        result = baseline_turn(env, rng)
        if result.terminated or result.truncated or result.ante >= 5:
            return None, None


def continuation(world, rng_state, option):
    env = clone_env(world)
    rng = np.random.default_rng(0)
    rng.bit_generator.state = rng_state
    furthest = 4
    result = None
    offer_id = env.player_view["shop"]["jokers"][option.moves[1][1]]["id"] if option.kind == "swap" else None
    for name, entity, cards in option.moves:
        if result is not None and (result.terminated or result.truncated):
            raise RuntimeError("The forced sale ended play before the paired purchase")
        if name == "BuyCard" and offer_id is not None and env.player_view["shop"]["jokers"][entity]["id"] != offer_id:
            raise RuntimeError("The forced purchase changed after selling")
        result = act(env, A[name], entity, cards)
        furthest = max(furthest, result.ante)
    while furthest < 6 and (result is None or not (result.terminated or result.truncated)):
        result = baseline_turn(env, rng)
        furthest = max(furthest, result.ante)
    return {"reached_ante5": furthest >= 5, "reached_ante6": furthest >= 6,
            "truncated": result.truncated and not result.terminated}


def pick(discovery, option_count):
    totals = [{metric: sum(row[i][metric] for row in discovery) for metric in METRICS[:2]}
              for i in range(option_count)]
    best = max(range(option_count), key=lambda i: (totals[i]["reached_ante6"], totals[i]["reached_ante5"]))
    return (best if totals[best]["reached_ante6"] > totals[0]["reached_ante6"] else 0), totals


@torch.inference_mode()
def one_game(job):
    index, seed, policy_index, namespace, n_discovery, n_confirmation = job
    env, rng_state = prefix(seed, policy_index)
    row = {"index": index, "seed": seed, "target_ante": 4, "root": None}
    if env is None:
        return row
    root, ids_changed = canonical_shop(env)
    observation = observation_digest(root._state.observation)
    options, direct_count, swap_count = options_for(root, random.Random("ante4-boss-options-v1:" + observation))
    first = action_key(ab.cf.MODEL.act([root._state], deterministic=True).decisions[0])
    different = [o for o in options[1:] if o.moves != (first,)]
    duplicates = len(options) - 1 - len(different)
    options = [STANDARD, *different]
    start_hash = root._game.state_hash()
    natural_standard = continuation(env, rng_state, STANDARD)
    if ids_changed and natural_standard != continuation(root, rng_state, STANDARD):
        raise RuntimeError("Restoring card tracking IDs changed the standard natural continuation")
    if namespace == "smoke":
        original = read(SOURCE_RUN / "games" / f"{policy_index:05d}.json")
        if original["seed"] != seed:
            raise ValueError("Archived game seed changed")
        archive = original["arms"]["critic"]
        reached = archive["reached_antes"]
        if ([natural_standard[k] for k in METRICS[:2]] != [5 in reached, 6 in reached]
                or archive["episode"]["truncated"] or natural_standard["truncated"]):
            raise RuntimeError("The standard smoke suffix does not reproduce the 12,288-seed evaluator")

    key = f"ante4-boss-shop-v1:{namespace}:{seed}"
    discovery_seeds = scenarios(key + ":discovery", n_discovery)
    confirmation_seeds = scenarios(key + ":confirmation", n_confirmation)
    discovery = []
    for world_seed in discovery_seeds:
        world = sample_shop_future(root, world_seed)
        world_hash = world._game.state_hash()
        discovery.append([continuation(world, rng_state, option) for option in options])
        if world._game.state_hash() != world_hash:
            raise RuntimeError("A branch modified the shared discovery world")
    selected, totals = pick(discovery, len(options))
    confirmation = []
    for world_seed in confirmation_seeds:
        world = sample_shop_future(root, world_seed)
        world_hash = world._game.state_hash()
        control = continuation(world, rng_state, STANDARD)
        candidate = continuation(world, rng_state, options[selected]) if selected else control
        if world._game.state_hash() != world_hash:
            raise RuntimeError("A branch modified the shared confirmation world")
        confirmation.append({"standard": control, "selected": candidate})
    natural_selected = continuation(root, rng_state, options[selected]) if selected else natural_standard
    if root._game.state_hash() != start_hash:
        raise RuntimeError("A branch modified the shop snapshot")
    view = root.player_view
    row["root"] = {
        "shop_step": root._env.episode_length, "observation_sha256": observation,
        "tracking_ids_reassigned": ids_changed, "last_blind": view["game"]["blind_on_deck"],
        "boss": {"key": view["blinds"]["Boss"]["key"], "target": view["blinds"]["Boss"]["chips"]},
        "money": view["game"]["dollars"], "joker_slots": view["game"]["joker_slots"],
        "jokers": [card["key"] for card in view["jokers"]], "standard_first_move": first,
        "direct_count": direct_count, "swap_count": swap_count, "duplicates_removed": duplicates,
        "options": [o.label for o in options], "moves": [o.moves for o in options],
        "discovery_seeds": discovery_seeds, "confirmation_seeds": confirmation_seeds,
        "discovery": discovery, "discovery_totals": totals, "selected": selected,
        "confirmation": confirmation, "natural": [{"standard": natural_standard, "selected": natural_selected}],
    }
    return row


def summarize(roots):
    drawn = np.random.default_rng(45019).integers(len(roots), size=(10000, len(roots)))
    summary = {"selected_action_types": dict(Counter(r["options"][r["selected"]]["kind"] for r in roots))}
    for split in ("confirmation", "natural"):
        stats = {}
        for metric in METRICS:
            values = np.asarray([[sum(pair[arm][metric] for pair in root[split]) for arm in ARMS] for root in roots])
            n_worlds = len(roots[0][split])
            delta = (values[:, 1] - values[:, 0]) / n_worlds
            denominator = len(roots) * n_worlds
            stats[metric] = {"denominator": denominator, "counts": dict(zip(ARMS, values.sum(0).tolist())),
                             "rates": dict(zip(ARMS, (values.sum(0) / denominator).tolist())),
                             "delta": float(delta.mean()), "ci95": np.quantile(delta[drawn].mean(1), [.025, .975]).tolist(),
                             "shops_improved": int(np.count_nonzero(delta > 0)),
                             "shops_harmed": int(np.count_nonzero(delta < 0))}
        summary[split] = stats
    return summary


def plan(smoke):
    parent_path = SOURCE_RUN / "protocol.json"
    parent = read(parent_path)
    hashes = {"source_sha256": sha256(ab.SOURCE), "critic_sha256": sha256(EARLY_CRITIC),
              "script_sha256": sha256(Path(ab.__file__))}
    if any(parent[k] != expected for k, expected in hashes.items()):
        raise ValueError("Shop Credit, its critic, or the reference evaluator changed")
    if smoke:
        jobs = [[i, parent["seeds"][j], j, "smoke", 2, 3] for i, j in enumerate(SMOKE_INDICES)]
    else:
        jobs = [[i, f"ANTE4_BOSSSHOP_V1_CONFIRM_{i:08d}", i, "full", 8, 16] for i in range(384)]
        if set(parent["seeds"]).intersection(j[1] for j in jobs):
            raise ValueError("A new seed already appeared in the reference evaluator")
    modules = (Path(__file__).name, "analyze_violet_vessel_shop.py", "shop_future_sampling.py",
               "run_shop_swap_critic.py", "shop_replacement.py", "shop_swap_critic.py", "actor_critic.py")
    return {"jobs": jobs, "smoke": smoke, "checkpoints": hashes, "reference_protocol_sha256": sha256(parent_path),
            "jackdaw": version("jackdaw"), "torch": str(torch.__version__),
            "implementation": {f: sha256(Path(__file__).with_name(f)) for f in modules},
            "action_cap_per_group": CAP,
            "root_rule": "first entry into the shop immediately after clearing Big Blind at Ante 4",
            "selection_rule": "maximize discovery reach of Ante 6, break candidate ties by Ante 5, keep standard on an Ante 6 tie",
            "primary_metric": "sampled confirmation reach of Ante 6, selected action minus standard",
            "secondary_metric": "reach of Ante 5 under sampled confirmation and both endpoints under original RNG"}


def collect(games, jobs, workers):
    games.mkdir(exist_ok=True)
    paths = [games / f"{job[0]:05d}.json" for job in jobs]
    pending = [(j, p) for j, p in zip(jobs, paths, strict=True) if not p.is_file()]
    done = len(jobs) - len(pending)
    print(f"Games: {done}/{len(jobs)}", flush=True)
    with ProcessPoolExecutor(workers, initializer=ab.init_worker, initargs=(EARLY_CRITIC,)) as pool:
        for start in range(0, len(pending), workers):
            batch = {pool.submit(one_game, job): path for job, path in pending[start:start + workers]}
            for future in as_completed(batch):
                write(batch[future], future.result())
                done += 1
                print(f"Games: {done}/{len(jobs)} ({done / len(jobs):.1%})", flush=True)
    rows = [read(path) for path in paths]
    if [(r["index"], r["seed"]) for r in rows] != [(j[0], j[1]) for j in jobs]:
        raise ValueError("The saved games do not match the fixed seed manifest")
    return [row["root"] for row in rows if row["root"] is not None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Worker count must be positive")
    out = (args.out_dir or (OUT.with_name(OUT.name + "_smoke") if args.smoke else OUT)).resolve()
    if args.status:
        if (out / "protocol.json").is_file():
            status(out)
        else:
            print(f"Run has not started | {out}", flush=True)
        return
    manifest = plan(args.smoke)
    if args.resume:
        if read(out / "protocol.json") != manifest:
            raise ValueError("The locked protocol changed")
        if (out / "report.json").is_file():
            status(out)
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "protocol.json", manifest)
    print(f"Output: {out}", flush=True)
    started = time.monotonic()
    roots = collect(out / "games", manifest["jobs"], args.workers)
    if not roots:
        raise ValueError("The panel had no shop immediately before the Ante 4 boss")
    worlds = [seed for r in roots for key in ("discovery_seeds", "confirmation_seeds") for seed in r[key]]
    if len(set(worlds)) != len(worlds):
        raise ValueError("A simulation seed was reused across roots or splits")
    write(out / "report.json", {"protocol_sha256": sha256(out / "protocol.json"), "smoke": args.smoke,
                                "games": len(manifest["jobs"]), "shops": len(roots), "sampled_worlds": len(worlds),
                                "shops_with_an_upgrade": sum(len(r["options"]) > 1 for r in roots),
                                "duplicates_removed": sum(r["duplicates_removed"] for r in roots),
                                "summary": summarize(roots), "elapsed_seconds": time.monotonic() - started})
    status(out)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Completed games are preserved. Resume with --resume.", flush=True)
        raise SystemExit(130) from None
