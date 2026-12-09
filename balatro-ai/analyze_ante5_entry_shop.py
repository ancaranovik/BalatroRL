"""Diagnose Ante 5 scoring and test one upgrade at its entry shop."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path
import random
from statistics import median
import time
from unittest.mock import patch

import numpy as np
import torch
from jackdaw.env import ActionType as A

import analyze_ante4_boss_shop as base
from analyze_counterfactual import action_key, checked_step, clone_env
from analyze_shop_critic_ante8 import preview, resources
from analyze_violet_vessel_shop import CAP, canonical_shop, options_for, scenarios
from replay_recording import observation_digest
from run_b433 import read, write
from shop_future_sampling import sample_shop_future
from train_b44 import sha256


ab = base.ab
OUT = ab.RUNS / "analysis_ante5_entry_shop"
SMOKE_INDICES = (10, 3964, 56)


def prefix(seed, policy_index):
    config = ab.cf.CONFIG
    env = ab.FactoredEnvironment(back_keys=[config["deck"]], stakes=[config["stake"]],
                                 max_steps=config["max_steps"], information_mode=config["information_mode"],
                                 reward_fn=ab.ProgressReward())
    env.reset(seed=seed)
    rng = np.random.default_rng([ab.POLICY_RNG, policy_index])
    while True:
        view = env.player_view
        ante = view["game"]["ante"]
        if ante == 5:
            phase, slot = view["phase"], view["game"]["blind_on_deck"]
            if phase == "shop" and slot == "Small":
                return env, rng.bit_generator.state
            if phase == "blind_select":
                return None, None
        result = base.baseline_turn(env, rng)
        if result.terminated or result.truncated or result.ante >= 6:
            return None, None


def standard_diagnosis(root, rng_state):
    env = clone_env(root)
    rng = np.random.default_rng(0)
    rng.bit_generator.state = rng_state
    blinds, active, failure = [], None, None

    def observe(env, decision):
        nonlocal active, failure
        before = env.player_view
        ante = before["game"]["ante"]
        own_hand = ante == 5 and decision.action_type == A.PlayHand
        last_hand = own_hand and before["current_round"]["hands_left"] == 1
        saved = clone_env(env) if last_hand else None
        result = checked_step(env, decision)
        if ante != 5:
            return result
        after = env.player_view
        if decision.action_type == A.SelectBlind:
            blind = after["blind"]
            active = {"slot": before["game"]["blind_on_deck"], "key": blind["key"], "target": blind["chips"],
                      "build": resources(after), "plays": [], "discards": 0, "cleared": False}
            blinds.append(active)
        if active is not None and decision.action_type == A.Discard:
            active["discards"] += 1
        if own_hand:
            if active is None:
                raise RuntimeError("Scored an Ante 5 hand before recording the blind")
            score = after["last_score"]
            remaining = max(0, active["target"] - before["game"]["chips"])
            points = float(score["total"])
            active["plays"].append({"points": points, "hand": score["hand_type"], "remaining_target": remaining})
            if result.terminated and not result.won:
                check = {"status": "no_preview"}
                if saved is not None:
                    check = preview(saved, decision, {"points": points, "remaining_target": remaining})
                failure = {"slot": active["slot"], "key": active["key"],
                           "final_fraction": (before["game"]["chips"] + points) / active["target"],
                           "last_hand": check}
        if active is not None and result.hands_used_on_clear is not None:
            active["cleared"] = True
            active = None
        return result

    with patch.object(base, "checked_step", observe):
        while True:
            result = base.baseline_turn(env, rng)
            if result.ante >= 6 or result.terminated or result.truncated:
                break
    outcome = {"reached_ante5": True, "reached_ante6": result.ante >= 6,
               "truncated": result.truncated and not result.terminated}
    return outcome, {"blinds": blinds, "failure": failure, "final_ante": result.ante}


def trial(world, rng_state, option):
    # The common replay stops at Ante 6. Here every root has already reached Ante 5.
    outcome = base.continuation(world, rng_state, option)
    return {**outcome, "reached_ante5": True}


@torch.inference_mode()
def one_game(job):
    index, seed, policy_index, namespace, nd, nc = job
    env, rng_state = prefix(seed, policy_index)
    row = {"index": index, "seed": seed, "root": None}
    if env is None:
        return row
    root, changed_ids = canonical_shop(env)
    digest = observation_digest(root._state.observation)
    candidates, num_direct, num_swap = options_for(root, random.Random("ante5-entry-options-v1:" + digest))
    first_move = action_key(ab.cf.MODEL.act([root._state], deterministic=True).decisions[0])
    options = [base.STANDARD, *(o for o in candidates[1:] if o.moves != (first_move,))]
    natural_standard, diagnosis = standard_diagnosis(env, rng_state)
    if changed_ids or namespace == "smoke":
        if natural_standard != trial(root, rng_state, base.STANDARD):
            raise RuntimeError("Instrumented and plain natural standard continuations differ")
    if namespace == "smoke":
        source = read(base.SOURCE_RUN / "games" / f"{policy_index:05d}.json")
        expected = source["arms"]["critic"]
        if (seed != source["seed"] or 5 not in expected["reached_antes"]
                or natural_standard["reached_ante6"] != (6 in expected["reached_antes"])):
            raise RuntimeError("The natural continuation disagrees with the archived evaluator")

    key = f"ante5-entry-shop-v1:{namespace}:{seed}"
    discovery_seeds = scenarios(key + ":discovery", nd)
    confirmation_seeds = scenarios(key + ":confirmation", nc)
    start_hash = root._game.state_hash()
    discovery = []
    for world_seed in discovery_seeds:
        world = sample_shop_future(root, world_seed)
        initial = world._game.state_hash()
        discovery.append([trial(world, rng_state, option) for option in options])
        if world._game.state_hash() != initial:
            raise RuntimeError("A branch modified the shared discovery world")
    selected, totals = base.pick(discovery, len(options))
    confirmation = []
    for world_seed in confirmation_seeds:
        world = sample_shop_future(root, world_seed)
        initial = world._game.state_hash()
        standard = trial(world, rng_state, base.STANDARD)
        candidate = trial(world, rng_state, options[selected]) if selected else standard
        if world._game.state_hash() != initial:
            raise RuntimeError("A branch modified the shared confirmation world")
        confirmation.append({"standard": standard, "selected": candidate})
    natural_selected = trial(root, rng_state, options[selected]) if selected else natural_standard
    if root._game.state_hash() != start_hash:
        raise RuntimeError("A branch modified its shop snapshot")
    row["root"] = {"shop_step": root._env.episode_length, "observation_sha256": digest,
                   "entry": resources(root.player_view), "standard_diagnosis": diagnosis,
                   "standard_first_move": first_move, "direct_count": num_direct, "swap_count": num_swap,
                   "duplicates_removed": len(candidates) - len(options), "options": [o.label for o in options],
                   "moves": [o.moves for o in options], "selected": selected, "discovery_totals": totals,
                   "discovery_seeds": discovery_seeds, "confirmation_seeds": confirmation_seeds, "discovery": discovery,
                   "confirmation": confirmation, "natural": [{"standard": natural_standard, "selected": natural_selected}]}
    return row


def summarize(roots):
    summary = base.summarize(roots)
    for bank in ("confirmation", "natural"):
        del summary[bank]["reached_ante5"]
        reach = summary[bank]["reached_ante6"]
        counts = Counter()
        for root in roots:
            for pair in root[bank]:
                a, b = (pair[arm]["reached_ante6"] for arm in base.ARMS)
                counts["rescued"] += not a and b
                counts["harmed"] += a and not b
        reach["rescued_pairs"] = counts["rescued"]
        reach["harmed_pairs"] = counts["harmed"]

    diagnosis = {}
    for label, reached in (("reached_ante6", True), ("did_not_reach_ante6", False)):
        group = [r for r in roots if r["natural"][0]["standard"]["reached_ante6"] == reached]
        first = [next(b for b in r["standard_diagnosis"]["blinds"] if b["plays"]) for r in group
                 if any(b["plays"] for b in r["standard_diagnosis"]["blinds"])]
        ratios = [b["plays"][0]["points"] / b["target"] for b in first]
        diagnosis[label] = {"shops": len(group), "first_hand_count": len(first),
                            "median_first_hand_target_fraction": median(ratios) if ratios else None,
                            "first_played_blind_slots": dict(Counter(b["slot"] for b in first)),
                            "median_entry_cash": median(r["entry"]["money"] for r in group) if group else None}
    failures = [r["standard_diagnosis"]["failure"] for r in roots if r["standard_diagnosis"]["failure"]]
    exact = [f for f in failures if f["last_hand"]["status"] == "matched"]
    diagnosis["failures"] = {"by_blind": dict(Counter(f["slot"] for f in failures)),
                             "last_hand_previews_matched": len(exact),
                             "last_hand_could_not_clear": sum(not f["last_hand"]["can_clear_now"] for f in exact),
                             "last_hand_could_clear": sum(f["last_hand"]["can_clear_now"] for f in exact),
                             "preview_status": dict(Counter(f["last_hand"]["status"] for f in failures))}
    summary["standard_natural_diagnosis"] = diagnosis
    return summary


def plan(smoke):
    archive_path = base.SOURCE_RUN / "protocol.json"
    earlier_path = base.OUT / "protocol.json"
    archive, earlier = read(archive_path), read(earlier_path)
    hashes = {"source_sha256": sha256(ab.SOURCE), "critic_sha256": sha256(base.EARLY_CRITIC),
              "script_sha256": sha256(Path(ab.__file__))}
    if any(archive[k] != expected for k, expected in hashes.items()) or earlier["checkpoints"] != hashes:
        raise ValueError("The frozen Shop Credit baseline or its evaluator changed")
    if smoke:
        jobs = [[i, archive["seeds"][j], j, "smoke", 2, 3] for i, j in enumerate(SMOKE_INDICES)]
    else:
        jobs = [[i, f"ANTE5_ENTRYSHOP_V1_EVAL_{i:08d}", i, "full", 8, 16] for i in range(384)]
        excluded = set(archive["seeds"]) | {job[1] for job in earlier["jobs"]}
        if excluded.intersection(job[1] for job in jobs):
            raise ValueError("The new bank includes an earlier experiment seed")
    modules = (Path(__file__).name, Path(base.__file__).name, "analyze_shop_critic_ante8.py",
               "analyze_violet_vessel_shop.py", "shop_future_sampling.py", "shop_swap_critic.py",
               "run_shop_swap_critic.py", "shop_replacement.py", "actor_critic.py", "factored_environment.py")
    return {"jobs": jobs, "smoke": smoke, "checkpoints": hashes,
            "reference_protocol_sha256": sha256(archive_path), "ante4_protocol_sha256": sha256(earlier_path),
            "implementation": {f: sha256(Path(__file__).with_name(f)) for f in modules},
            "jackdaw": version("jackdaw"), "torch": str(torch.__version__), "action_cap_per_group": CAP,
            "root_rule": "first Ante 5 shop before entering blind selection",
            "selection_rule": "most discovery reaches to Ante 6; use standard on ties",
            "primary_metric": "sampled confirmation reach of Ante 6, discovery-selected upgrade minus standard",
            "secondary_metrics": ["original RNG reach of Ante 6", "paired rescues and harms", "natural baseline scoring"]}


def collect(out, jobs, workers):
    games = out / "games"
    games.mkdir(exist_ok=True)
    paths = [games / f"{j[0]:05d}.json" for j in jobs]
    pending = [(job, path) for job, path in zip(jobs, paths, strict=True) if not path.is_file()]
    done = len(jobs) - len(pending)
    print(f"Games: {done}/{len(jobs)} | {out}", flush=True)
    with ProcessPoolExecutor(workers, initializer=ab.init_worker, initargs=(base.EARLY_CRITIC,)) as pool:
        for start in range(0, len(pending), workers):
            futures = {pool.submit(one_game, job): path for job, path in pending[start:start + workers]}
            for future in as_completed(futures):
                write(futures[future], future.result())
                done += 1
                print(f"Games: {done}/{len(jobs)} ({done / len(jobs):.1%})", flush=True)
    rows = [read(path) for path in paths]
    if [(r["index"], r["seed"]) for r in rows] != [(j[0], j[1]) for j in jobs]:
        raise ValueError("Saved games do not match the fixed seed manifest")
    return [r["root"] for r in rows if r["root"] is not None]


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
            base.status(out)
        else:
            print(f"Run has not started | {out}", flush=True)
        return
    protocol = plan(args.smoke)
    if args.resume:
        if read(out / "protocol.json") != protocol:
            raise ValueError("The locked protocol changed")
        if (out / "report.json").is_file():
            base.status(out)
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "protocol.json", protocol)
    started = time.monotonic()
    roots = collect(out, protocol["jobs"], args.workers)
    if not roots:
        raise ValueError("No shop at entry to Ante 5 was found")
    worlds = [s for r in roots for split in ("discovery_seeds", "confirmation_seeds") for s in r[split]]
    if len(set(worlds)) != len(worlds):
        raise ValueError("A simulation seed was reused")
    write(out / "report.json", {"protocol_sha256": sha256(out / "protocol.json"), "smoke": args.smoke,
                                "games": len(protocol["jobs"]), "shops": len(roots), "sampled_worlds": len(worlds),
                                "shops_with_an_upgrade": sum(len(r["options"]) > 1 for r in roots),
                                "duplicates_removed": sum(r["duplicates_removed"] for r in roots),
                                "summary": summarize(roots), "elapsed_seconds": time.monotonic() - started})
    base.status(out)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Completed games are preserved. Resume with --resume.", flush=True)
        raise SystemExit(130) from None
