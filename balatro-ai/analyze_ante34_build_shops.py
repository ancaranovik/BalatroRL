"""Compare single upgrades at the first Ante 3 and Ante 4 shops on paired seeds."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import random
from statistics import median
import time
from unittest.mock import patch

import numpy as np
import torch
from jackdaw.env import ActionType as A

import analyze_ante4_boss_shop as base
import run_ante5_swap_delta_critic as runner
from analyze_counterfactual import action_key, checked_step, clone_env, enumerate_actions
from analyze_shop_critic_ante8 import resources
from analyze_violet_vessel_shop import CAP, Option, canonical_shop, named_card, options_for, scenarios
from observation_encoder import CENTERS
from replay_recording import observation_digest
from run_ante5_swap_diversity import loses_only_joker_shake
from run_b433 import read, write
from shop_future_sampling import sample_shop_future
from train_b44 import sha256


ab = base.ab
OUT = ab.RUNS / "analysis_ante34_build_shops"
ANTES = (3, 4)
METRICS = ("reached_ante5", "reached_ante6", "truncated")
SMOKE_INDICES = (10, 3964, 56)


def trace_baseline(seed, policy_index):
    config = ab.cf.CONFIG
    env = ab.FactoredEnvironment(back_keys=[config["deck"]], stakes=[config["stake"]],
                                 max_steps=config["max_steps"], information_mode=config["information_mode"],
                                 reward_fn=ab.ProgressReward())
    env.reset(seed=seed)
    rng = np.random.default_rng([ab.POLICY_RNG, policy_index])
    visited_shops, passed_entry, first_plays = {}, set(), {}
    active = None

    def observe(env, decision):
        nonlocal active
        before = env.player_view
        ante = before["game"]["ante"]
        result = checked_step(env, decision)
        after = env.player_view
        if decision.action_type == A.SelectBlind:
            active = (ante, before["game"]["blind_on_deck"])
        if decision.action_type == A.PlayHand and active is not None and active[0] in (3, 4, 5):
            key = f"{active[0]}_{active[1]}"
            if key not in first_plays:
                score = after["last_score"]
                first_plays[key] = {"points": float(score["total"]), "target": before["blind"]["chips"],
                                    "hand": score["hand_type"], "discards_left": before["current_round"]["discards_left"]}
        return result

    furthest = 1
    with patch.object(base, "checked_step", observe):
        while True:
            view = env.player_view
            ante, phase = view["game"]["ante"], view["phase"]
            if ante in ANTES and ante not in passed_entry:
                if phase == "shop" and view["game"]["blind_on_deck"] == "Small":
                    visited_shops[ante] = (clone_env(env), rng.bit_generator.state)
                    passed_entry.add(ante)
                elif phase == "blind_select":
                    passed_entry.add(ante)
            result = base.baseline_turn(env, rng)
            furthest = max(furthest, result.ante)
            if furthest >= 6 or result.terminated or result.truncated:
                break
    outcome = {"reached_ante5": furthest >= 5, "reached_ante6": furthest >= 6,
               "truncated": result.truncated and not result.terminated}
    return outcome, visited_shops, first_plays


def candidates(root):
    digest = observation_digest(root._state.observation)
    rng = random.Random("ante34-build-options-v1:" + digest)
    options, _, _ = options_for(root, rng)
    first = action_key(ab.cf.MODEL.act([root._state], deterministic=True).decisions[0])
    upgrades = [o for o in options[1:] if o.moves != (first,)]
    # Give an available immediate hand upgrade a place if the capped sample omitted all of them.
    if not any(o.kind in {"BuyAndUse", "UseConsumable"} and CENTERS.get(o.label["item"], {}).get("set") == "Planet"
               for o in upgrades):
        planets = []
        for decision in enumerate_actions(root._state.actions):
            if decision.action_type not in (A.BuyAndUse, A.UseConsumable) or action_key(decision) == first:
                continue
            card = named_card(root, decision)
            if CENTERS.get(card["key"], {}).get("set") == "Planet":
                kind = decision.action_type.name
                planets.append(Option(kind, {"kind": kind, "item": card["key"], "cost": card.get("cost")},
                                      (action_key(decision),)))
        if planets:
            upgrades.append(rng.choice(planets))
    return digest, [base.STANDARD, *upgrades]


def paired_world(world, rng_state, options):
    start = world._game.state_hash()
    outcomes = [base.continuation(world, rng_state, option) for option in options]
    if world._game.state_hash() != start:
        raise RuntimeError("A continuation changed its shared starting world")
    return outcomes


def compare_shop(env, rng_state, standard, key, sizes, smoke):
    try:
        root, changed = canonical_shop(env)
    except RuntimeError as exc:
        if str(exc) != "The no-op snapshot changed the shop or its legal decisions" or not loses_only_joker_shake(env):
            raise
        return {"snapshot_exclusion": "unsaved_joker_shake"}
    digest, options = candidates(root)
    if changed or smoke:
        if base.continuation(root, rng_state, base.STANDARD) != standard:
            raise RuntimeError("Baseline replay at the sampled shop disagrees with the original RNG")
    nd, nc = sizes
    dseeds, cseeds = scenarios(key + ":discovery", nd), scenarios(key + ":confirmation", nc)
    discovery = [paired_world(sample_shop_future(root, s), rng_state, options) for s in dseeds]
    selected, totals = base.pick(discovery, len(options))
    confirmation = []
    for s in cseeds:
        world = sample_shop_future(root, s)
        outcomes = paired_world(world, rng_state, [base.STANDARD, options[selected]] if selected else [base.STANDARD])
        confirmation.append({"standard": outcomes[0], "selected": outcomes[-1]})
    original = base.continuation(env, rng_state, options[selected]) if selected else standard
    return {"observation_sha256": digest, "shop_step": env._env.episode_length,
            "options": [o.label for o in options], "moves": [o.moves for o in options], "selected": selected,
            "discovery_seeds": dseeds, "confirmation_seeds": cseeds, "discovery_totals": totals,
            "discovery": discovery, "confirmation": confirmation, "natural": [{"standard": standard, "selected": original}]}


@torch.inference_mode()
def one_game(job):
    index, seed, policy_index, namespace, nd, nc = job
    standard, roots, first_plays = trace_baseline(seed, policy_index)
    smoke = namespace == "smoke"
    if smoke:
        archived = read(base.SOURCE_RUN / "games" / f"{policy_index:05d}.json")
        arm = archived["arms"]["critic"]
        if (archived["seed"] != seed or [standard[k] for k in METRICS[:2]] !=
                [a in arm["reached_antes"] for a in (5, 6)] or standard["truncated"]):
            raise RuntimeError("Natural baseline did not reproduce archived outcomes")
    entry, comparisons = {}, {}
    for ante, (env, rng) in roots.items():
        key = str(ante)
        entry[key] = resources(env.player_view)
        comparisons[key] = compare_shop(env, rng, standard, f"ante34-build-v1:{namespace}:{seed}:{ante}", (nd, nc), smoke)
    return {"index": index, "seed": seed, "standard": standard,
            "entry": entry, "baseline_first_plays": first_plays, "comparisons": comparisons}


def natural_all(rows):
    draws = np.random.default_rng(45021).integers(len(rows), size=(10000, len(rows)))
    arms = ("standard", "shop_ante3", "shop_ante4")
    outcomes = []
    for row in rows:
        values = [row["standard"]]
        for ante in ANTES:
            shop = row["comparisons"].get(str(ante), {})
            values.append(shop["natural"][0]["selected"] if "natural" in shop else values[0])
        outcomes.append(values)
    result = {}
    for metric in METRICS:
        n = np.asarray([[a[metric] for a in game] for game in outcomes], dtype=int)
        paired = {}
        for i, j in ((0, 1), (0, 2), (2, 1)):
            d = n[:, j] - n[:, i]
            paired[f"{arms[j]}_minus_{arms[i]}"] = {
                "delta": float(d.mean()), "ci95": np.quantile(d[draws].mean(1), [.025, .975]).tolist(),
                "games_improved": int((d > 0).sum()), "games_harmed": int((d < 0).sum())}
        result[metric] = {"counts": dict(zip(arms, n.sum(0).tolist(), strict=True)), "paired": paired}
    return result


def summarize(rows):
    shop_results, worlds = {}, []
    for ante in ANTES:
        key = str(ante)
        arrived = [r["comparisons"][key] for r in rows if key in r["comparisons"]]
        eligible = [r for r in arrived if "confirmation" in r]
        worlds.extend(s for r in eligible for k in ("discovery_seeds", "confirmation_seeds") for s in r[k])
        shop_results[key] = {"entry_shops": len(arrived), "exact_snapshot_shops": len(eligible),
                             "snapshot_exclusions": len(arrived) - len(eligible),
                             "with_alternatives": sum(len(r["options"]) > 1 for r in eligible),
                             "results": base.summarize(eligible) if eligible else None}
    if len(worlds) != len(set(worlds)):
        raise ValueError("A simulated future was reused")
    diagnostics = {}
    for label, reached in (("stopped_in_ante5", False), ("reached_ante6", True)):
        group = [r for r in rows if r["standard"]["reached_ante5"] and not r["standard"]["truncated"]
                 and r["standard"]["reached_ante6"] == reached]
        ratios = defaultdict(list)
        for row in group:
            for key, trace in row["baseline_first_plays"].items():
                ratios[key].append(trace["points"] / trace["target"])
        diagnostics[label] = {"games": len(group), "first_hand_by_blind": {
            key: {"count": len(values), "median_fraction_of_target": median(values)} for key, values in sorted(ratios.items())}}
    return {"games": len(rows), "shops": shop_results, "unique_worlds": len(worlds),
            "natural_all_seeds": natural_all(rows), "baseline_score_diagnosis": diagnostics}


def plan(smoke):
    path = base.SOURCE_RUN / "protocol.json"
    source = read(path)
    hashes = {"source_sha256": sha256(ab.SOURCE), "critic_sha256": sha256(base.EARLY_CRITIC),
              "script_sha256": sha256(Path(ab.__file__))}
    if any(source[name] != h for name, h in hashes.items()):
        raise ValueError("The frozen baseline differs from the A/B reference")
    if smoke:
        jobs = [[i, source["seeds"][j], j, "smoke", 2, 3] for i, j in enumerate(SMOKE_INDICES)]
    else:
        jobs = [[i, f"ANTE34_BUILD_SHOPS_V1_{i:08d}", i, "full", 8, 16] for i in range(256)]
        if set(source["seeds"]).intersection(j[1] for j in jobs):
            raise ValueError("The independent panel reused an archived seed")
    modules = (Path(__file__).name, "analyze_ante4_boss_shop.py", "analyze_violet_vessel_shop.py",
               "shop_future_sampling.py", "run_ante5_swap_diversity.py", "observation_encoder.py")
    return {"jobs": jobs, "smoke": smoke, "checkpoints": hashes, "reference_protocol_sha256": sha256(path),
            "implementation": {f: sha256(Path(__file__).with_name(f)) for f in modules},
            "antes": list(ANTES), "candidate_cap_per_group": CAP, "extra_immediate_planet": 1,
            "primary": "paired reach of Ante 6 on all seeds under original RNG; each timing vs baseline",
            "secondary": "sampled confirmation paired reach of Ante 6 and Ante 5 by timing",
            "selection": "best discovery reach of Ante 6, tie by reach of Ante 5; retain baseline on Ante 6 tie",
            "snapshot_rule": "count but omit a shop when the snapshot loses only a visible Joker shake"}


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
    manifest_path = out / "protocol.json"
    if args.status:
        if manifest_path.is_file():
            base.status(out)
        else:
            print(f"Run has not started | {out}", flush=True)
        return
    p = plan(args.smoke)
    if args.resume:
        if read(manifest_path) != p:
            raise ValueError("The locked experiment protocol changed")
        if (out / "report.json").is_file():
            base.status(out)
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(manifest_path, p)
    started = time.monotonic()
    rows = runner.collect(out / "games", p["jobs"], one_game, args.workers, ab.init_worker, (base.EARLY_CRITIC,))
    write(out / "report.json", {"protocol_sha256": sha256(manifest_path), "smoke": args.smoke,
                                "summary": summarize(rows), "elapsed_seconds": time.monotonic() - started})
    base.status(out)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Completed games are preserved. Resume with --resume.", flush=True)
        raise SystemExit(130) from None
