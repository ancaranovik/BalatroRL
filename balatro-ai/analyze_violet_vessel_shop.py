"""Compare late-shop upgrades against keeping the build before Violet Vessel."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import torch
from jackdaw.core import random_seed
from jackdaw.env import ActionType as A

import evaluate_shop_swap_critic as ab
from analyze_ante_bottleneck import resources
from analyze_counterfactual import action_key, checked_step, clone_env, enumerate_actions
from analyze_shop_critic_ante8 import RUN as AB_RUN, OUTPUT as ANTE8_AUDIT
from run_b433 import read, write
from shop_future_sampling import public_signature, sample_shop_future, shop_snapshot
from shop_replacement import compound_pairs
from train_b44 import sha256
from verify_shop_future_sampling import without_card_ids


BOSS = "bl_final_vessel"
CAP = 4
DIRECT = {A.BuyCard, A.BuyAndUse, A.RedeemVoucher, A.OpenBooster, A.UseConsumable}
ANTE_CHANGING = {"v_hieroglyph", "v_petroglyph"}
OUT = ab.RUNS / "analysis_violet_vessel_shop"


@dataclass(frozen=True)
class Option:
    kind: str
    label: dict
    moves: tuple


def named_card(env, action):
    area = env._state.actions.entity_area(action.action_type)
    cards = env.player_view["shop"][area.removeprefix("shop_")] if area.startswith("shop_") else env.player_view[area]
    return cards[action.entity_target]


def options_for(root, rng):
    directs = []
    for decision in enumerate_actions(root._state.actions):
        if decision.action_type not in DIRECT:
            continue
        card = named_card(root, decision)
        if card.get("key") in ANTE_CHANGING:
            continue
        kind = decision.action_type.name
        directs.append(Option(kind, {"kind": kind, "item": card.get("key"), "cost": card.get("cost")},
                              (action_key(decision),)))
    view = root.player_view
    swaps = []
    for i, j in compound_pairs(view, root._state.actions):
        old, new = view["jokers"][i], view["shop"]["jokers"][j]
        swaps.append(Option("swap", {"kind": "swap", "sell": old["key"], "buy": new["key"],
                                    "sell_cost": old["sell_cost"], "buy_cost": new["cost"]},
                            (("SellJoker", i, None), ("BuyCard", j, None))))

    def sample(items):
        indices = sorted(rng.sample(range(len(items)), min(CAP, len(items))))
        return [items[i] for i in indices]

    return [Option("keep", {"kind": "keep"}, ()), *sample(directs), *sample(swaps)], len(directs), len(swaps)


def capture_root(arm, seed, index, expected):
    pending = root = None

    def observe(env, decision):
        nonlocal pending, root
        view = env.player_view
        ante = view["game"]["ante"]
        slot = view["game"]["blind_on_deck"]
        if (decision.action_type == A.NextRound and ante == 8 and view["blinds"]["Boss"]["key"] == BOSS):
            pending = clone_env(env)
        result = checked_step(env, decision)
        if decision.action_type in (A.SelectBlind, A.SkipBlind):
            if (pending is not None and ante == 8 and slot == "Boss" and decision.action_type == A.SelectBlind
                    and (env.player_view["blind"] or {}).get("key") == BOSS and root is None):
                root = pending
            pending = None
        return result

    with patch.object(ab.cf, "checked_step", observe):
        replay = ab.play(arm, seed, index)
    if replay != expected:
        raise RuntimeError(f"The source game did not replay exactly: {arm} {seed}")
    return root


def act(env, action, entity=None, cards=None):
    decision = env._state.actions.make_decision(action, entity_target=entity, card_target=cards)
    return checked_step(env, decision)


def canonical_shop(root):
    branch = clone_env(root)
    branch._game.replace_state(shop_snapshot(root))
    state = branch._read({"game": branch._game}, None)
    branch._state = replace(state, observation=replace(
        state.observation, reorder_context=root._state.observation.reorder_context))
    if (root._game.state_hash() != branch._game.state_hash()
            or without_card_ids(root.player_view) != without_card_ids(branch.player_view)
            or public_signature(root) != public_signature(branch)):
        raise RuntimeError("The no-op snapshot changed the shop or its legal decisions")
    return branch, root.player_view != branch.player_view


def trial(world, option):
    env = clone_env(world)
    offer_id = None
    if option.kind == "swap":
        target = option.moves[1][1]
        offer_id = env.player_view["shop"]["jokers"][target]["id"]
    for name, entity, cards in option.moves:
        if name == "BuyCard" and offer_id is not None and env.player_view["shop"]["jokers"][entity]["id"] != offer_id:
            raise RuntimeError("The proposed purchase changed after the sale")
        result = act(env, A[name], entity, cards)
        if result.terminated or result.truncated:
            raise RuntimeError("A shop action ended the game before the boss")
    if option.kind == "OpenBooster":
        while env.player_view["phase"] == "pack_opening":
            decision = ab.cf.MODEL.act([env._state], deterministic=True).decisions[0]
            result = checked_step(env, decision)
            if result.terminated or result.truncated:
                raise RuntimeError("The pack closed the game before the boss")
    if env.player_view["phase"] != "shop":
        raise RuntimeError("Expected the upgrade to return to the same shop")
    act(env, A.NextRound)

    # Let the same frozen actor prepare for the blind and play observed cards.
    # The diagnostic stays on the publicly displayed Violet Vessel.
    points = 0.
    boss_started = False
    while True:
        decision = ab.cf.MODEL.act([env._state], deterministic=True).decisions[0]
        if decision.action_type == A.RerollBoss:
            decision = env._state.actions.make_decision(A.SelectBlind)
        result = checked_step(env, decision)
        if decision.action_type == A.SelectBlind:
            if (env.player_view["blind"] or {}).get("key") != BOSS:
                raise RuntimeError("An upgrade changed the target boss")
            boss_started = True
        if decision.action_type == A.PlayHand and boss_started:
            points += float(env.player_view["last_score"]["total"])
        if result.terminated or result.truncated or result.hands_used_on_clear is not None:
            return {"won": result.won, "points": points, "truncated": result.truncated and not result.terminated}


def scenarios(key, count):
    rng = random.Random(f"violet-vessel-v1:{key}")
    seeds = [random_seed(rng) for _ in range(count)]
    if len(set(seeds)) != count:
        raise RuntimeError("Duplicate scenario seed within this bank")
    return seeds


@torch.inference_mode()
def inspect_root(job):
    index, seed, arm, expected, world_count, bank_namespace = job
    root = capture_root(arm, seed, index, expected)
    result = {"seed": seed, "arm": arm, "root": None}
    if root is None:
        return result
    key = f"{seed}:{arm}"
    original = root
    root, reassigned_ids = canonical_shop(root)
    options, direct_count, swap_count = options_for(root, random.Random(f"violet-options-v1:{key}"))
    if reassigned_ids and trial(original, options[0]) != trial(root, options[0]):
        raise RuntimeError("Restoring tracking IDs affected a natural continuation")
    discovery_seeds = scenarios(f"{bank_namespace}:{key}:discovery", world_count)
    confirm_seeds = scenarios(f"{bank_namespace}:{key}:confirmation", world_count)
    if set(discovery_seeds).intersection(confirm_seeds):
        raise RuntimeError("Scenario banks overlap")
    discovery = [[trial(sample, option) for option in options]
                 for s in discovery_seeds for sample in (sample_shop_future(root, s),)]
    counts = [sum(row[i]["won"] for row in discovery) for i in range(len(options))]
    chosen = max(range(len(options)), key=counts.__getitem__)
    confirmation = []
    for s in confirm_seeds:
        world = sample_shop_future(root, s)
        hold = trial(world, options[0])
        selected = trial(world, options[chosen]) if chosen else hold
        confirmation.append({"hold": hold, "selected": selected})
    view = root.player_view
    result["root"] = {"shop_step": root._env.episode_length, "target": view["blinds"]["Boss"]["chips"],
                      "build": resources(view), "direct_offers": direct_count, "swap_pairs": swap_count,
                      "tracking_ids_reassigned": reassigned_ids,
                      "options": [o.label for o in options], "chosen": chosen,
                      "discovery_seeds": discovery_seeds, "confirmation_seeds": confirm_seeds,
                      "discovery": discovery, "discovery_wins": counts, "confirmation": confirmation}
    return result


def summarize(records):
    roots = [r for r in records if r["root"] is not None]
    if not roots:
        raise ValueError("No replay had a usable shop immediately before Violet Vessel")
    all_worlds = [s for r in roots for bank in ("discovery_seeds", "confirmation_seeds") for s in r["root"][bank]]
    if len(all_worlds) != len(set(all_worlds)):
        raise ValueError("Simulator world seeds overlap across shops")
    by_seed = defaultdict(list)
    selections, changed_roots = Counter(), Counter()
    for row in roots:
        root = row["root"]
        kind = root["options"][root["chosen"]]["kind"]
        selections[kind] += 1
        paired = np.array([[s["hold"]["won"], s["selected"]["won"]] for s in root["confirmation"]], dtype=float)
        if kind != "keep":
            changed_roots[int(np.sign((paired[:, 1] - paired[:, 0]).mean()))] += 1
        by_seed[row["seed"]].append(paired.mean(0))
    values = np.array([np.mean(rows, axis=0) for rows in by_seed.values()])
    delta = values[:, 1] - values[:, 0]
    indices = np.random.default_rng(47520).integers(len(delta), size=(10000, len(delta)))
    return {"nominated_arm_runs": len(records), "shop_roots": len(roots), "independent_original_seeds": len(by_seed),
            "roots_with_at_least_one_upgrade": sum(len(r["root"]["options"]) > 1 for r in roots),
            "selected_action_types": dict(selections), "changed_roots_by_confirmation_sign": dict(changed_roots),
            "hold_win_rate": float(values[:, 0].mean()), "selected_win_rate": float(values[:, 1].mean()),
            "win_rate_delta": float(delta.mean()), "ci95_paired_by_original_seed": np.quantile(delta[indices].mean(1), [.025, .975]).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("Worker count must be positive")
    out = args.out_dir or (OUT.with_name(OUT.name + "_smoke_v3") if args.smoke else OUT)
    audit_path = ANTE8_AUDIT / "report.json"
    audit = read(audit_path)
    report_path = AB_RUN / "report.json"
    if sha256(report_path) != audit["source_report_sha256"]:
        raise ValueError("The Ante 8 audit and original panel differ")
    parent = read(AB_RUN / "protocol.json")
    critic_path = ab.OFFLINE_RUN / "critics.pt"
    actual = {"source_sha256": sha256(ab.SOURCE), "critic_sha256": sha256(critic_path),
              "evaluator_sha256": sha256(Path(ab.__file__))}
    if (actual["source_sha256"] != parent["source_sha256"] or actual["critic_sha256"] != parent["critic_sha256"]
            or actual["evaluator_sha256"] != parent["script_sha256"]):
        raise ValueError("The frozen checkpoints or A/B evaluator changed")
    positions = {seed: i for i, seed in enumerate(parent["seeds"])}
    world_count = 2 if args.smoke else 48
    bank_namespace = "smoke-v3" if args.smoke else "full-v1"
    nominated = [(row["seed"], arm) for row in audit["games"] for arm, entry in row["arms"].items()
                 if any(b["ante"] == 8 and b["key"] == BOSS for b in entry["blinds"])]
    plan = {**actual, "audit_sha256": sha256(audit_path), "script_sha256": sha256(Path(__file__)),
            "sampler_sha256": sha256(Path(__file__).with_name("shop_future_sampling.py")),
            "worlds_per_bank": world_count, "action_cap_per_group": CAP, "nominated": [list(v) for v in nominated],
            "bank_namespace": bank_namespace,
            "scope": "Previously observed Violet Vessel games; new synthetic future banks per shop.",
            "selection": "Maximum discovery wins; keep on a tie with keep.",
            "primary_metric": "Confirmation boss wins, discovery-selected upgrade minus keep, weighted by original seed."}
    if args.resume:
        if read(out / "protocol.json") != plan:
            raise ValueError("The locked experiment changed")
        if (out / "report.json").is_file():
            print(f"Complete | {out / 'report.json'}", flush=True)
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "protocol.json", plan)
    jobs = []
    for k, (seed, arm) in enumerate(nominated):
        index = positions[seed]
        if not (out / f"root_{k:03d}.json").is_file():
            source = read(AB_RUN / "games" / f"{index:05d}.json")
            jobs.append((k, (index, seed, arm, source["arms"][arm], world_count, bank_namespace)))
    offset = len(nominated) - len(jobs)
    print(f"Shop runs: {offset}/{len(nominated)} | {world_count} worlds per bank", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=ab.init_worker, initargs=(critic_path,)) as pool:
        size = args.workers * 2
        for start in range(0, len(jobs), size):
            batch = jobs[start:start + size]
            for i, ((k, _), record) in enumerate(zip(batch, pool.map(inspect_root, [job for _, job in batch]), strict=True),
                                                   offset + start + 1):
                write(out / f"root_{k:03d}.json", record)
                print(f"Shop runs: {i}/{len(nominated)}", flush=True)
    records = [read(out / f"root_{k:03d}.json") for k in range(len(nominated))]
    if [(r["seed"], r["arm"]) for r in records] != nominated:
        raise ValueError("Saved roots differ from the locked nominations")
    write(out / "report.json", {"protocol_sha256": sha256(out / "protocol.json"), "smoke": args.smoke,
                               "summary": summarize(records)})
    print(f"Complete | {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Completed roots are preserved. Resume with --resume.", flush=True)
        raise SystemExit(130) from None
