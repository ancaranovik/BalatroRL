"""Test one earlier shop upgrade on paired continuations from Ante 6 or 7."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import torch
from jackdaw.env import ActionType as A

import evaluate_shop_swap_critic as ab
from analyze_counterfactual import checked_step, clone_env
from analyze_violet_vessel_shop import CAP, Option, act, canonical_shop, options_for, scenarios
from run_b433 import read, write
from shop_future_sampling import sample_shop_future
from train_b44 import sha256


SOURCE_RUN = ab.RUNS / "shop_swap_critic_ab_v1_12288"
SOURCE_AUDIT = ab.RUNS / "analysis_shop_critic_ante8" / "report.json"
OUT = ab.RUNS / "analysis_ante67_shop_upgrades"
METRICS = ("reached_ante8", "won", "three_blinds", "truncated")


class ShopFound(Exception):
    def __init__(self, root):
        super().__init__("Reached the announced shop")
        self.root = root


def first_shop(seed, index, ante):
    def observe(env, decision):
        view = env.player_view
        if view["phase"] == "shop" and view["game"]["ante"] == ante:
            raise ShopFound(clone_env(env))
        return checked_step(env, decision)

    with patch.object(ab.cf, "checked_step", observe):
        try:
            ab.play("critic", seed, index)
        except ShopFound as found:
            return found.root
    return None


def continuation(world, option):
    env = clone_env(world)
    start_blinds = env.blinds_beaten
    reached = False
    result = None
    offer_id = None
    if option.kind == "swap":
        offer_id = env.player_view["shop"]["jokers"][option.moves[1][1]]["id"]
    for action, entity, cards in option.moves:
        if result is not None and (result.terminated or result.truncated):
            raise RuntimeError("A shop action ended the game before its paired purchase")
        if action == "BuyCard" and offer_id is not None and env.player_view["shop"]["jokers"][entity]["id"] != offer_id:
            raise RuntimeError("The planned purchase changed after selling")
        result = act(env, A[action], entity, cards)
        reached |= result.ante >= 8
    while result is None or not (result.terminated or result.truncated):
        # The earlier critic only intervenes at Antes 2–5. From here, the
        # normal frozen actor sees only the current public observation.
        chosen = ab.cf.MODEL.act([env._state], deterministic=True).decisions[0]
        result = checked_step(env, chosen)
        reached |= result.ante >= 8
    extra = result.blinds_beaten - start_blinds
    return {"reached_ante8": reached, "won": result.won, "three_blinds": extra >= 3 or result.won,
            "truncated": result.truncated and not result.terminated, "ante": result.ante,
            "future_blinds": extra, "blinds": result.blinds_beaten}


@torch.inference_mode()
def one_game(job):
    number, seed, policy_index, ante, namespace, discovery_n, confirm_n = job
    env = first_shop(seed, policy_index, ante)
    record = {"seed": seed, "target_ante": ante, "index": number, "root": None}
    if env is None:
        return record
    root, reassigned = canonical_shop(env)
    key = f"ante67:{namespace}:{seed}:{ante}"
    options, num_direct, num_swap = options_for(root, random.Random(f"ante67-options:{key}"))
    standard = Option("standard", {"kind": "standard"}, ())
    options[0] = standard
    natural_standard = continuation(env, standard)
    if reassigned and natural_standard != continuation(root, standard):
        raise RuntimeError("The no-op snapshot changed a natural continuation")
    discovery_seeds = scenarios(key + ":discovery", discovery_n)
    confirmation_seeds = scenarios(key + ":confirmation", confirm_n)
    if set(discovery_seeds).intersection(confirmation_seeds):
        raise RuntimeError("The two independent world banks overlap")

    discovery = []
    for s in discovery_seeds:
        world = sample_shop_future(root, s)
        discovery.append([continuation(world, option) for option in options])
    successes = [sum(row[i]["reached_ante8"] for row in discovery) for i in range(len(options))]
    selected = max(range(len(options)), key=successes.__getitem__)

    confirmation = []
    for s in confirmation_seeds:
        world = sample_shop_future(root, s)
        control = continuation(world, standard)
        candidate = continuation(world, options[selected]) if selected else control
        confirmation.append({"standard": control, "selected": candidate})
    record["root"] = {"shop_step": root._env.episode_length, "tracking_ids_reassigned": reassigned,
                      "direct_count": num_direct, "swap_count": num_swap,
                      "options": [o.label for o in options], "selected": selected,
                      "discovery_seeds": discovery_seeds, "confirmation_seeds": confirmation_seeds,
                      "discovery": discovery, "discovery_reached_ante8": successes,
                      "confirmation": confirmation,
                      "natural": [{"standard": natural_standard,
                                   "selected": continuation(root, options[selected]) if selected else natural_standard}]}
    return record


def summaries(rows):
    results = {}
    groups = {"all": rows, **{str(ante): [row for row in rows if row["target_ante"] == ante] for ante in (6, 7)}}
    for key, group in groups.items():
        roots = [row["root"] for row in group if row["root"] is not None]
        counts = Counter(root["options"][root["selected"]]["kind"] for root in roots)
        entry = {"games": len(group), "shops": len(roots), "shops_with_an_upgrade": sum(len(r["options"]) > 1 for r in roots),
                 "selected_action_types": dict(counts)}
        if roots:
            indices = np.random.default_rng(47612).integers(len(roots), size=(10000, len(roots)))
            for panel in ("confirmation", "natural"):
                metrics = {}
                for metric in METRICS:
                    values = np.array([[np.mean([p[arm][metric] for p in root[panel]])
                                        for arm in ("standard", "selected")] for root in roots])
                    delta = values[:, 1] - values[:, 0]
                    metrics[metric] = {"standard_rate": float(values[:, 0].mean()), "selected_rate": float(values[:, 1].mean()),
                                       "delta": float(delta.mean()), "ci95": np.quantile(delta[indices].mean(1), [.025, .975]).tolist(),
                                       "shops_improved": int(np.count_nonzero(delta > 0)), "shops_harmed": int(np.count_nonzero(delta < 0))}
                entry[panel] = metrics
        results[key] = entry
    return results


def smoke_jobs(parent):
    positions = {seed: i for i, seed in enumerate(parent["seeds"])}
    seeds = [row["seed"] for row in read(SOURCE_AUDIT)["games"] if "critic" in row["arms"]][:6]
    return [[i, seed, positions[seed], ante, "smoke-v1", 2, 3]
            for i, (seed, ante) in enumerate(zip(seeds, (6, 7, 6, 7, 6, 7), strict=True))]


def status(out):
    plan = read(out / "protocol.json")
    print(f"Games: {len(list((out / 'games').glob('*.json')))}/{len(plan['jobs'])}", flush=True)
    if (out / "report.json").is_file():
        print(f"Complete | {out / 'report.json'}", flush=True)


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
        status(out)
        return
    parent = read(SOURCE_RUN / "protocol.json")
    critic = ab.OFFLINE_RUN / "critics.pt"
    snapshots = {"source_sha256": sha256(ab.SOURCE), "critic_sha256": sha256(critic), "script_sha256": sha256(Path(ab.__file__))}
    if any(parent[k] != v for k, v in snapshots.items()):
        raise ValueError("Shop Credit, the swap critic, or its natural evaluator changed")
    if args.smoke:
        jobs = smoke_jobs(parent)
    else:
        antes = [6] * 256 + [7] * 512
        jobs = [[i, f"SHOP67_UPGRADE_V1_ANTE{ante}_{i:08d}", i, ante, "full-v1", 16, 24]
                for i, ante in enumerate(antes)]
    seeds = [job[1] for job in jobs]
    if len(set(seeds)) != len(seeds) or (not args.smoke and set(seeds).intersection(parent["seeds"])):
        raise ValueError("Invalid game seed split")
    dependencies = (Path(__file__).name, "shop_future_sampling.py", "analyze_violet_vessel_shop.py")
    plan = {"checkpoint_hashes": snapshots, "jobs": jobs, "smoke": args.smoke,
            "implementation": {f: sha256(Path(__file__).with_name(f)) for f in dependencies},
            "action_cap_per_group": CAP, "root_rule": "first shop entry at the assigned ante on a natural game",
            "primary_metric": "confirmation reach Ante 8, discovery-selected upgrade minus standard",
            "selection_rule": "maximize discovery reaches to Ante 8; keep the standard policy on ties",
            "outcome_rule": "continue to natural victory, loss or timeout; draws may lead to any final boss"}
    if args.resume:
        if read(out / "protocol.json") != plan:
            raise ValueError("The locked research protocol changed")
        if (out / "report.json").is_file():
            status(out)
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "protocol.json", plan)
    games = out / "games"
    games.mkdir(exist_ok=True)
    pending = [job for job in jobs if not (games / f"{job[0]:05d}.json").is_file()]
    offset = len(jobs) - len(pending)
    print(f"Games: {offset}/{len(jobs)} | {out}", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=ab.init_worker, initargs=(critic,)) as pool:
        size = args.workers * 2
        for start in range(0, len(pending), size):
            batch = pending[start:start + size]
            for done, (job, row) in enumerate(zip(batch, pool.map(one_game, batch), strict=True), offset + start + 1):
                write(games / f"{job[0]:05d}.json", row)
                if done % 4 == 0 or done == len(jobs):
                    print(f"Games: {done}/{len(jobs)} ({done / len(jobs):.1%})", flush=True)
    rows = [read(games / f"{job[0]:05d}.json") for job in jobs]
    if [(row["seed"], row["target_ante"]) for row in rows] != [(j[1], j[3]) for j in jobs]:
        raise ValueError("One or more saved games do not match the fixed panel")
    worlds = [s for row in rows if (r := row["root"]) for key in ("discovery_seeds", "confirmation_seeds") for s in r[key]]
    if len(set(worlds)) != len(worlds):
        raise ValueError("World seeds were reused across shop roots")
    result = summaries(rows)
    if not result["all"]["shops"]:
        raise ValueError("The panel contained no assigned shops")
    write(out / "report.json", {"protocol_sha256": sha256(out / "protocol.json"), "smoke": args.smoke, "summary": result})
    print(f"Complete | {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Completed games are preserved. Resume with --resume.", flush=True)
        raise SystemExit(130) from None
