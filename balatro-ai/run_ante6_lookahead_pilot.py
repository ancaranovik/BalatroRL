"""Test adding public lookahead to every Ante 6 blind, through Ante 7."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch

import run_boss_lookahead_full_ab as full
from analyze_counterfactual import checked_step, clone_env
from replay_recording import observation_digest
from run_b433 import read, write
from train_b44 import sha256


pilot, v3, ab = full.pilot, full.v3, full.ab
ANTE, TARGET = 6, 7
BLINDS = ("Small", "Big", "Boss")
PAIRS = 512
MIN_EFFECT = .02
RUN = "ante6_lookahead_pilot_v1"
SEED_PREFIX = "BLINDLOOKAHEAD_ANTE6_ALL_PILOT_20261207"


def ante6_hand(view):
    return view["phase"] == "selecting_hand" and view["game"]["ante"] == ANTE


def turn(env, rng, *, extend):
    view = env.player_view
    if pilot.boss_scope(view) or (extend and ante6_hand(view)):
        decision, info = v3.plan_move(v3.PublicDecision.read(env))
        return checked_step(env, decision), info
    return v3.previous.base.baseline_turn(env, rng), None


def outcome(reached, result, blinds):
    return {"reached_7": reached, "truncated": bool(result.truncated and not result.terminated), "blinds": blinds}


def finish_arm(env, rng, *, extend):
    active, blinds = None, []
    while True:
        view = env.player_view
        in_scope = ante6_hand(view)
        if in_scope and active is None:
            active = {"blind": view["game"]["blind_on_deck"], "key": view["blind"]["key"],
                      "choices": 0, "searched": 0, "deviations": 0, "fallback": Counter()}
            blinds.append(active)
        result, info = turn(env, rng, extend=extend)
        if in_scope and info is not None:
            active["choices"] += 1
            active["searched"] += int(info["searched"])
            active["deviations"] += int(info["deviated"])
            if "fallback" in info:
                active["fallback"][info["fallback"]] += 1
        cleared = result.hands_used_on_clear is not None
        ended = pilot.finished(result, TARGET)
        if active is not None and (cleared or ended):
            active["cleared"] = cleared
            active = None
        if ended:
            return outcome(result.ante >= TARGET, result, blinds)


@torch.inference_mode()
def play_pair(job):
    index, seed, policy_index = job
    started = time.monotonic()
    config = ab.cf.CONFIG
    env = v3.BlindEnvironment(back_keys=[config["deck"]], stakes=[config["stake"]],
                              max_steps=config["max_steps"], information_mode=config["information_mode"])
    env.reset(seed=seed)
    rng = np.random.default_rng([ab.POLICY_RNG, policy_index])
    reached_6 = False
    row = {"index": index, "seed": seed, "first_ante6_hand_sha256": None}
    while not ante6_hand(env.player_view):
        result, _ = turn(env, rng, extend=False)
        reached_6 |= result.ante == ANTE
        if pilot.finished(result, TARGET):
            shared = outcome(result.ante >= TARGET, result, [])
            return {**row, "reached_6": reached_6, "control": shared, "lookahead": shared,
                    "seconds": time.monotonic() - started}

    row["first_ante6_hand_sha256"] = observation_digest(env._state.observation)
    control_rng = np.random.default_rng(0)
    control_rng.bit_generator.state = rng.bit_generator.state
    control = finish_arm(clone_env(env), control_rng, extend=False)
    search = finish_arm(env, rng, extend=True)
    return {**row, "reached_6": True, "control": control, "lookahead": search,
            "seconds": time.monotonic() - started}


def paired_reach(rows):
    if not rows:
        return None
    return full.paired_endpoint([r["control"]["reached_7"] for r in rows],
                                [r["lookahead"]["reached_7"] for r in rows])


def summarize(rows, smoke):
    primary = paired_reach(rows)
    reached = [r for r in rows if r["reached_6"]]
    by_blind = {}
    for blind in BLINDS:
        counts, fallback = Counter(), Counter()
        for row in reached:
            for arm in ("control", "lookahead"):
                for b in row[arm]["blinds"]:
                    if b["blind"] != blind:
                        continue
                    counts[f"{arm}_starts"] += 1
                    counts[f"{arm}_cleared"] += int(b["cleared"])
                    if arm == "lookahead":
                        counts.update({k: b[k] for k in ("choices", "searched", "deviations")})
                        fallback.update(b["fallback"])
        by_blind[blind] = {**dict(counts), "fallback_by_reason": dict(fallback)}
    qualifies = primary["difference"] >= MIN_EFFECT and primary["ci95_paired_bootstrap"][0] > 0
    verdict = "technical_smoke" if smoke else ("positive_pilot" if qualifies else "pilot_threshold_not_met")
    return {"paired_games": len(rows), "shared_reached_6": len(reached),
            "ante_7_reach": primary, "ante_6_clear_given_reached": paired_reach(reached),
            "blind_diagnostics": by_blind,
            "truncated": {a: sum(r[a]["truncated"] for r in rows) for a in ("control", "lookahead")},
            "verdict": verdict}


def protocol(seeds, indices, smoke):
    manifest = ab.RUNS / full.RUN / "protocol.json"
    reference = read(manifest)
    saved = read(manifest.with_name("report.json"))
    if saved["protocol_sha256"] != sha256(manifest) or saved["paired_games"] != full.PAIRS:
        raise ValueError("Expected the completed full A/B report")
    if full.protocol(reference["seeds"], reference["policy_indices"], False) != reference:
        raise ValueError("The frozen A/B implementation differs from its saved manifest")
    replay = ab.RUNS / "blind_lookahead_ante6_replay_v1" / "report.json"
    if read(replay)["games"] != 32:
        raise ValueError("Expected the completed Ante 6 replay sample")
    if not smoke and not set(reference["seeds"]).isdisjoint(seeds):
        raise ValueError("Pilot seeds overlap with the full A/B panel")
    return {"smoke": smoke, "seeds": seeds, "policy_indices": list(indices),
            "source_full_ab_protocol_sha256": sha256(manifest), "replay_report_sha256": sha256(replay),
            "implementation": {**reference["implementation"], Path(__file__).name: sha256(Path(__file__))},
            "budget": reference["budget"], "source_sha256": reference["source_sha256"],
            "critic_sha256": reference["critic_sha256"],
            "control": "Frozen baseline plus lookahead at Boss Ante 4 and 5",
            "lookahead": "Control plus lookahead at Small, Big and Boss Ante 6",
            "panel": "Start at Ante 1; common path until the first Ante 6 hand; stop at Ante 7 or terminal",
            "primary": "Paired difference in reaching Ante 7 across all fixed fresh seeds",
            "gate": {"point_estimate_at_least": MIN_EFFECT, "paired_bootstrap_lower_above": 0}}


def check_smoke(rows):
    early, reaches = rows
    if early["reached_6"] or early["control"] != early["lookahead"]:
        raise RuntimeError("Expected an identical shared early loss")
    if not reaches["reached_6"] or not reaches["control"]["reached_7"]:
        raise RuntimeError("Expected the archived Boss Ante 4–5 search arm to reach Ante 7")
    test = reaches["lookahead"]["blinds"]
    if not test or test[0]["blind"] != reaches["control"]["blinds"][0]["blind"] or not any(b["searched"] for b in test):
        raise RuntimeError("The added Ante 6 search was not exercised from the common start")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = ab.RUNS / (f"{RUN}_smoke" if args.smoke else RUN)
    games = root / "games"
    if args.smoke:
        seeds, indices = full.smoke_fixtures()
    else:
        indices = range(PAIRS)
        seeds = [f"{SEED_PREFIX}_{i:08d}" for i in indices]
    if args.status:
        done = sum((games / f"{i:05d}.json").is_file() for i in range(len(seeds)))
        print(f"Paired games {done}/{len(seeds)}" + (" | complete" if (root / "report.json").is_file() else ""))
        return
    root.mkdir(exist_ok=True, parents=True)
    with v3.run_lock(root):
        manifest = root / "protocol.json"
        plan = protocol(seeds, indices, args.smoke)
        if args.resume:
            if not manifest.is_file() or read(manifest) != plan:
                raise ValueError("Saved protocol is missing or differs from this run")
        else:
            if (root / "report.json").is_file() or any(games.glob("*.json")):
                raise ValueError("Saved games exist. Use --resume.")
            write(manifest, plan)
        jobs = [(i, seed, ix) for i, (seed, ix) in enumerate(zip(seeds, indices, strict=True))]
        started = time.monotonic()
        rows = pilot.collect(games, jobs, play_pair, args.workers, ab.init_worker, (v3.CRITIC,))
        if args.smoke:
            check_smoke(rows)
        report = {"protocol_sha256": sha256(manifest), "session_seconds": time.monotonic() - started,
                  **summarize(rows, args.smoke)}
        write(root / "report.json", report)
        if not args.smoke:
            result = report["ante_7_reach"]
            lo, hi = result["ci95_paired_bootstrap"]
            print(f"Reach Ante 7: {result['control_rate']:.2%} -> {result['lookahead_rate']:.2%} | "
                  f"{100 * result['difference']:+.2f} pp | 95% CI [{100 * lo:+.2f}, {100 * hi:+.2f}] pp", flush=True)
        print(f"Complete | {root / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
