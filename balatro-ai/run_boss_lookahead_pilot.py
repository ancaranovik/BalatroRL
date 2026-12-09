"""Measure whether Boss Ante 4–5 lookahead helps whole games reach Ante 6."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch

import blind_lookahead_public as v3
from analyze_counterfactual import checked_step, clone_env
from replay_recording import observation_digest
from run_ante5_swap_delta_critic import collect
from run_b433 import read, write
from train_b44 import sha256


ab = v3.ab
BOSS_ANTES = (4, 5)
TARGET_ANTE = 6
PAIRS = 512
MIN_EFFECT = .03
SEED_PREFIX = "BLINDLOOKAHEAD_BOSS_PILOT_20261204"
RUN = "blind_lookahead_boss_pilot_v1"
SMOKE_INDICES = (0, 1, 5)


def boss_scope(view):
    return (view["phase"] == "selecting_hand" and view["game"]["ante"] in BOSS_ANTES
            and view["game"]["blind_on_deck"] == "Boss")


def finished(result, stop_ante):
    return result.terminated or result.truncated or (stop_ante is not None and result.ante >= stop_ante)


def outcome(reached, bosses, result, stop_ante):
    row = {"reached_antes": sorted(reached), "bosses": bosses,
           "truncated": bool(result.truncated and not result.terminated)}
    if stop_ante is None:
        row["won"] = bool(result.won)
    return row


def continue_game(env, rng, prefix_antes, *, use_search, stop_ante):
    reached = prefix_antes.copy()
    bosses, boss = [], None
    while True:
        view = env.player_view
        in_scope = boss_scope(view)
        if in_scope and boss is None:
            boss = {"ante": view["game"]["ante"], "key": view["blind"]["key"],
                    "observation_sha256": observation_digest(env._state.observation),
                    "choices": 0, "searched": 0, "deviations": 0, "fallback": Counter()}
            bosses.append(boss)
        if in_scope and use_search:
            decision, info = v3.plan_move(v3.PublicDecision.read(env))
            if info is not None:
                boss["choices"] += 1
                boss["searched"] += int(info["searched"])
                boss["deviations"] += int(info["deviated"])
                if "fallback" in info:
                    boss["fallback"][info["fallback"]] += 1
            result = checked_step(env, decision)
        else:
            result = v3.previous.base.baseline_turn(env, rng)
        reached.add(result.ante)
        cleared = result.hands_used_on_clear is not None
        ended = finished(result, stop_ante)
        if boss is not None and (cleared or ended):
            boss["cleared"] = cleared
            boss = None
        if ended:
            return outcome(reached, bosses, result, stop_ante)


@torch.inference_mode()
def play_pair(job, *, stop_ante=TARGET_ANTE):
    index, seed, policy_index = job
    started = time.monotonic()
    config = ab.cf.CONFIG
    env = v3.BlindEnvironment(back_keys=[config["deck"]], stakes=[config["stake"]],
                              max_steps=config["max_steps"], information_mode=config["information_mode"])
    env.reset(seed=seed)
    rng = np.random.default_rng([ab.POLICY_RNG, policy_index])
    reached = {env.player_view["game"]["ante"]}
    while not boss_scope(env.player_view):
        result = v3.previous.base.baseline_turn(env, rng)
        reached.add(result.ante)
        if finished(result, stop_ante):
            common = outcome(reached, [], result, stop_ante)
            return {"index": index, "seed": seed, "control": common, "lookahead": common,
                    "seconds": time.monotonic() - started}

    # Both arms start from the same first eligible Boss and run continuously after the fork.
    control_rng = np.random.default_rng(0)
    control_rng.bit_generator.state = rng.bit_generator.state
    control = continue_game(clone_env(env), control_rng, reached, use_search=False, stop_ante=stop_ante)
    lookahead = continue_game(env, rng, reached, use_search=True, stop_ante=stop_ante)
    if control["bosses"][0]["observation_sha256"] != lookahead["bosses"][0]["observation_sha256"]:
        raise RuntimeError("The two arms started the first Boss with different public states")
    return {"index": index, "seed": seed, "control": control, "lookahead": lookahead,
            "seconds": time.monotonic() - started}


def summarize(rows, smoke):
    reaching = {}
    rng = np.random.default_rng(44000)
    indices = rng.integers(len(rows), size=(10_000, len(rows)))
    for ante in (4, 5, TARGET_ANTE):
        control = np.array([ante in row["control"]["reached_antes"] for row in rows], dtype=np.int8)
        lookahead = np.array([ante in row["lookahead"]["reached_antes"] for row in rows], dtype=np.int8)
        delta = lookahead - control
        ci95 = np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()
        reaching[str(ante)] = {"control_count": int(control.sum()), "lookahead_count": int(lookahead.sum()),
                               "control_rate": float(control.mean()), "lookahead_rate": float(lookahead.mean()),
                               "difference": float(delta.mean()), "ci95": ci95,
                               "lookahead_only": int((delta == 1).sum()), "control_only": int((delta == -1).sum())}
    coverage = {}
    for ante in BOSS_ANTES:
        attempts, reasons = Counter(), Counter()
        for row in rows:
            for arm in ("control", "lookahead"):
                for boss in row[arm]["bosses"]:
                    if boss["ante"] != ante:
                        continue
                    attempts[f"{arm}_starts"] += 1
                    attempts[f"{arm}_cleared"] += boss["cleared"]
                    if arm == "lookahead":
                        attempts.update({key: boss[key] for key in ("choices", "searched", "deviations")})
                        reasons.update(boss["fallback"])
        coverage[str(ante)] = {**attempts, "fallback_by_reason": dict(reasons)}
    primary = reaching[str(TARGET_ANTE)]
    passes = primary["difference"] >= MIN_EFFECT and primary["ci95"][0] > 0
    verdict = "technical_smoke" if smoke else ("positive_pilot" if passes else "pilot_threshold_not_met")
    return {"paired_games": len(rows), "reach": reaching, "boss_coverage": coverage,
            "truncated": {arm: sum(row[arm]["truncated"] for row in rows) for arm in ("control", "lookahead")},
            "verdict": verdict}


def protocol(seeds, smoke):
    plan = v3.protocol(seeds, smoke)
    source = ab.RUNS / v3.RUN / "protocol.json"
    frozen = read(source)
    for key in ("implementation", "source_sha256", "critic_sha256", "budget"):
        if plan[key] != frozen[key]:
            raise ValueError(f"Lookahead or baseline differs from the verified v3 run: {key}")
    path = Path(__file__).resolve()
    for file in (path, path.with_name("run_ante5_swap_delta_critic.py"), path.with_name("run_b433.py")):
        plan["implementation"][file.name] = sha256(file)
    plan.update(lookahead="Frozen v3 search only at Boss Ante 4 and Boss Ante 5; baseline shops in both arms",
                panel="Paired seeds from Ante 1, fork at first eligible Boss, continue each arm through death or Ante 6",
                primary="Paired difference in reaching Ante 6, denominator all seeds",
                gate={"point_estimate_at_least": MIN_EFFECT, "lower_ci_above": 0},
                source_v3_protocol_sha256=sha256(source),
                policy_indices=list(SMOKE_INDICES) if smoke else list(range(len(seeds))))
    return plan


def check_smoke(rows):
    for row, fixture_index in zip(rows, SMOKE_INDICES, strict=True):
        fixture = read(ab.RUNS / f"{v3.RUN}_smoke" / "games" / f"{fixture_index:05d}.json")
        if row["control"]["reached_antes"] != fixture["reached"]:
            raise RuntimeError(f"Control path differs from v3 on {row['seed']}")
    early, both_bosses, harmed = rows
    if early["lookahead"]["bosses"] or early["lookahead"] != early["control"]:
        raise RuntimeError("A game ending before Boss Ante 4 must stay paired")
    if {b["ante"] for b in both_bosses["lookahead"]["bosses"]} != set(BOSS_ANTES):
        raise RuntimeError("Expected to continue from Boss Ante 4 through Boss Ante 5")
    if 5 not in harmed["control"]["reached_antes"] or 5 in harmed["lookahead"]["reached_antes"]:
        raise RuntimeError("A branch that loses Boss Ante 4 must not restart at Ante 5")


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
    prefix = v3.SMOKE_PREFIX if args.smoke else SEED_PREFIX
    indices = SMOKE_INDICES if args.smoke else tuple(range(PAIRS))
    seeds = [f"{prefix}_{i:08d}" for i in indices]
    if args.status:
        done = sum((games / f"{i:05d}.json").is_file() for i in range(len(seeds)))
        print(f"Paired games {done}/{len(seeds)}" + (" | complete" if (root / "report.json").is_file() else ""))
        return
    root.mkdir(exist_ok=True, parents=True)
    with v3.run_lock(root):
        manifest = root / "protocol.json"
        plan = protocol(seeds, args.smoke)
        if args.resume:
            if not manifest.is_file() or read(manifest) != plan:
                raise ValueError("Saved protocol is missing or differs from this run")
        else:
            if (root / "report.json").is_file() or any(games.glob("*.json")):
                raise ValueError("Saved games exist. Use --resume with the same protocol.")
            write(manifest, plan)
        jobs = [(i, seed, indices[i]) for i, seed in enumerate(seeds)]
        started = time.monotonic()
        rows = collect(games, jobs, play_pair, args.workers, ab.init_worker, (v3.CRITIC,))
        if args.smoke:
            check_smoke(rows)
        report = {"protocol_sha256": sha256(manifest), "session_seconds": time.monotonic() - started,
                  **summarize(rows, args.smoke)}
        write(root / "report.json", report)
        if not args.smoke:
            result = report["reach"][str(TARGET_ANTE)]
            lo, hi = result["ci95"]
            print(f"Reach Ante 6: {result['control_rate']:.1%} -> {result['lookahead_rate']:.1%} | "
                  f"{100 * result['difference']:+.2f} pp | 95% CI [{100 * lo:+.2f}, {100 * hi:+.2f}] pp", flush=True)
        print(f"Complete | {root / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
