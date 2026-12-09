"""Replay Ante 6 and test alternate play on the same blind-start builds."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256 as hash_bytes
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch

import run_boss_lookahead_full_ab as full
from analyze_counterfactual import checked_step, clone_env
from replay_recording import observation_digest, safe_json
from run_b433 import read, write
from train_b44 import sha256


pilot, v3, ab = full.pilot, full.v3, full.ab
ANTE = 6
RUN = "blind_lookahead_ante6_replay_v1"
QUOTAS = {"lookahead_only_reach_6": 24, "both_reach_6": 8}
BLINDS = ("Small", "Big", "Boss")


def select_panel(source, plan, smoke):
    quota = {"fixture": 1} if smoke else QUOTAS
    indices = [1] if smoke else sorted(range(len(plan["seeds"])), key=lambda i: hash_bytes(
        f"ante6-replay-v1:{plan['seeds'][i]}".encode()).digest())
    tally, panel = Counter(), []
    for i in indices:
        path = source / "games" / f"{i:05d}.json"
        row = read(path)
        if (row["index"], row["seed"]) != (i, plan["seeds"][i]):
            raise ValueError(f"Source row differs from its manifest: {path}")
        if ANTE not in row["lookahead"]["reached_antes"]:
            continue
        cohort = "fixture" if smoke else ("both_reach_6" if ANTE in row["control"]["reached_antes"]
                                          else "lookahead_only_reach_6")
        if tally[cohort] < quota[cohort]:
            tally[cohort] += 1
            panel.append({"source_index": i, "seed": row["seed"], "cohort": cohort,
                          "policy_index": plan["policy_indices"][i], "row_sha256": sha256(path)})
        if tally == quota:
            return panel
    raise RuntimeError("Insufficient saved source rows for the replay sample")


def card_summary(card):
    return {k: card[k] for k in ("rank", "suit", "key", "edition", "seal", "face_down", "debuff")}


def blind_trace(env, *, search, target):
    actions, fallback = [], Counter()
    searched = deviations = 0
    while True:
        before = env.player_view
        greedy = ab.cf.MODEL.act([env._state], deterministic=True).decisions[0]
        decision, info = v3.plan_move(v3.PublicDecision.read(env)) if search else (greedy, None)
        if info is not None:
            searched += info["searched"]
            deviations += info["deviated"]
            if "fallback" in info:
                fallback[info["fallback"]] += 1
        move = {"action": decision.action_type.name,
                "greedy_action": greedy.action_type.name,
                "selected": [card_summary(before["hand"][i]) for i in (decision.card_target or ())],
                "hands_before": before["current_round"]["hands_left"],
                "discards_before": before["current_round"]["discards_left"]}
        result = checked_step(env, decision)
        view = env.player_view
        move["chips_after"] = view["game"]["chips"]
        if move["action"] == "PlayHand":
            score = view["last_score"]
            if score is not None:
                move["scored_hand"] = score["hand_type"]
        actions.append(move)
        cleared = result.hands_used_on_clear is not None
        if cleared or result.terminated or result.truncated:
            fraction = float(view["game"]["chips"]) / target
            return result, {"cleared": cleared, "chip_fraction": max(1., fraction) if cleared else fraction,
                            "truncated": bool(result.truncated and not result.terminated), "actions": actions,
                            "searched": searched, "deviations": deviations, "fallback": dict(fallback)}


@torch.inference_mode()
def replay_game(job):
    index, seed, entry, source = job
    started = time.monotonic()
    path = source / "games" / f"{entry['source_index']:05d}.json"
    if sha256(path) != entry["row_sha256"]:
        raise RuntimeError(f"Saved source changed for {seed}")
    expected = read(path)["lookahead"]
    config = ab.cf.CONFIG
    env = v3.BlindEnvironment(back_keys=[config["deck"]], stakes=[config["stake"]],
                              max_steps=config["max_steps"], information_mode=config["information_mode"])
    env.reset(seed=seed)
    rng = np.random.default_rng([ab.POLICY_RNG, entry["policy_index"]])
    roots, prefix_bosses = [], []
    before_phase = None
    reached_6 = False
    while True:
        view = env.player_view
        ante = view["game"]["ante"]
        started_blind = before_phase == "blind_select" and view["phase"] == "selecting_hand"
        before_phase = view["phase"]
        if started_blind and ante == ANTE:
            target = float(view["blind"]["chips"])
            root = {"blind": view["game"]["blind_on_deck"], "key": view["blind"]["key"], "target": target,
                    "observation_sha256": observation_digest(env._state.observation),
                    "dollars": view["game"]["dollars"], "deck_size": len(view["deck"]),
                    "jokers": [c["key"] for c in view["jokers"]],
                    "hand": [card_summary(c) for c in view["hand"]],
                    "hands_left": view["current_round"]["hands_left"],
                    "discards_left": view["current_round"]["discards_left"],
                    "levels": {name: hand["level"] for name, hand in view["hands"].items()}}
            _, root["probe"] = blind_trace(clone_env(env), search=True, target=target)
            result, root["natural"] = blind_trace(env, search=False, target=target)
            roots.append(root)
        elif pilot.boss_scope(view):
            if started_blind:
                prefix_bosses.append((ante, view["blind"]["key"], observation_digest(env._state.observation)))
            decision, _ = v3.plan_move(v3.PublicDecision.read(env))
            result = checked_step(env, decision)
        else:
            result = v3.previous.base.baseline_turn(env, rng)
        reached_6 |= result.ante == ANTE
        if pilot.finished(result, ANTE + 1):
            break

    expected_bosses = [(b["ante"], b["key"], b["observation_sha256"]) for b in expected["bosses"]]
    reached_next = result.ante >= ANTE + 1
    if reached_next:
        expected_bosses = expected_bosses[:len(prefix_bosses)]
    if not reached_6 or prefix_bosses != expected_bosses or reached_next != (ANTE + 1 in expected["reached_antes"]):
        raise RuntimeError(f"Replay does not match the saved A/B outcome for {seed}")
    failed_blind = next((r["blind"] for r in reversed(roots) if not r["natural"]["cleared"]), None)
    endpoint = "reached_7" if reached_next else (failed_blind or "outside_blind")
    return safe_json({"index": index, "seed": seed, **entry, "endpoint": endpoint, "roots": roots,
                      "seconds": time.monotonic() - started})


def summarize(rows, smoke):
    groups = {}
    for cohort in sorted({row["cohort"] for row in rows}):
        sample = [row for row in rows if row["cohort"] == cohort]
        endpoints = Counter(row["endpoint"] for row in sample)
        metrics = {}
        for blind in (*BLINDS, "all"):
            roots = [r for row in sample for r in row["roots"] if blind == "all" or r["blind"] == blind]
            failed = [r["natural"]["chip_fraction"] for r in roots if not r["natural"]["cleared"]]
            fallback = Counter()
            for r in roots:
                fallback.update(r["probe"]["fallback"])
            metrics[blind] = {"roots": len(roots), "natural_clear": sum(r["natural"]["cleared"] for r in roots),
                              "probe_clear": sum(r["probe"]["cleared"] for r in roots),
                              "saved": sum(r["probe"]["cleared"] and not r["natural"]["cleared"] for r in roots),
                              "harmed": sum(r["natural"]["cleared"] and not r["probe"]["cleared"] for r in roots),
                              "median_target_fraction_on_natural_loss": median(failed) if failed else None,
                              "searched_moves": sum(r["probe"]["searched"] for r in roots),
                              "changed_moves": sum(r["probe"]["deviations"] for r in roots),
                              "fallback_by_reason": dict(fallback)}
        groups[cohort] = {"games": len(sample), "natural_endpoint": dict(endpoints), "by_blind": metrics}
    return {"games": len(rows), "analysis": "technical_smoke" if smoke else "diagnostic_replay_sample", "cohorts": groups}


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
    suffix = "_smoke" if args.smoke else ""
    root, source = ab.RUNS / (RUN + suffix), ab.RUNS / (full.RUN + suffix)
    games = root / "games"
    if args.status:
        count = len(list(games.glob("*.json")))
        print(f"Replays {count}/{1 if args.smoke else sum(QUOTAS.values())}"
              + (" | complete" if (root / "report.json").is_file() else ""))
        return
    root.mkdir(exist_ok=True, parents=True)
    with v3.run_lock(root):
        source_manifest = source / "protocol.json"
        reference = read(source_manifest)
        if read(source / "report.json")["protocol_sha256"] != sha256(source_manifest):
            raise ValueError("Source A/B report does not match the saved protocol")
        current = full.protocol(reference["seeds"], reference["policy_indices"], args.smoke)
        if current != reference:
            raise ValueError("Frozen A/B implementation differs from its saved protocol")
        panel = select_panel(source, reference, args.smoke)
        plan = {"source_protocol_sha256": sha256(source_manifest), "script_sha256": sha256(Path(__file__)),
                "ante": ANTE, "sample": panel,
                "design": "Sample using Ante 6 reach flags only; paired single-blind probe at every natural Ante 6 start"}
        manifest = root / "protocol.json"
        if args.resume:
            if not manifest.is_file() or read(manifest) != plan:
                raise ValueError("Saved replay protocol is missing or differs from this run")
        else:
            if (root / "report.json").is_file() or any(games.glob("*.json")):
                raise ValueError("Saved replays exist. Use --resume.")
            write(manifest, plan)
        jobs = [(i, entry["seed"], entry, source) for i, entry in enumerate(panel)]
        started = time.monotonic()
        rows = pilot.collect(games, jobs, replay_game, args.workers, ab.init_worker, (v3.CRITIC,))
        report = {"protocol_sha256": sha256(manifest), "session_seconds": time.monotonic() - started,
                  **summarize(rows, args.smoke)}
        write(root / "report.json", report)
        print(f"Complete | {root / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
