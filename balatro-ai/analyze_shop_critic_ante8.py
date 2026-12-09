"""Replay the Ante 8 cohort of the locked A/B and diagnose its failed blinds."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import isclose
from pathlib import Path
from statistics import median
from unittest.mock import patch

from jackdaw.env import ActionType as A

import evaluate_shop_swap_critic as ab
from analyze_counterfactual import checked_step, clone_env, subsets
from run_b433 import read, write
from train_b44 import sha256


RUN = ab.RUNS / "shop_swap_critic_ab_v1_12288"
OUTPUT = ab.RUNS / "analysis_shop_critic_ante8"


def resources(view):
    return {"money": view["game"]["dollars"], "slots": view["game"]["joker_slots"],
            "jokers": [{k: card.get(k) for k in ("key", "edition", "debuff")} for card in view["jokers"]],
            "consumables": [card["key"] for card in view["consumables"]],
            "hand_levels": {k: v["level"] for k, v in view["hands"].items()}}


def preview(root, decision, observed):
    view = root.player_view
    if any(card.get("face_down") for area in ("hand", "jokers") for card in view[area]):
        return {"status": "hidden_card"}
    spec = root._state.actions.selection(A.PlayHand)
    origin = root._game.state_hash()
    scores = {p: float(root._game.preview_play(p).total) for p in subsets(spec)}
    if root._game.state_hash() != origin:
        raise RuntimeError("A diagnostic preview changed its saved state")
    selected = scores[decision.card_target]
    if not isclose(selected, observed["points"], rel_tol=1e-8, abs_tol=1e-6):
        return {"status": "preview_did_not_match_observed"}
    best = max(scores, key=scores.get)
    return {"status": "matched", "best_points": scores[best], "best_cards": list(best),
            "remaining_target": observed["remaining_target"], "selected_points": selected,
            "can_clear_now": scores[best] >= observed["remaining_target"]}


def audit_arm(arm, seed, index, expected):
    antes, blinds, shops = {}, [], []
    active = None
    first_play = last_play = None

    def observe(env, decision):
        nonlocal active, first_play, last_play
        before = env.player_view
        ante = before["game"]["ante"]
        action = decision.action_type
        if ante >= 7:
            if ante not in antes:
                antes[ante] = resources(before)
            if action == A.NextRound:
                shops.append({"ante": ante, "step": env._env.episode_length, **resources(before)})
        track_play = active is not None and action == A.PlayHand
        saved = clone_env(env) if track_play else None
        result = checked_step(env, decision)
        after = env.player_view
        if ante >= 7 and action == A.SelectBlind:
            active = {"ante": ante, "slot": before["game"]["blind_on_deck"],
                      "key": after["blind"]["key"], "target": after["blind"]["chips"],
                      "start_step": env._env.episode_length, "build": resources(after),
                      "plays": [], "discards": 0, "cleared": False}
            blinds.append(active)
            first_play = last_play = None
        if active is not None:
            if action == A.Discard:
                active["discards"] += 1
            if track_play:
                score = after.get("last_score")
                if score is None:
                    raise RuntimeError("A recorded PlayHand has no score")
                observed = {"points": float(score["total"]), "kind": score["hand_type"],
                            "remaining_target": max(0, active["target"] - before["game"]["chips"]),
                            "hands_left": before["current_round"]["hands_left"],
                            "discards_left": before["current_round"]["discards_left"],
                            "hand": [{k: c.get(k) for k in ("rank", "suit", "key", "debuff", "face_down")}
                                     for c in before["hand"]], "chosen": list(decision.card_target)}
                active["plays"].append(observed)
                last_play = (saved, decision, observed)
                if first_play is None:
                    first_play = last_play
            if result.hands_used_on_clear is not None:
                active["cleared"] = True
                active = None
                first_play = last_play = None
        return result

    # Attach a read-only observer to the existing evaluator in this worker.
    # All scores and alternative-hand previews are computed outside its policy path.
    with patch.object(ab.cf, "checked_step", observe):
        replay = ab.play(arm, seed, index)
    if replay != expected:
        raise RuntimeError(f"The replay did not exactly reproduce the original record: {arm} {seed}")
    if active is not None:
        active["first_play_preview"] = preview(*first_play) if first_play else {"status": "no_play"}
        active["last_play_preview"] = preview(*last_play) if last_play else {"status": "no_play"}
    return {"episode": replay["episode"], "ante_entry": antes, "blinds": blinds,
            "shop_exits": shops, "critic_swaps": replay["critic_swaps"]}


def audit_seed(job):
    index, original = job
    arms = {arm: row for arm, row in original["arms"].items() if 8 in row["reached_antes"]}
    return {"seed": original["seed"],
            "cohort": "both" if len(arms) == 2 else next(iter(arms)) + "_only",
            "arms": {arm: audit_arm(arm, original["seed"], index, row) for arm, row in arms.items()}}


def summarize(rows):
    summary = {}
    for arm in ab.ARMS:
        groups = {"all": [r["arms"][arm] for r in rows if arm in r["arms"]]}
        groups.update({cohort: [r["arms"][arm] for r in rows if r["cohort"] == cohort]
                       for cohort in ("both", arm + "_only")})
        summary[arm] = {}
        for name, runs in groups.items():
            losses = [r for r in runs if not r["episode"]["won"]]
            failed = [b for r in losses for b in r["blinds"] if not b["cleared"]]
            scored = [b for b in failed if b["target"] > 0 and b["plays"]]
            limits = [b["last_play_preview"] for b in failed]
            matched = [d for d in limits if d["status"] == "matched"]
            summary[arm][name] = {
                "replays": len(runs), "wins": len(runs) - len(losses), "losses": len(losses),
                "failed_blind_slot": dict(Counter(b["slot"] for b in failed)),
                "failed_blind_key": dict(Counter(b["key"] for b in failed)),
                "median_fraction_of_blind_target_in_loss": median(sum(h["points"] for h in b["plays"]) / b["target"]
                                                                   for b in scored) if scored else None,
                "last_play_preview": dict(Counter(d["status"] for d in limits)),
                "could_clear_with_another_last_hand": sum(d["can_clear_now"] for d in matched),
                "median_cash_on_entering_ante8": median(r["ante_entry"][8]["money"] for r in runs) if runs else None,
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int, help="Run a small instrumentation check")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use positive counts")
    protocol = read(RUN / "protocol.json")
    if (sha256(ab.SOURCE) != protocol["source_sha256"]
            or sha256(ab.OFFLINE_RUN / "critics.pt") != protocol["critic_sha256"]
            or sha256(Path(ab.__file__)) != protocol["script_sha256"]):
        raise ValueError("The frozen A/B checkpoints or evaluator changed")
    candidates = []
    for i, seed in enumerate(protocol["seeds"]):
        row = read(RUN / "games" / f"{i:05d}.json")
        if row["seed"] != seed:
            raise ValueError("An A/B record has the wrong seed")
        if any(8 in entry["reached_antes"] for entry in row["arms"].values()):
            candidates.append((i, row))
    candidates = candidates[:args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=ab.init_worker,
                             initargs=(ab.OFFLINE_RUN / "critics.pt",)) as pool:
        for i, row in enumerate(pool.map(audit_seed, candidates), 1):
            rows.append(row)
            if i % 10 == 0 or i == len(candidates):
                print(f"Replayed {i}/{len(candidates)} seed pairs", flush=True)
    write(args.out_dir / "report.json", {"source_report_sha256": sha256(RUN / "report.json"),
          "audit_sha256": sha256(Path(__file__)), "seeds": len(rows), "summary": summarize(rows), "games": rows})
    print(f"Complete | {args.out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
