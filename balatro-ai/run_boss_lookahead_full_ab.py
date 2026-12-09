"""Confirm the effect of Boss Ante 4–5 lookahead on engine-confirmed game wins."""
from __future__ import annotations

import argparse
from math import sqrt
from pathlib import Path
import time

import numpy as np

import run_boss_lookahead_pilot as pilot
from run_b433 import read, write
from train_b44 import sha256


ab = pilot.ab
v3 = pilot.v3
PAIRS = 12_288
SEED_PREFIX = "BLINDLOOKAHEAD_BOSS_FULL_AB_20261204"
RUN = "blind_lookahead_boss_full_ab_v1"
ALPHA = .05


def play_full_pair(job):
    try:
        return pilot.play_pair(job, stop_ante=None)
    except Exception as exc:
        raise RuntimeError(f"Pair {job[0]} failed on seed {job[1]}") from exc


def wilson95(wins, total):
    fraction = wins / total
    z = 1.959963984540054
    scale = 1 + z * z / total
    center = (fraction + z * z / (2 * total)) / scale
    radius = z * sqrt((fraction * (1 - fraction) + z * z / (4 * total)) / total) / scale
    return [max(0., center - radius), min(1., center + radius)]


def paired_endpoint(control, search):
    n = len(control)
    discordant = ab.paired_binary(control, search)
    up, down = discordant["critic_only"], discordant["control_only"]
    # Resampling the paired -1/0/+1 outcomes is equivalent to resampling their seed rows.
    count = np.random.default_rng(44000).multinomial(n, [down / n, up / n, (n - down - up) / n], size=10_000)
    delta = (count[:, 1] - count[:, 0]) / n
    return {"control_count": sum(control), "lookahead_count": sum(search),
            "control_rate": sum(control) / n, "lookahead_rate": sum(search) / n,
            "difference": (up - down) / n, "both": sum(control) - down,
            "ci95_paired_bootstrap": np.quantile(delta, [.025, .975]).tolist(),
            "lookahead_only": up, "control_only": down,
            "exact_p_two_sided": discordant["exact_p_two_sided"]}


def summarize(rows, smoke):
    wins = paired_endpoint([row["control"]["won"] for row in rows], [row["lookahead"]["won"] for row in rows])
    for arm in ("control", "lookahead"):
        wins[f"{arm}_wilson95"] = wilson95(wins[f"{arm}_count"], len(rows))
    reach = {}
    for ante in range(4, 9):
        reach[str(ante)] = paired_endpoint(*[[ante in row[arm]["reached_antes"] for row in rows]
                                            for arm in ("control", "lookahead")])
    if smoke:
        verdict = "technical_smoke"
    elif wins["exact_p_two_sided"] >= ALPHA:
        verdict = "win_effect_inconclusive"
    else:
        verdict = "win_gain_confirmed" if wins["difference"] > 0 else "win_loss_confirmed"
    return {"paired_games": len(rows), "wins": wins, "reach": reach,
            "truncated": {arm: sum(row[arm]["truncated"] for row in rows) for arm in ("control", "lookahead")},
            "verdict": verdict}


def protocol(seeds, indices, smoke):
    plan = pilot.protocol(seeds, smoke)
    parent = ab.RUNS / pilot.RUN
    parent_manifest = parent / "protocol.json"
    parent_report = read(parent / "report.json")
    completed = read(parent_manifest)
    if parent_report["protocol_sha256"] != sha256(parent_manifest) or parent_report["verdict"] != "positive_pilot":
        raise ValueError("Expected the verified positive Boss Ante 4–5 pilot")
    if len(completed["seeds"]) != parent_report["paired_games"] or completed["smoke"]:
        raise ValueError("Expected a completed main pilot")
    for key in ("source_sha256", "critic_sha256", "budget"):
        if completed[key] != plan[key]:
            raise ValueError(f"The completed pilot differs in {key}")
    reused = Path(pilot.__file__).name
    for file, checksum in completed["implementation"].items():
        current_hash = sha256(parent / "source" / file) if file == reused else plan["implementation"][file]
        if current_hash != checksum:
            raise ValueError(f"The verified pilot source differs in {file}")
    plan["implementation"][Path(__file__).name] = sha256(Path(__file__))
    if not smoke:
        v3_seeds = read(ab.RUNS / v3.RUN / "protocol.json")["seeds"]
        prior = set(completed["seeds"]) | set(v3_seeds)
        if not prior.isdisjoint(seeds):
            raise ValueError("The confirmation panel overlaps a prior evaluation")
    plan.update(panel="Fresh paired seeds, start at Ante 1, continue to engine-confirmed win, loss or step limit",
                primary="Paired difference in engine-confirmed full-game wins on all seeds; truncations are nonwins",
                secondary="Reach rates for Ante 4–8 and truncation counts",
                test={"method": "Two-sided exact McNemar test on discordant win pairs", "alpha": ALPHA,
                      "positive": "More wins with lookahead and exact p < alpha"},
                gate={"win_difference_above": 0, "exact_p_below": ALPHA},
                budget_rationale="Fixed 12288 pairs for rare wins; about 80% power for 0.2% vs 0.4% with zero shared wins",
                source_pilot_protocol_sha256=sha256(parent_manifest), policy_indices=list(indices))
    return plan


def smoke_fixtures():
    original = read(ab.RUNS / "shop_swap_critic_ab_v1_12288" / "games" / "00735.json")
    if not original["arms"]["critic"]["episode"]["won"]:
        raise RuntimeError("Historical winning control fixture is missing")
    return [f"{v3.SMOKE_PREFIX}_00000000", original["seed"]], [0, 735]


def check_smoke(rows):
    early, winner = rows
    if early["control"] != early["lookahead"] or early["control"]["won"] or early["control"]["bosses"]:
        raise RuntimeError("The early-loss fixture should end with neither arm reaching lookahead")
    if not winner["control"]["won"] or 8 not in winner["control"]["reached_antes"]:
        raise RuntimeError("Historical baseline winner did not reproduce the Ante 8 win")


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
        seeds, indices = smoke_fixtures()
    else:
        indices = range(PAIRS)
        seeds = [f"{SEED_PREFIX}_{i:08d}" for i in indices]
    if args.status:
        done = sum((games / f"{i:05d}.json").is_file() for i in range(len(seeds)))
        print(f"Paired games {done:,}/{len(seeds):,}" + (" | complete" if (root / "report.json").is_file() else ""))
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
                raise ValueError("Saved games exist. Use --resume with the same protocol.")
            write(manifest, plan)
        jobs = [(i, seed, index) for i, (seed, index) in enumerate(zip(seeds, indices, strict=True))]
        started = time.monotonic()
        rows = pilot.collect(games, jobs, play_full_pair, args.workers, ab.init_worker, (v3.CRITIC,))
        if args.smoke:
            check_smoke(rows)
        report = {"protocol_sha256": sha256(manifest), "session_seconds": time.monotonic() - started,
                  **summarize(rows, args.smoke)}
        write(root / "report.json", report)
        if not args.smoke:
            wins = report["wins"]
            print(f"Wins: {wins['control_count']}/{len(seeds)} -> {wins['lookahead_count']}/{len(seeds)} | "
                  f"{100 * wins['difference']:+.3f} pp | exact paired p={wins['exact_p_two_sided']:.4g}", flush=True)
        print(f"Complete | {root / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
