"""Independently replicate the first Ante 3 shop intervention."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

import analyze_ante34_build_shops as pilot
from run_b433 import read, write
from train_b44 import sha256


base = pilot.base
ab = pilot.ab
OUT = ab.RUNS / "analysis_ante3_build_confirmation"
FULL_SEEDS = 512


@torch.inference_mode()
def one_game(job):
    index, seed, policy_index, namespace, nd, nc = job
    standard, roots, first_plays = pilot.trace_baseline(seed, policy_index)
    smoke = namespace == "smoke"
    if smoke:
        archived = read(base.SOURCE_RUN / "games" / f"{policy_index:05d}.json")
        arm = archived["arms"]["critic"]
        if (archived["seed"] != seed or [standard[k] for k in base.METRICS[:2]] !=
                [a in arm["reached_antes"] for a in (5, 6)] or standard["truncated"]):
            raise RuntimeError("The natural baseline disagrees with the archived game")
    comparisons = {}
    if 3 in roots:
        env, rng_state = roots[3]
        key = f"ante3-build-confirm-v1:{namespace}:{seed}"
        comparisons["3"] = pilot.compare_shop(env, rng_state, standard, key, (nd, nc), smoke)
    return {"index": index, "seed": seed, "standard": standard, "comparisons": comparisons,
            "entry": {str(ante): pilot.resources(root.player_view) for ante, (root, _) in roots.items()},
            "baseline_first_plays": first_plays}


def plan(smoke):
    pilot_protocol = pilot.OUT / "protocol.json"
    pilot_report = pilot.OUT / "report.json"
    previous, report = read(pilot_protocol), read(pilot_report)
    if (previous != pilot.plan(False) or report["smoke"]
            or report["protocol_sha256"] != sha256(pilot_protocol)):
        raise ValueError("The completed Ante 3–4 pilot or its locked implementation changed")
    archive = read(base.SOURCE_RUN / "protocol.json")
    if smoke:
        jobs = [[i, archive["seeds"][j], j, "smoke", 2, 3] for i, j in enumerate(pilot.SMOKE_INDICES)]
    else:
        jobs = [[i, f"ANTE3_BUILD_CONFIRM_V1_{i:08d}", i, "full", 8, 16] for i in range(FULL_SEEDS)]
        used = set(archive["seeds"]) | {job[1] for job in previous["jobs"]}
        if used.intersection(job[1] for job in jobs) or len({job[1] for job in jobs}) != FULL_SEEDS:
            raise ValueError("A confirmation game seed was reused")
    return {"jobs": jobs, "smoke": smoke, "target_ante": 3, "checkpoints": previous["checkpoints"],
            "pilot_protocol_sha256": sha256(pilot_protocol), "pilot_report_sha256": sha256(pilot_report),
            "runner_sha256": sha256(Path(__file__)),
            "primary": "natural paired reach of Ante 6 across all started games",
            "confirmation_rule": "positive natural effect and two-sided exact McNemar p < 0.05",
            "selection_rule": previous["selection"], "snapshot_rule": previous["snapshot_rule"]}


def summarize(rows):
    report = pilot.summarize(rows)
    natural = {}
    for metric, result in report["natural_all_seeds"].items():
        standard = [r["standard"][metric] for r in rows]
        after = []
        for r in rows:
            shop = r["comparisons"].get("3", {})
            outcome = shop["natural"][0]["selected"] if "natural" in shop else r["standard"]
            after.append(outcome[metric])
        natural[metric] = {"counts": {"standard": result["counts"]["standard"],
                                      "selected": result["counts"]["shop_ante3"]},
                           **result["paired"]["shop_ante3_minus_standard"],
                           **ab.paired_binary(standard, after)}
    primary = natural["reached_ante6"]
    return {"games": len(rows), "shop_ante3": report["shops"]["3"], "unique_worlds": report["unique_worlds"],
            "natural_all_seeds": natural, "baseline_score_diagnosis": report["baseline_score_diagnosis"],
            "confirmed_natural_uplift": primary["delta"] > 0 and primary["exact_p_two_sided"] < .05}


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
    manifest = out / "protocol.json"
    if args.status:
        if manifest.is_file():
            base.status(out)
        else:
            print(f"Run has not started | {out}", flush=True)
        return
    p = plan(args.smoke)
    if args.resume:
        if read(manifest) != p:
            raise ValueError("The locked confirmation protocol changed")
        if (out / "report.json").is_file():
            base.status(out)
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(manifest, p)
    started = time.monotonic()
    rows = pilot.runner.collect(out / "games", p["jobs"], one_game, args.workers, ab.init_worker, (base.EARLY_CRITIC,))
    write(out / "report.json", {"protocol_sha256": sha256(manifest), "smoke": args.smoke,
                                "summary": summarize(rows), "elapsed_seconds": time.monotonic() - started})
    base.status(out)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Completed games are preserved. Resume with --resume.", flush=True)
        raise SystemExit(130) from None
