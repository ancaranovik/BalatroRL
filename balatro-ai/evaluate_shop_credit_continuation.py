"""Compare the frozen Shop Credit baseline with its clean 500k continuation."""
from __future__ import annotations

import argparse
from pathlib import Path
import time
from unittest.mock import patch

import torch

import analyze_ante3_build_confirmation as ante3
import evaluate_shop_swap_critic as ab
import run_ante5_swap_delta_critic as runner
from evaluate_ppo import load_policy
from run_b433 import read, write
from train_b44 import sha256


OUT = ab.RUNS / "shop_credit_continuation_ab_12288"
CONTINUATION = ab.RUNS / "shop_replacement_500k_retry"
CANDIDATE = CONTINUATION / "control" / "step_000500000.pt"
CRITIC = ab.OFFLINE_RUN / "critics.pt"
COUNT = 12_288
SMOKE_INDICES = (10, 3964, 56)
PUBLIC_FEATURES = ab.public_features
ORIGINAL_MODEL = CONTINUED_MODEL = None


def plan(smoke):
    reference_path = ante3.base.SOURCE_RUN / "protocol.json"
    reference = read(reference_path)
    hashes = {"source_sha256": sha256(ab.SOURCE), "critic_sha256": sha256(CRITIC),
              "script_sha256": sha256(Path(ab.__file__))}
    if any(reference[k] != v for k, v in hashes.items()):
        raise ValueError("The frozen A/B baseline changed")
    candidate_path = CONTINUATION / "final_000500000.json"
    candidate_report = read(candidate_path)
    control = candidate_report["arms"]["control"]
    candidate_hash = sha256(CANDIDATE)
    if (control["checkpoint_sha256"] != candidate_hash or candidate_report["step"] != 500_000
            or control["metadata"]["source_sha256"] != hashes["source_sha256"]
            or candidate_report["pilot"]["arms"]["control"] != [0.0, 0.0]):
        raise ValueError("The clean 500k checkpoint does not match its training report")
    ante3_path = ante3.OUT / "protocol.json"
    ante3_report_path = ante3.OUT / "report.json"
    prior = read(ante3_report_path)
    if prior["smoke"] or prior["protocol_sha256"] != sha256(ante3_path) or prior["summary"]["confirmed_natural_uplift"]:
        raise ValueError("The recorded Ante 3 decision does not match the completed confirmation")
    if smoke:
        jobs = [[i, reference["seeds"][idx], idx, True] for i, idx in enumerate(SMOKE_INDICES)]
    else:
        jobs = [[i, f"SHOPCREDIT_CONTINUATION_AB_V1_{i:08d}", i, False] for i in range(COUNT)]
        used = set(reference["seeds"]) | set(candidate_report["seeds"])
        used.update(j[1] for j in read(ante3_path)["jobs"])
        if len({j[1] for j in jobs}) != COUNT or used.intersection(j[1] for j in jobs):
            raise ValueError("A full-game comparison seed has already been used")
    files = (Path(__file__).name, "evaluate_shop_swap_critic.py", "evaluate_b44.py",
             "run_ante5_swap_delta_critic.py", "run_shop_swap_critic.py", "actor_critic.py")
    return {"jobs": jobs, "smoke": smoke, "baseline": hashes, "candidate_sha256": candidate_hash,
            "reference_protocol_sha256": sha256(reference_path), "candidate_report_sha256": sha256(candidate_path),
            "ante3_report_sha256": sha256(ante3_report_path),
            "implementation": {f: sha256(Path(__file__).with_name(f)) for f in files},
            "actor_change": "baseline Shop Credit vs its clean +500k control; both use the same frozen midgame critic",
            "critic_encoder": "original Shop Credit encoder in both arms",
            "primary": "full-game wins on paired natural seeds",
            "promotion_rule": "positive paired full-game win difference and two-sided exact McNemar p < 0.05"}


def init_worker(candidate_hash):
    global ORIGINAL_MODEL, CONTINUED_MODEL
    ab.init_worker(CRITIC)
    if sha256(CANDIDATE) != candidate_hash:
        raise ValueError("The candidate checkpoint changed")
    ORIGINAL_MODEL = ab.cf.MODEL
    CONTINUED_MODEL, checkpoint = load_policy(CANDIDATE)
    candidate = checkpoint["config"]
    common = ("information_mode", "deck", "stake", "max_steps", "semi_markov_shop_credit")
    if (ORIGINAL_MODEL.config != CONTINUED_MODEL.config or checkpoint["global_step"] != 500_000
            or any(candidate[key] != ab.cf.CONFIG[key] for key in common)
            or any(candidate[key] for key in ("replacement_sell_epsilon", "replacement_buy_epsilon"))):
        raise ValueError("The continuation is incompatible with the baseline evaluation")
    CONTINUED_MODEL.eval()


def frozen_features(env, pairs):
    with patch.object(ab.cf, "MODEL", ORIGINAL_MODEL):
        return PUBLIC_FEATURES(env, pairs)


def evaluate_game(job):
    index, seed, policy_index, smoke = job
    baseline = ab.play("critic", seed, policy_index)
    if smoke:
        archive = read(ante3.base.SOURCE_RUN / "games" / f"{policy_index:05d}.json")
        if archive["seed"] != seed or archive["arms"]["critic"] != baseline:
            raise ValueError("The baseline does not reproduce its archived full game")
    with patch.object(ab.cf, "MODEL", CONTINUED_MODEL), patch.object(ab, "public_features", frozen_features):
        continued = ab.play("critic", seed, policy_index)
    return {"index": index, "seed": seed, "arms": {"baseline": baseline, "continued": continued}}


def summarize(rows):
    paired = [{"seed": r["seed"], "arms": {"control": r["arms"]["baseline"], "critic": r["arms"]["continued"]}}
              for r in rows]
    report = ab.report(paired)
    counts = report["arms"]
    metrics = report["paired_critic_minus_control"]
    wins = metrics["wins"]
    return {"arms": {"baseline": counts["control"], "continued": counts["critic"]},
            "paired_continued_minus_baseline": metrics,
            "promote_continued": wins["delta"] > 0 and wins["exact_p_two_sided"] < .05}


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
    path = out / "protocol.json"
    if args.status:
        if path.is_file():
            ante3.base.status(out)
        else:
            print(f"Run has not started | {out}", flush=True)
        return
    manifest = plan(args.smoke)
    if args.resume:
        if read(path) != manifest:
            raise ValueError("The locked continuation A/B protocol changed")
        if (out / "report.json").is_file():
            ante3.base.status(out)
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(path, manifest)
    started = time.monotonic()
    rows = runner.collect(out / "games", manifest["jobs"], evaluate_game, args.workers,
                          init_worker, (manifest["candidate_sha256"],))
    write(out / "report.json", {"protocol_sha256": sha256(path), "smoke": args.smoke,
                                "summary": summarize(rows), "elapsed_seconds": time.monotonic() - started})
    ante3.base.status(out)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Completed pairs are preserved. Resume with --resume.", flush=True)
        raise SystemExit(130) from None
