"""Evaluate the B4.4 arms at fixed milestones on paired, held-out games."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_ppo import evaluate, load_policy, summarize
from policy_decoding import DecodingTrace
from train_b44 import ARMS, MILESTONES, RUNS, SMOKE_MILESTONES, SOURCE_SHA256, sha256


PANELS = {
    "smoke": (4, SMOKE_MILESTONES[-1:]),
    "development": (32, MILESTONES[1:]),
    "final": (96, MILESTONES[-1:]),
}


def metrics_by_game(result):
    episodes, details = result.episodes, result.episode_details
    metric = {
        "wins": [int(e.won) for e in episodes],
        "blinds": [e.blinds for e in episodes],
        "bosses": [e.bosses for e in episodes],
        "truncations": [int(e.truncated) for e in episodes],
        "games_with_repeat": [int(d["repeated_reorders"] > 0) for d in details],
        "purchases": [sum(d["purchases"].values()) for d in details],
    }
    if details and all("shop_replacement" in d for d in details):
        replacements = [d["shop_replacement"]["replacements"] for d in details]
        metric["joker_replacements"] = replacements
        metric["games_with_joker_replacement"] = [int(count > 0) for count in replacements]
    return {**metric,
            **{f"ante_{a}_reach": [int(a in d["reached_antes"]) for d in details] for a in range(1, 9)},
            **{f"ante_{a}_clear": [int(a in d["cleared_antes"]) for d in details] for a in range(1, 9)}}


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator > 0)


def paired_uncertainty(a, b):
    if [e.seed for e in a.episodes] != [e.seed for e in b.episodes]:
        raise ValueError("Expected identical ordered seeds for paired games")
    left, right = metrics_by_game(a), metrics_by_game(b)
    n = len(a.episodes)
    draws = 10_000
    chunk = max(1, min(draws, 1_000_000 // n))
    points, data_by_metric, bootstrap = {}, {}, {}
    for name, data in left.items():
        if name not in right:
            continue
        x, y = np.array(data), np.array(right[name])
        bootstrap[name] = np.empty(draws)
        if name.endswith("_clear"):
            reach = name.removesuffix("_clear") + "_reach"
            nx, ny = np.array(left[reach]), np.array(right[reach])
            points[name] = _ratio(y.sum(), ny.sum()) - _ratio(x.sum(), nx.sum())
            data_by_metric[name] = (x, y, nx, ny)
        else:
            difference = y - x
            points[name] = difference.mean()
            data_by_metric[name] = (difference,)

    # Shared paired draws are generated in a bounded block, in the original order.
    rng = np.random.default_rng(44000)
    for start in range(0, draws, chunk):
        end = min(start + chunk, draws)
        indices = rng.integers(n, size=(end - start, n))
        for name, series in data_by_metric.items():
            if len(series) == 1:
                bootstrap[name][start:end] = series[0][indices].mean(axis=1)
            else:
                x, y, nx, ny = series
                bootstrap[name][start:end] = (_ratio(y[indices].sum(axis=1), ny[indices].sum(axis=1))
                                              - _ratio(x[indices].sum(axis=1), nx[indices].sum(axis=1)))

    result = {}
    for name, boot in bootstrap.items():
        effect = points[name]
        valid = boot[np.isfinite(boot)]
        result[name] = {"delta": float(effect) if np.isfinite(effect) else None,
                        "ci95": np.quantile(valid, [.025, .975]).tolist() if len(valid) else None,
                        "bootstrap_replicates_defined": len(valid)}
    x, y = np.array(left["wins"]), np.array(right["wins"])
    result["wins"].update(candidate_only=int((y > x).sum()), reference_only=int((x > y).sum()))
    return result


def arm_summary(result, trace):
    metric = metrics_by_game(result)
    ante = {}
    for a in range(1, 9):
        reached, cleared = sum(metric[f"ante_{a}_reach"]), sum(metric[f"ante_{a}_clear"])
        ante[a] = {"reached": reached, "cleared": cleared, "reach_rate": reached / len(result.episodes),
                   "conditional_clear_rate": cleared / reached if reached else None}
    purchases, phases = Counter(), Counter()
    for row in result.episode_details:
        purchases.update(row["purchases"])
        phases.update(row["phase_samples"])
    return {**summarize(result), "by_ante": ante, "games_with_repeat": sum(metric["games_with_repeat"]),
            "games_with_repeat_rate": float(np.mean(metric["games_with_repeat"])),
            "purchase_counts": dict(purchases), "purchases_per_game": float(np.mean(metric["purchases"])),
            "phase_samples": dict(phases), "decoding_trace": trace.summary()}


def training_summary(rows):
    branches, exploration, purchases = {}, {}, Counter()
    for row in rows:
        for name, stats in row["policy_branches"].items():
            branches.setdefault(name, Counter()).update(stats)
        for name, stats in row["phase_exploration"].items():
            exploration.setdefault(name, Counter()).update(stats)
        purchases.update(row["shop_purchase_counts"])
    for row in branches.values():
        for name in tuple(row):
            if name.endswith("_sum"):
                count = row["optimizer_minibatches" if "_grad_norm_" in name else "optimizer_samples"]
                row[name.removesuffix("_sum")] = row.pop(name) / count
    for row in exploration.values():
        row["non_base_greedy_type_rate"] = row["non_base_greedy_types"] / row["samples"]
        for name in ("type_total_variation", "behavior_path_entropy"):
            row[name] = row.pop(name + "_sum") / row["samples"]
    return {"steps": rows[-1]["global_step"], "updates": len(rows),
            "cpu_seconds": rows[-1]["cumulative_cpu_seconds"], "wall_seconds": rows[-1]["cumulative_wall_seconds"],
            "optimizer_steps": sum(row["optimizer_steps"] for row in rows),
            "next_episode": rows[-1]["next_episode"], "branches": branches,
            "phase_exploration": exploration, "shop_purchase_counts": purchases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    count, milestones = PANELS[args.panel]
    if args.step is None and len(milestones) != 1:
        parser.error("Specify the development milestone with --step")
    step = args.step if args.step is not None else milestones[0]
    if step not in milestones or args.threads < 1:
        parser.error("Invalid step for this panel or invalid thread count")
    root = args.run_dir or RUNS / ("b44_smoke" if args.panel == "smoke" else "b44_pilot")
    output = root / "evaluations" / f"{args.panel}_{step:09d}.json"
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    seeds = [f"B44_{args.panel.upper()}_{i:08d}" for i in range(count)]
    report = dict(panel=args.panel, step=step, seeds=seeds, decoding="greedy", batch_size=8,
                  policy_seed=777, source_sha256=SOURCE_SHA256, arms={})
    loaded = {}
    for arm, routing in ARMS.items():
        directory = root / arm
        path = directory / f"step_{step:09d}.pt"
        metadata = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        model, checkpoint = load_policy(path)
        config = checkpoint["config"]
        if (metadata["source_sha256"] != SOURCE_SHA256 or step not in metadata["milestones"]
                or checkpoint["global_step"] != step or model.config.policy_routing != routing
                or config != metadata["config"] or checkpoint["model_config"] != metadata["model_config"]):
            raise ValueError(f"{arm} does not match the pilot schedule")
        if loaded and config != loaded["shared"][1]["config"]:
            raise ValueError("Arms have different PPO settings")
        loaded[arm] = model, metadata, path
    results = {}
    for arm, (model, metadata, path) in loaded.items():
        config = metadata["config"]
        log = path.parent / "metrics.jsonl"
        rows = []
        with log.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                rows.append(row)
                if row["global_step"] >= step:
                    break
        if not rows or rows[-1]["global_step"] != step or sum(row["rollout_size"] for row in rows) != step:
            raise ValueError(f"{arm} has incomplete training metrics at step {step}")
        trace = DecodingTrace()
        result = evaluate(arm, seeds, model=model, deterministic=True, batch_size=8, policy_seed=777,
                          information_mode=config["information_mode"], deck=config["deck"], stake=config["stake"],
                          max_steps=config["max_steps"], decoding_trace=trace, track_episode_details=True)
        results[arm] = result
        summary = arm_summary(result, trace)
        report["arms"][arm] = {"metadata": metadata, "checkpoint_sha256": sha256(path),
                               "training": training_summary(rows), "summary": summary,
                               "games": [{**asdict(e), **details} for e, details in
                                         zip(result.episodes, result.episode_details, strict=True)]}
        print(f"{arm} | wins {summary['wins']}/{count} | mean blinds {summary['mean_blinds']:.3f}", flush=True)
    report["paired"] = {f"{b}_vs_{a}": paired_uncertainty(results[a], results[b])
                        for a, b in (("shared", "phase"), ("shared", "capacity"), ("capacity", "phase"))}
    report["uncertainty_note"] = ("Paired percentile bootstrap over held-out games from one training replicate. "
                                  "Sparse wins can produce a degenerate interval. Conditional clear rates "
                                  "use each arm's reached games and report the number of defined resamples.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    temporary.replace(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
