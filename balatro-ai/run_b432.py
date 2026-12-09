"""Freeze the B4.3.1 heads and confirm state-only prediction on new games."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from analyze_clean_horizon import (
    CHECKPOINT, HORIZONS, OUT as DEVELOPMENT, ROOT, collect_games, fit_ensemble,
    game_means, new_head, predict_ensemble, sha, weighted_ap, weights,
)
from evaluate_ppo import load_policy


CONFIRMATION = ROOT / "runs" / "b432_confirmation"
SMOKE = ROOT / "runs" / "b432_smoke"
BUNDLE = CONFIRMATION / "frozen_heads.pt"
MODEL_NAMES = ("simple", "critic", "state")
PROTOCOL = "b432-independent-confirmation-v1"
METRICS = ("H1", "H3", "H6", "mean_H3_H6")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data, *, indent=None):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=indent, allow_nan=False)
    temporary.replace(path)


def prepare():
    if BUNDLE.exists():
        print(f"Frozen heads already exist: {BUNDLE}", flush=True)
        return
    reference_path = DEVELOPMENT / "probe_results.json"
    reference = read_json(reference_path)
    source = sha(CHECKPOINT)
    if reference["source_sha256"] != source:
        raise ValueError("Clean PPO checkpoint differs from B4.3.1")
    paths = [DEVELOPMENT / f"shard_{i}.npz" for i in range(4)]
    manifests = [p.with_suffix(".json") for p in paths]
    for i, path in enumerate(manifests):
        old = read_json(path)
        expected = [f"HORIZON43_{j:08d}" for j in range(128 * i, 128 * (i + 1))]
        if old["source_sha256"] != source or [e["seed"] for e in old["episodes"]] != expected:
            raise ValueError(f"Unexpected development data provenance: {path}")
    shards = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            shards.append({k: data[k] for k in ("game", "future_blinds", "simple", "critic", "context")})
    data = {k: np.concatenate([s[k] for s in shards]) for k in shards[0]}
    ids = data["game"]
    labels = (data["future_blinds"][:, None] >= HORIZONS).astype(np.float32)
    train, val, holdout = ids < 320, (ids >= 320) & (ids < 384), ids >= 384
    inputs = {"simple": data["simple"], "critic": data["critic"],
              "state": np.concatenate((data["context"], data["critic"]), axis=1)}
    heads = {}
    for name, x in inputs.items():
        mean, std, models, epochs = fit_ensemble(x, labels, ids, train, val)
        probabilities = np.clip(predict_ensemble(x[holdout], mean, std, models), 1e-7, 1 - 1e-7)
        scores = game_means((probabilities - labels[holdout]) ** 2, ids[holdout]).mean(0)
        published = reference["models"][name]
        np.testing.assert_allclose(scores, published["brier"], atol=1e-6, rtol=0, err_msg=name)
        if epochs != published["epochs"]:
            raise ValueError(f"{name}: B4.3.1 development-selected epochs changed")
        heads[name] = {"mean": torch.from_numpy(mean), "std": torch.from_numpy(std),
                       "weights": [model.state_dict() for model in models], "epochs": epochs,
                       "old_holdout_brier": scores.tolist()}
        print(f"{name}: reproduced H1/H3/H6 Brier {scores.tolist()}", flush=True)
    bundle = {"protocol": PROTOCOL, "source_sha256": source, "torch": str(torch.__version__),
              "development_sha256": {p.name: sha(p) for p in [*paths, *manifests, reference_path]}, "heads": heads}
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    temporary = BUNDLE.with_suffix(".tmp")
    torch.save(bundle, temporary)
    temporary.replace(BUNDLE)
    print(f"Saved frozen heads: {BUNDLE} | SHA-256 {sha(BUNDLE)}", flush=True)


def load_predictor(source):
    bundle = torch.load(BUNDLE, map_location="cpu", weights_only=True)
    if bundle["protocol"] != PROTOCOL or bundle["source_sha256"] != source:
        raise ValueError("Frozen heads do not match this protocol or Clean PPO source")
    heads = {}
    for name in MODEL_NAMES:
        data = bundle["heads"][name]
        mean, std = data["mean"].numpy(), data["std"].numpy()
        models = []
        for state in data["weights"]:
            model = new_head(len(mean))
            model.load_state_dict(state)
            models.append(model.eval().requires_grad_(False))
        heads[name] = (mean, std, models)

    def predict(inputs):
        return {name: predict_ensemble(inputs[name], *heads[name]) for name in MODEL_NAMES}

    return bundle, predict


def get_shard(path, identity, model, config, predict):
    expected = [f"{identity['prefix']}_{i:08d}" for i in
                range(identity["first_game"], identity["first_game"] + identity["games"])]
    if path.exists():
        collected = read_json(path)
        if collected["identity"] != identity:
            raise ValueError(f"Shard settings differ: {path}")
    else:
        rows, episodes = collect_games(model, config, seed_prefix=identity["prefix"], first_game=identity["first_game"],
                                      count=identity["games"], policy_seed=identity["policy_rng"], predict_shop=predict)
        columns = ("game", "step", "ante", "action", "blinds", "future_blinds", "probabilities")
        collected = {"identity": identity, "games": episodes,
                     "rows": [{k: r[k] for k in columns} for r in rows]}
    if [e["seed"] for e in collected["games"]] != expected:
        raise ValueError(f"Unexpected seed schedule: {path}")
    games = {e["index"]: e for e in collected["games"]}
    for row in collected["rows"]:
        episode = games[row["game"]]
        if (episode["blinds"] - row["blinds"] != row["future_blinds"]
                or episode["actions"][row["step"]][0] != row["action"]):
            raise ValueError(f"Prediction row disagrees with the observed trajectory: {path}")
    if Counter(row["game"] for row in collected["rows"]) != Counter(
            {e["index"]: e["shop_rows"] for e in collected["games"] if e["shop_rows"]}):
        raise ValueError(f"Incomplete prediction rows: {path}")
    if not path.exists():
        write_json(path, collected)
    print(f"{path.name}: {len(expected)} games, {len(collected['rows'])} predictions", flush=True)
    return collected


def calibration(y, p, w):
    bins = np.minimum((10 * p).astype(int), 9)
    result = []
    for i in range(10):
        m = bins == i
        if m.any():
            result.append({"range": [i / 10, (i + 1) / 10], "rows": int(m.sum()), "game_weight": float(w[m].sum()),
                           "mean_probability": float(np.average(p[m], weights=w[m])),
                           "observed_rate": float(np.average(y[m], weights=w[m]))})
    return result


def paired(state, comparator, indices):
    rows = {}
    for k, name in enumerate(METRICS):
        difference = comparator[:, k] - state[:, k]
        base = comparator[:, k].mean()
        boot = difference[indices].mean(axis=1)
        denominator = comparator[indices, k].mean(axis=1)
        relative = boot[denominator > 0] / denominator[denominator > 0]
        rows[name] = {"brier_improvement": float(difference.mean()),
                      "relative_reduction": float(difference.mean() / base) if base > 0 else None,
                      "interval95_absolute": np.quantile(boot, [.025, .975]).tolist(),
                      "interval95_relative": np.quantile(relative, [.025, .975]).tolist() if len(relative) else None}
    return rows


def analyze(shards, *, smoke):
    episodes = [e for shard in shards for e in shard["games"]]
    all_rows = [r for shard in shards for r in shard["rows"]]
    if not all_rows:
        raise ValueError("No shop rows in the completed games")
    ids = np.asarray([r["game"] for r in all_rows])
    antes = np.asarray([r["ante"] for r in all_rows])
    labels = (np.asarray([r["future_blinds"] for r in all_rows])[:, None] >= HORIZONS).astype(float)
    w = weights(ids)
    scores, per_game = {}, {}
    coverage = {}
    for ante in np.unique(antes):
        m = antes == ante
        coverage[str(ante)] = {"shop_rows": int(m.sum()), "shop_games": len(np.unique(ids[m])),
                               "positive_games": [len(np.unique(ids[m & (labels[:, k] > 0)])) for k in range(3)]}
    for name in MODEL_NAMES:
        p = np.asarray([r["probabilities"][name] for r in all_rows])
        if p.shape != labels.shape or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError(f"Invalid frozen probabilities: {name}")
        p = np.clip(p, 1e-7, 1 - 1e-7)
        brier = (p - labels) ** 2
        by_game = game_means(brier, ids)
        per_game[name] = np.column_stack((by_game, by_game[:, 1:].mean(axis=1)))
        log_loss = -(labels * np.log(p) + (1 - labels) * np.log1p(-p))
        scores[name] = {
            "brier": dict(zip(METRICS, per_game[name].mean(axis=0).tolist(), strict=True)),
            "log_loss": game_means(log_loss, ids).mean(axis=0).tolist(),
            "average_precision": [weighted_ap(labels[:, j], p[:, j], w) for j in range(3)],
            "calibration": {METRICS[j]: calibration(labels[:, j], p[:, j], w) for j in range(3)},
            "ante_brier": {str(a): game_means(brier[antes == a], ids[antes == a]).mean(axis=0).tolist()
                           for a in np.unique(antes)},
        }
    n = len(np.unique(ids))
    indices = np.random.default_rng(43230).integers(n, size=(10_000, n))
    comparisons = {name: paired(per_game["state"], per_game[name], indices) for name in ("simple", "critic")}
    passes = {}
    for name, comparison in comparisons.items():
        primary = comparison["mean_H3_H6"]
        reduction, interval = primary["relative_reduction"], primary["interval95_relative"]
        passes[name] = reduction is not None and reduction >= .02 and interval is not None and interval[0] > 0
    return {
        "horizons": HORIZONS.tolist(), "primary": "mean_H3_H6",
        "coverage": {"games": len(episodes), "shop_games": n, "shop_rows": len(all_rows),
                     "positive_games": [len(np.unique(ids[labels[:, k] > 0])) for k in range(3)],
                     "wins": sum(e["won"] for e in episodes), "truncated": sum(e["truncated"] for e in episodes),
                     "steps": sum(e["steps"] for e in episodes), "mean_blinds": float(np.mean([e["blinds"] for e in episodes])),
                     "by_shop_ante": coverage},
        "scores": scores, "state_vs": comparisons,
        "gate": {"passed": None if smoke else all(passes.values()), "comparison_passes": passes,
                 "relative_reduction_minimum": .02, "relative_ci95_lower_bound_minimum_exclusive": 0},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Recreate and freeze heads using old data only")
    mode.add_argument("--smoke", action="store_true", help="Check the pipeline on 16 separate games")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.prepare_only:
        prepare()
        return
    root = SMOKE if args.smoke else CONFIRMATION
    if not BUNDLE.is_file():
        parser.error("Run with --prepare-only to create the frozen heads first")
    source, frozen_hash = sha(CHECKPOINT), sha(BUNDLE)
    bundle, predict = load_predictor(source)
    model, checkpoint = load_policy(CHECKPOINT)
    config = checkpoint["config"]
    if (checkpoint["global_step"] != 2_000_000 or config["information_mode"] != "public-v2"
            or config["counterfactual_coef"] != 0 or model.config.policy_routing != "shared"):
        raise ValueError("Expected frozen Clean PPO 2M public-v2")
    report_path = root / "report.json"
    provenance = {"protocol": PROTOCOL, "source_sha256": source, "frozen_sha256": frozen_hash, "smoke": args.smoke}
    if report_path.exists():
        if read_json(report_path)["provenance"] != provenance:
            raise ValueError("Existing report has different source or frozen heads")
        print(f"Report already exists: {report_path}", flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    shards = []
    num_shards, size, prefix, rng = ((2, 8, "HORIZON432_SMOKE", 43220) if args.smoke else
                                    (4, 128, "HORIZON432_CONFIRM", 43210))
    for i in range(num_shards):
        identity = {**provenance, "prefix": prefix, "first_game": i * size, "games": size, "policy_rng": rng + i}
        shards.append(get_shard(root / f"shard_{i}.json", identity, model, config, predict))
    if (source, frozen_hash) != (sha(CHECKPOINT), sha(BUNDLE)):
        raise ValueError("A frozen artifact changed during confirmation")
    report = {"provenance": provenance, "shards": [s["identity"] for s in shards],
              "development_sha256": bundle["development_sha256"], **analyze(shards, smoke=args.smoke)}
    write_json(report_path, report, indent=2)
    print(json.dumps({"coverage": report["coverage"], "state_vs": report["state_vs"], "gate": report["gate"]}), flush=True)
    print(f"Saved report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
