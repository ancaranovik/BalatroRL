"""Compare Ante 5 swap critics trained with eight and 32 paired futures per shop."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

import analyze_ante5_entry_shop as entry
import run_ante5_swap_delta_critic as prior
from analyze_violet_vessel_shop import canonical_shop, scenarios
from ante5_swap_delta_critic import MARGIN, Ante5SwapDelta, choose, fit
from run_b433 import read, write
from shop_future_sampling import sample_shop_future
from train_b44 import sha256


OUT = prior.ab.RUNS / "ante5_swap_label_confirmation_v1"
METHODS = ("eight", "expanded")
VALIDATION_GAMES = 256
MODELS = {}


def label(world, rng_state, swaps):
    before = world._game.state_hash()
    outcomes = [entry.trial(world, rng_state, action) for action in (prior.baseline.STANDARD, *swaps)]
    if world._game.state_hash() != before:
        raise RuntimeError("A paired label modified its starting world")
    return ([int(row["reached_ante6"]) for row in outcomes], sum(row["truncated"] for row in outcomes))


def deltas(bank):
    outcomes = np.asarray(bank, dtype=np.float32)
    return (outcomes[:, 1:] - outcomes[:, [0]]).mean(axis=0)


@torch.inference_mode()
def expand_game(job):
    i, seed, source_i, ordinal, split, namespace, count, original_hash, archive_hash = job
    original_path = prior.OUT / split / f"{ordinal:05d}.json"
    archive_path = entry.OUT / "games" / f"{source_i:05d}.json"
    if sha256(original_path) != original_hash or sha256(archive_path) != archive_hash:
        raise RuntimeError(f"Fitting data changed for {seed}")
    original = read(original_path)
    archive_row = read(archive_path)
    archive = archive_row["root"]
    env, rng_state = entry.prefix(seed, source_i)
    if env is None:
        raise RuntimeError(f"Fitting shop failed to replay: {seed}")
    root, _ = canonical_shop(env)
    digest, options = prior.candidates_at(root)
    swaps = [o for o in options if o.kind == "swap"]
    public, pairs = prior.ab.public_features(root, prior.swap_pairs(swaps))
    original_swaps = [j for j, o in enumerate(archive["options"]) if o["kind"] == "swap"]
    if (original["seed"] != seed or archive_row["seed"] != seed or archive["observation_sha256"] != digest
            or archive["shop_step"] != root._env.episode_length or pairs != original["pairs"]
            or public != original["public_state"] or [o.label for o in swaps] != [archive["options"][j] for j in original_swaps]):
        raise RuntimeError(f"The fitting shop or options changed: {seed}")
    previous = [[int(world[j]["reached_ante6"]) for j in (0, *original_swaps)] for world in archive["discovery"]]
    if len(previous) != 8 or deltas(previous).tolist() != original["target_delta"]:
        raise RuntimeError(f"The archived eight-world targets changed: {seed}")
    new_seeds = scenarios(f"ante5-swap-labels-v1:{namespace}:{split}:{seed}", count)
    more, cuts = zip(*(label(sample_shop_future(root, s), rng_state, swaps) for s in new_seeds), strict=True)
    return {"index": i, "seed": seed, "public_state": public, "pairs": pairs, "old_worlds": previous,
            "old_world_seeds": archive["discovery_seeds"], "new_worlds": more, "new_world_seeds": new_seeds,
            "new_truncations": sum(cuts)}


def init_validation(checkpoint, digest):
    prior.ab.init_worker(prior.baseline.EARLY_CRITIC)
    if sha256(checkpoint) != digest:
        raise ValueError("Frozen models changed before confirmation")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for name in METHODS:
        model = Ante5SwapDelta(saved["width"])
        model.load_state_dict(saved["models"][name])
        MODELS[name] = model.eval()


@torch.inference_mode()
def validation_game(job):
    index, seed, policy_index, namespace, count = job
    env, rng_state = entry.prefix(seed, policy_index)
    row = {"index": index, "seed": seed, "entry_shop": env is not None, "root": None}
    if env is None:
        return row
    root, changed = canonical_shop(env)
    digest, options = prior.candidates_at(root)
    swaps = [o for o in options if o.kind == "swap"]
    if not swaps:
        return row
    public, pairs = prior.ab.public_features(root, prior.swap_pairs(swaps))
    predictions = {name: choose(MODELS[name], public, pairs) for name in METHODS}
    world_seeds = scenarios(f"ante5-swap-labels-v1:{namespace}:validation:{seed}", count)
    observed, cuts = zip(*(label(sample_shop_future(root, s), rng_state, swaps) for s in world_seeds), strict=True)
    natural, natural_cuts = label(root, rng_state, swaps)
    if changed and label(env, rng_state, [])[0] != natural[:1]:
        raise RuntimeError("Canonical tracking IDs changed the natural baseline outcome")
    row["root"] = {"observation_sha256": digest, "public_state": public, "pairs": pairs, "predictions": predictions,
                   "world_seeds": world_seeds, "sampled": observed, "natural": natural,
                   "sampled_truncations": sum(cuts), "natural_truncations": natural_cuts}
    return row


def plan(smoke):
    parent_path = prior.OUT / "protocol.json"
    report_path = prior.OUT / "report.json"
    parent = read(parent_path)
    report = read(report_path)
    old_critic = prior.OUT / "critic.pt"
    if (parent != prior.plan(False) or report["smoke"] or report["protocol_sha256"] != sha256(parent_path)
            or report["frozen"]["critic_sha256"] != sha256(old_critic)):
        raise ValueError("The prerequisite completed A/B or its inputs changed")
    namespace = "smoke" if smoke else "full"
    splits = {}
    for split, jobs in parent["splits"].items():
        selected = jobs[:(4 if split == "train" else 2)] if smoke else jobs
        splits[split] = [[i, seed, source_i, ordinal, split, namespace, 2 if smoke else 24,
                          sha256(prior.OUT / split / f"{ordinal:05d}.json"), archive_hash]
                         for i, (ordinal, seed, source_i, archive_hash) in enumerate(selected)]
    archive = read(prior.baseline.SOURCE_RUN / "protocol.json")
    if smoke:
        prefix_seeds = [(archive["seeds"][i], i) for i in prior.SMOKE_INDICES]
    else:
        prefix_seeds = [(f"ANTE5_SWAP_LABELS_V1_HELDOUT_{i:08d}", i) for i in range(VALIDATION_GAMES)]
        used = set(archive["seeds"]) | {j[1] for j in parent["jobs"]}
        used.update(j[1] for j in read(entry.OUT / "protocol.json")["jobs"])
        if used.intersection(seed for seed, _ in prefix_seeds):
            raise ValueError("Validation reused an earlier game seed")
    if {j[1] for group in splits.values() for j in group}.intersection(seed for seed, _ in prefix_seeds):
        raise ValueError("Validation overlaps fitting")
    jobs = [[i, seed, policy_index, namespace, 3 if smoke else 32]
            for i, (seed, policy_index) in enumerate(prefix_seeds)]
    files = (Path(__file__).name, "ante5_swap_delta_critic.py", "run_ante5_swap_delta_critic.py",
             "analyze_ante5_entry_shop.py", "analyze_ante4_boss_shop.py", "shop_future_sampling.py")
    return {"smoke": smoke, "splits": splits, "jobs": jobs,
            "parent_protocol_sha256": sha256(parent_path), "parent_report_sha256": sha256(report_path),
            "eight_critic_sha256": sha256(old_critic),
            "implementation": {f: sha256(Path(__file__).with_name(f)) for f in files},
            "margin": MARGIN, "primary": "validation shop-weighted MSE, expanded minus eight",
            "diagnostic_reference": "always predict a zero delta"}


def fit_rows(roots, method):
    return [{"public_state": r["public_state"], "pairs": r["pairs"],
             "target_delta": deltas(r["old_worlds"] + (r["new_worlds"] if method == "expanded" else [])).tolist()}
            for r in roots]


def freeze(out, data, manifest):
    checkpoint, marker = out / "models.pt", out / "frozen.json"
    if marker.is_file():
        saved = read(marker)
        if sha256(checkpoint) != saved["models_sha256"]:
            raise ValueError("The frozen comparison checkpoints changed")
        return saved
    if (out / "games").exists():
        raise ValueError("Validation results exist without frozen comparison checkpoints")
    weights, stats = {}, {}
    for name in METHODS:
        model, stats[name] = fit(*(fit_rows(part, name) for part in data))
        weights[name] = model.state_dict()
        print(f"Frozen {name} at epoch {stats[name]['epoch']}", flush=True)
    if not manifest["smoke"]:
        old = torch.load(prior.OUT / "critic.pt", map_location="cpu", weights_only=True)
        if not all(torch.equal(value, old["weights"][key]) for key, value in weights["eight"].items()):
            raise RuntimeError("The eight-world control cannot reproduce the v1 checkpoint")
    temp = checkpoint.with_suffix(".tmp")
    torch.save({"width": model.center.numel(), "models": weights}, temp)
    temp.replace(checkpoint)
    saved = {"models_sha256": sha256(checkpoint), "development": stats}
    write(marker, saved)
    return saved


def evaluation(roots):
    drawn = np.random.default_rng(50573).integers(len(roots), size=(10000, len(roots)))
    errors = {name: [] for name in (*METHODS, "zero")}
    selected = {name: {"sampled": [], "natural": [], "estimates": []} for name in METHODS}
    for root in roots:
        observed = deltas(root["sampled"])
        errors["zero"].append(float((observed ** 2).mean()))
        natural = deltas([root["natural"]])
        for name in METHODS:
            action, estimates = root["predictions"][name]
            errors[name].append(float(((np.array(estimates) - observed) ** 2).mean()))
            selected[name]["sampled"].append(float(observed[action]) if action is not None else 0.)
            selected[name]["natural"].append(float(natural[action]) if action is not None else 0.)
            if action is not None:
                selected[name]["estimates"].append(estimates[action])
    result = {"mse": {name: float(np.mean(values)) for name, values in errors.items()}, "paired_mse": {}, "selection": {}}
    for comparator in ("eight", "zero"):
        d = np.asarray(errors["expanded"]) - errors[comparator]
        result["paired_mse"]["expanded_minus_" + comparator] = {
            "delta": float(d.mean()), "ci95": np.quantile(d[drawn].mean(axis=1), [.025, .975]).tolist()}
    for name, values in selected.items():
        summary = {"swaps": len(values["estimates"]),
                   "mean_selected_prediction": float(np.mean(values["estimates"])) if values["estimates"] else None}
        for split in ("sampled", "natural"):
            v = np.asarray(values[split])
            summary[split] = {"delta": float(v.mean()), "ci95": np.quantile(v[drawn].mean(axis=1), [.025, .975]).tolist(),
                              "shops_improved": int((v > 0).sum()), "shops_harmed": int((v < 0).sum())}
        result["selection"][name] = summary
    return result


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
        prior.status(out)
        return
    manifest = plan(args.smoke)
    if args.resume:
        if read(out / "protocol.json") != manifest:
            raise ValueError("The locked data or protocol changed")
        if (out / "report.json").is_file():
            prior.status(out)
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "protocol.json", manifest)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    data = [prior.collect(out / split, manifest["splits"][split], expand_game, args.workers,
                          prior.ab.init_worker, (prior.baseline.EARLY_CRITIC,)) for split in prior.SPLITS]
    frozen = freeze(out, data, manifest)
    validation = prior.collect(out / "games", manifest["jobs"], validation_game, args.workers,
                               init_validation, (out / "models.pt", frozen["models_sha256"]))
    eligible = [row["root"] for row in validation if row["root"] is not None]
    if not eligible:
        raise ValueError("There were no shops with swap candidates in the independent panel")
    worlds = [seed for split in data for row in split for key in ("old_world_seeds", "new_world_seeds") for seed in row[key]]
    worlds += [seed for row in eligible for seed in row["world_seeds"]]
    if len(set(worlds)) != len(worlds):
        raise ValueError("A scenario seed was reused across splits")
    coverage = {"train_shops": len(data[0]), "development_shops": len(data[1]), "validation_games": len(validation),
                "validation_shops": sum(row["entry_shop"] for row in validation), "validation_eligible": len(eligible),
                "unique_sampled_worlds": len(worlds),
                "new_fitting_truncations": sum(r["new_truncations"] for split in data for r in split),
                "validation_sampled_truncations": sum(r["sampled_truncations"] for r in eligible),
                "validation_natural_truncations": sum(r["natural_truncations"] for r in eligible)}
    write(out / "report.json", {"protocol_sha256": sha256(out / "protocol.json"), "smoke": args.smoke,
                                "coverage": coverage, "frozen": frozen, "summary": evaluation(eligible),
                                "elapsed_seconds": time.monotonic() - started})
    prior.status(out)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Completed work is preserved. Resume with --resume.", flush=True)
        raise SystemExit(130) from None
