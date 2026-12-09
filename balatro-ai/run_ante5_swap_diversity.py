"""Test whether more Ante 5 training shops improve a frozen swap critic."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import torch

import run_ante5_swap_label_confirmation as reference
from analyze_counterfactual import clone_env
from analyze_violet_vessel_shop import canonical_shop, scenarios
from ante5_swap_delta_critic import MARGIN, Ante5SwapDelta, choose, fit
from run_b433 import read, write
from shop_future_sampling import public_signature, sample_shop_future, shop_snapshot
from train_b44 import sha256
from verify_shop_future_sampling import without_card_ids


prior = reference.prior
entry = reference.entry
ab = prior.ab
OUT = ab.RUNS / "ante5_swap_diversity_v1"
METHODS = ("reference", "diverse")
EXTRA_SHOPS = 299
SCREEN_GAMES = 460
VALIDATION_GAMES = 512
MODELS = {}
PRE_SNAPSHOT_FIX_SHA256 = "ecdf7eb7df39768772ee7b11263af4a61cd6dc411826ae40cac6b35ea50806d1"


class UnsavedJokerShake(Exception):
    """Jackdaw's save format cannot represent this shop's visible Joker shake."""


def loses_only_joker_shake(env):
    restored = clone_env(env)
    restored._game.replace_state(shop_snapshot(env))
    state = restored._read({"game": restored._game}, None)
    restored._state = replace(state, observation=replace(
        state.observation, reorder_context=env._state.observation.reorder_context))
    if (restored._game.state_hash() != env._game.state_hash()
            or public_signature(restored)[1:] != public_signature(env)[1:]):
        return False
    live_view = without_card_ids(env.player_view)
    restored_view = without_card_ids(restored.player_view)
    if len(live_view["jokers"]) != len(restored_view["jokers"]):
        return False
    lost = False
    for live, saved in zip(live_view["jokers"], restored_view["jokers"], strict=True):
        if live.get("shaking") is True and saved.get("shaking") is False:
            saved["shaking"] = True
            lost = True
    return lost and live_view == restored_view


def capture(seed, policy_index):
    env, rng_state = entry.prefix(seed, policy_index)
    if env is None:
        return None, None, None, [], None
    try:
        root, changed = canonical_shop(env)
    except RuntimeError as exc:
        if str(exc) != "The no-op snapshot changed the shop or its legal decisions" or not loses_only_joker_shake(env):
            raise
        raise UnsavedJokerShake(seed) from exc
    digest, options = prior.candidates_at(root)
    return root, rng_state, digest, [o for o in options if o.kind == "swap"], env if changed else root


@torch.inference_mode()
def screen_game(job):
    index, seed, policy_index = job
    try:
        _, _, digest, swaps, _ = capture(seed, policy_index)
    except UnsavedJokerShake:
        return {"index": index, "seed": seed, "policy_index": policy_index,
                "observation_sha256": None, "candidate_count": 0, "snapshot_exclusion": "unsaved_joker_shake"}
    return {"index": index, "seed": seed, "policy_index": policy_index,
            "observation_sha256": digest, "candidate_count": len(swaps)}


def sample_labels(root, rng_state, swaps, key, count):
    seeds = scenarios(key, count)
    labels, truncations = zip(*(reference.label(sample_shop_future(root, seed), rng_state, swaps)
                               for seed in seeds), strict=True)
    return seeds, labels, sum(truncations)


@torch.inference_mode()
def label_game(job):
    index, seed, policy_index, expected_digest, expected_count, namespace, count = job
    root, rng_state, digest, swaps, _ = capture(seed, policy_index)
    if digest != expected_digest or len(swaps) != expected_count:
        raise ValueError(f"The selected training shop changed: {seed}")
    public, features = ab.public_features(root, prior.swap_pairs(swaps))
    key = f"ante5-swap-diversity-v1:{namespace}:train:{seed}"
    seeds, labels, cuts = sample_labels(root, rng_state, swaps, key, count)
    return {"index": index, "seed": seed, "public_state": public, "pairs": features,
            "world_seeds": seeds, "sampled": labels, "truncations": cuts}


def init_validation(path, expected):
    ab.init_worker(prior.baseline.EARLY_CRITIC)
    if sha256(path) != expected:
        raise ValueError("The frozen model bank changed")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    for name in METHODS:
        model = Ante5SwapDelta(saved["width"])
        model.load_state_dict(saved["models"][name])
        MODELS[name] = model.eval()


@torch.inference_mode()
def validation_game(job):
    index, seed, policy_index, namespace, count = job
    try:
        root, rng_state, digest, swaps, natural_root = capture(seed, policy_index)
    except UnsavedJokerShake:
        return {"index": index, "seed": seed, "entry_shop": True, "root": None,
                "snapshot_exclusion": "unsaved_joker_shake"}
    row = {"index": index, "seed": seed, "entry_shop": root is not None, "root": None}
    if not swaps:
        return row
    public, features = ab.public_features(root, prior.swap_pairs(swaps))
    predictions = {name: choose(MODELS[name], public, features) for name in METHODS}
    key = f"ante5-swap-diversity-v1:{namespace}:validation:{seed}"
    seeds, labels, cuts = sample_labels(root, rng_state, swaps, key, count)
    natural, natural_cuts = reference.label(natural_root, rng_state, swaps)
    row["root"] = {"observation_sha256": digest, "public_state": public, "pairs": features,
                   "predictions": predictions, "world_seeds": seeds, "sampled": labels, "natural": natural,
                   "sampled_truncations": cuts, "natural_truncations": natural_cuts}
    return row


def plan(smoke):
    parent_protocol = reference.OUT / "protocol.json"
    parent_report = reference.OUT / "report.json"
    parent_models = reference.OUT / "models.pt"
    parent, report = read(parent_protocol), read(parent_report)
    if (parent != reference.plan(False) or report["smoke"] or report["protocol_sha256"] != sha256(parent_protocol)
            or report["frozen"]["models_sha256"] != sha256(parent_models)):
        raise ValueError("The completed 32-world reference changed")
    existing = {}
    for split, jobs in parent["splits"].items():
        selected = jobs[:(4 if split == "train" else 2)] if smoke else jobs
        existing[split] = [[j[0], j[1], sha256(reference.OUT / split / f"{j[0]:05d}.json")] for j in selected]

    archive = read(prior.baseline.SOURCE_RUN / "protocol.json")
    fitting = {j[1] for group in existing.values() for j in group}
    smoke_evaluation = {archive["seeds"][i] for i in prior.SMOKE_INDICES}
    screen = []
    for i, seed in enumerate(archive["seeds"]):
        if seed in fitting or seed in smoke_evaluation:
            continue
        path = prior.baseline.SOURCE_RUN / "games" / f"{i:05d}.json"
        stored = read(path)
        if stored["seed"] != seed:
            raise ValueError("An archived prefix does not match the A/B manifest")
        # Nomination uses arrival at Ante 5 only, before any later outcome.
        if 5 in stored["arms"]["critic"]["reached_antes"]:
            screen.append([len(screen), seed, i])
            if len(screen) == (6 if smoke else SCREEN_GAMES):
                break
    if len(screen) != (6 if smoke else SCREEN_GAMES):
        raise ValueError("Too few archived Ante 5 prefixes")

    if smoke:
        prefixes = [(archive["seeds"][i], i) for i in prior.SMOKE_INDICES]
    else:
        prefixes = [(f"ANTE5_SWAP_DIVERSITY_V1_HELDOUT_{i:08d}", i) for i in range(VALIDATION_GAMES)]
        used = set(archive["seeds"]) | fitting | {j[1] for j in parent["jobs"]}
        used.update(j[1] for j in read(prior.OUT / "protocol.json")["jobs"])
        if used.intersection(seed for seed, _ in prefixes):
            raise ValueError("Validation reused a game seed")
    namespace = "smoke" if smoke else "full"
    jobs = [[i, seed, policy_index, namespace, 3 if smoke else 32]
            for i, (seed, policy_index) in enumerate(prefixes)]
    files = (Path(__file__).name, "run_ante5_swap_label_confirmation.py", "ante5_swap_delta_critic.py",
             "run_ante5_swap_delta_critic.py", "analyze_ante5_entry_shop.py", "shop_future_sampling.py",
             "verify_shop_future_sampling.py")
    return {"smoke": smoke, "screen": screen, "extra_count": 2 if smoke else EXTRA_SHOPS,
            "fit_worlds": 2 if smoke else 32, "existing": existing, "jobs": jobs,
            "parent_protocol_sha256": sha256(parent_protocol), "parent_report_sha256": sha256(parent_report),
            "parent_models_sha256": sha256(parent_models), "margin": MARGIN,
            "implementation": {f: sha256(Path(__file__).with_name(f)) for f in files},
            "extra_rule": "first eligible shops by fixed archived index, screened only at first Ante 5 shop",
            "snapshot_rule": "count but omit only shops whose canonical snapshot loses a visible Joker shake",
            "primary": "diverse policy minus baseline probability of reaching Ante 6 on sampled confirmation",
            "secondary": ["candidate delta prediction MSE", "diverse minus reference policy",
                          "natural RNG paired reach of Ante 6"]}


def existing_data(manifest):
    data, worlds = {}, []
    for split, jobs in manifest["existing"].items():
        items = []
        for index, seed, expected in jobs:
            path = reference.OUT / split / f"{index:05d}.json"
            if sha256(path) != expected:
                raise ValueError(f"The saved 32-world fitting row changed: {path}")
            row = read(path)
            if (row["index"], row["seed"]) != (index, seed):
                raise ValueError(f"The saved fitting row disagrees with its manifest: {path}")
            count = manifest["fit_worlds"]
            labels = (row["old_worlds"] + row["new_worlds"])[:count]
            worlds.extend((row["old_world_seeds"] + row["new_world_seeds"])[:count])
            items.append(training_row(row, labels))
        data[split] = items
    return data, worlds


def training_row(row, labels):
    return {"public_state": row["public_state"], "pairs": row["pairs"],
            "target_delta": reference.deltas(labels).tolist()}


def freeze(out, data, extra, manifest):
    path, marker = out / "models.pt", out / "frozen.json"
    if marker.is_file():
        saved = read(marker)
        if saved["models_sha256"] != sha256(path):
            raise ValueError("The frozen models changed")
        return saved
    if (out / "games").exists():
        raise ValueError("Confirmation results exist without frozen models")
    reference_model, reference_stats = fit(data["train"], data["development"])
    if not manifest["smoke"]:
        previous = torch.load(reference.OUT / "models.pt", map_location="cpu", weights_only=True)
        if not all(torch.equal(v, previous["models"]["expanded"][k]) for k, v in reference_model.state_dict().items()):
            raise ValueError("The reference model differs from the earlier 32-world checkpoint")
    model, stats = fit(data["train"] + [training_row(r, r["sampled"]) for r in extra], data["development"])
    temp = path.with_suffix(".tmp")
    torch.save({"width": model.center.numel(), "models": {"reference": reference_model.state_dict(),
                                                          "diverse": model.state_dict()}}, temp)
    temp.replace(path)
    saved = {"models_sha256": sha256(path), "development": {"reference": reference_stats, "diverse": stats}}
    write(marker, saved)
    print("Both critics frozen before confirmation", flush=True)
    return saved


def evaluation(roots):
    draws = np.random.default_rng(50574).integers(len(roots), size=(10000, len(roots)))
    errors = {name: [] for name in ("zero", *METHODS)}
    scores = {name: {"sampled": [], "natural": [], "predicted": []} for name in METHODS}
    baseline = {"sampled": [], "natural": []}
    for root in roots:
        sampled, natural = reference.deltas(root["sampled"]), reference.deltas([root["natural"]])
        errors["zero"].append(float((sampled ** 2).mean()))
        baseline["sampled"].append(float(np.mean(np.asarray(root["sampled"])[:, 0])))
        baseline["natural"].append(root["natural"][0])
        for name in METHODS:
            selected, estimates = root["predictions"][name]
            errors[name].append(float(((np.asarray(estimates) - sampled) ** 2).mean()))
            scores[name]["sampled"].append(float(sampled[selected]) if selected is not None else 0.)
            scores[name]["natural"].append(float(natural[selected]) if selected is not None else 0.)
            if selected is not None:
                scores[name]["predicted"].append(estimates[selected])

    def compare(values, improvement_sign=1):
        v = np.asarray(values)
        benefit = improvement_sign * v
        return {"delta": float(v.mean()), "ci95": np.quantile(v[draws].mean(axis=1), [.025, .975]).tolist(),
                "shops_improved": int((benefit > 0).sum()), "shops_harmed": int((benefit < 0).sum())}

    return {"mse": {name: float(np.mean(v)) for name, v in errors.items()},
            "paired_mse": {name: compare(np.asarray(errors["diverse"]) - errors[name], improvement_sign=-1)
                           for name in ("zero", "reference")},
            "baseline_reach": {split: float(np.mean(v)) for split, v in baseline.items()},
            "against_baseline": {name: {"swaps": len(s["predicted"]),
                "mean_selected_prediction": float(np.mean(s["predicted"])) if s["predicted"] else None,
                **{split: compare(s[split]) for split in baseline}} for name, s in scores.items()},
            "diverse_minus_reference": {split: compare(np.asarray(scores["diverse"][split]) - scores["reference"][split])
                                         for split in baseline}}


def status(out):
    path = out / "protocol.json"
    if not path.is_file():
        print(f"Run has not started | {out}", flush=True)
        return
    p = read(path)
    for split, total in (("screen", len(p["screen"])), ("additional", p["extra_count"]), ("games", len(p["jobs"]))):
        done = len(list((out / split).glob("*.json")))
        print(f"{split} | {ab.progress_line(done, total, 0., 0)}", flush=True)
    if (out / "report.json").is_file():
        print(f"Complete | {out / 'report.json'}", flush=True)


def resume_protocol(out, expected):
    path = out / "protocol.json"
    saved = read(path)
    if saved == expected:
        return
    legacy = {k: v for k, v in expected.items() if k != "snapshot_rule"}
    files = dict(legacy["implementation"])
    files.pop("verify_shop_future_sampling.py")
    files[Path(__file__).name] = PRE_SNAPSHOT_FIX_SHA256
    legacy["implementation"] = files
    later = ("selected.json", "additional", "models.pt", "frozen.json", "games", "report.json")
    if saved != legacy or any((out / name).exists() for name in later):
        raise ValueError("The locked experiment protocol changed")
    expected_screen = {f"{j[0]:05d}.json": j for j in saved["screen"]}
    paths = list((out / "screen").glob("*.json"))
    for path in paths:
        row = read(path)
        if expected_screen.get(path.name) != [row["index"], row["seed"], row["policy_index"]]:
            raise ValueError(f"The saved screening result does not match its manifest: {path}")
    backup = out / "protocol_before_snapshot_fix.json"
    if backup.is_file() and read(backup) != saved:
        raise ValueError("The backed-up screening protocol changed")
    if not backup.is_file():
        write(backup, saved)
    write(out / "protocol.json", expected)
    print(f"Updated snapshot handling | kept {len(paths)} completed screening records", flush=True)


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
    out = (args.out_dir or (OUT.with_name(OUT.name + "_smoke_verified") if args.smoke else OUT)).resolve()
    if args.status:
        status(out)
        return
    p = plan(args.smoke)
    if args.resume:
        resume_protocol(out, p)
        if (out / "report.json").is_file():
            status(out)
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "protocol.json", p)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    fixed = (prior.baseline.EARLY_CRITIC,)
    screens = prior.collect(out / "screen", p["screen"], screen_game, args.workers, ab.init_worker, fixed)
    eligible = [r for r in screens if r["candidate_count"]]
    if len(eligible) < p["extra_count"]:
        raise ValueError("The fixed screening panel did not produce enough swap shops")
    namespace = "smoke" if args.smoke else "full"
    selected = [[i, r["seed"], r["policy_index"], r["observation_sha256"], r["candidate_count"], namespace, p["fit_worlds"]]
                for i, r in enumerate(eligible[:p["extra_count"]])]
    selected_path = out / "selected.json"
    if selected_path.is_file():
        if read(selected_path) != selected:
            raise ValueError("The selected training shop list changed")
    else:
        write(selected_path, selected)
    extra = prior.collect(out / "additional", selected, label_game, args.workers, ab.init_worker, fixed)
    data, world_seeds = existing_data(p)
    frozen = freeze(out, data, extra, p)
    validation = prior.collect(out / "games", p["jobs"], validation_game, args.workers,
                               init_validation, (out / "models.pt", frozen["models_sha256"]))
    roots = [r["root"] for r in validation if r["root"] is not None]
    if not roots:
        raise ValueError("No fresh validation shop had eligible swaps")
    world_seeds += [seed for root in (*extra, *roots) for seed in root["world_seeds"]]
    if len(set(world_seeds)) != len(world_seeds):
        raise ValueError("A sampled future was reused")
    coverage = {"reference_train": len(data["train"]), "diverse_train": len(data["train"]) + len(extra),
                "development": len(data["development"]), "eligible_screened": len(eligible),
                "validation_games": len(validation), "validation_shops": sum(r["entry_shop"] for r in validation),
                "validation_eligible": len(roots), "distinct_sampled_worlds": len(world_seeds),
                "screen_snapshot_exclusions": sum(bool(r.get("snapshot_exclusion")) for r in screens),
                "validation_snapshot_exclusions": sum(bool(r.get("snapshot_exclusion")) for r in validation),
                "new_training_truncations": sum(r["truncations"] for r in extra),
                "validation_sampled_truncations": sum(r["sampled_truncations"] for r in roots),
                "validation_natural_truncations": sum(r["natural_truncations"] for r in roots)}
    write(out / "report.json", {"protocol_sha256": sha256(out / "protocol.json"), "smoke": args.smoke,
                                "coverage": coverage, "frozen": frozen, "summary": evaluation(roots),
                                "elapsed_seconds": time.monotonic() - started})
    status(out)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Completed work is preserved. Resume with --resume.", flush=True)
        raise SystemExit(130) from None
