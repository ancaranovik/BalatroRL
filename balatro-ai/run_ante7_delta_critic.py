"""Train the Ante 7 paired-delta critic and confirm it on a separate seed bank."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path
import random
import time

import torch

import evaluate_shop_swap_critic as ab
from analyze_ante67_shop_upgrades import SOURCE_RUN, continuation, first_shop
from analyze_counterfactual import action_key
from analyze_violet_vessel_shop import CAP, Option, canonical_shop, options_for, scenarios
from ante7_delta_critic import DeltaCritic, evaluate, fit, predict
from ante7_upgrade_critic import Ante7Critic, MARGIN, METRICS
from replay_recording import observation_digest
from run_ante7_upgrade_critic import OUT as V1, SPLITS, paired_labels, public_features
from run_b433 import read, write
from shop_future_sampling import sample_shop_future
from train_b44 import sha256


OUT = ab.RUNS / "ante7_delta_critic_v2"
EARLY_CRITIC = ab.OFFLINE_RUN / "critics.pt"
PUBLIC_FIELDS = ("public_state", "public_actions", "different_actions")


def labels_for(world, options, different):
    indices = [0, *different]
    outcomes, cuts = paired_labels(world, [options[i] for i in indices])
    by_index = dict(zip(indices, outcomes, strict=True))
    return [by_index.get(i, outcomes[0]) for i in range(len(options))], cuts


@torch.inference_mode()
def one_game(job):
    seed = job["seed"]
    env = first_shop(seed, job["policy_index"], 7)
    record = {"seed": seed, "index": job["index"], "root": None}
    if env is None:
        if "source" in job:
            raise ValueError(f"An archived shop failed to replay: {seed}")
        return record
    root, ids_changed = canonical_shop(env)
    observation = observation_digest(root._state.observation)
    option_key = job.get("option_key", "ante7-delta-v2:public:" + observation)
    options, direct_count, swap_count = options_for(root, random.Random("options:" + option_key))
    options[0] = Option("standard", {"kind": "standard"}, ())
    first_move = action_key(ab.cf.MODEL.act([root._state], deterministic=True).decisions[0])
    different = [i for i, o in enumerate(options[1:], 1) if o.moves != (first_move,)]
    public_state, public_actions = public_features(root, options)
    data = {"seed": seed, "step": root._env.episode_length,
            "observation_sha256": observation,
            "public_state": public_state, "public_actions": public_actions, "options": [o.label for o in options],
            "different_actions": different, "standard_first_move": first_move,
            "direct_count": direct_count, "swap_count": swap_count}
    if "source" in job:
        path = Path(job["source"])
        if sha256(path) != job["source_sha256"]:
            raise ValueError(f"Archived game changed: {path}")
        old = read(path)["root"]
        keys = ("seed", "step", "observation_sha256", "public_state", "public_actions", "options")
        if any(data[k] != old[k] for k in keys):
            raise ValueError(f"Replayed Ante 7 public state or options changed: {seed}")
        no_ops = set(range(1, len(options))) - set(different)
        if any(row[i] != row[0] for row in old["sampled"] for i in no_ops):
            raise ValueError(f"An archived duplicate did not match standard: {seed}")
        data.update({k: old[k] for k in ("sampled", "world_seeds", "sampled_truncations")})
    else:
        natural, cuts = labels_for(root, options, different)
        if ids_changed and continuation(root, options[0]) != continuation(env, options[0]):
            raise ValueError(f"Canonical tracking IDs changed natural play: {seed}")
        worlds = scenarios(job["world_key"], job["world_count"])
        data.update(natural=[natural], natural_truncations=cuts, world_seeds=worlds,
                    sampled=[], sampled_truncations=0)
        for world_seed in worlds:
            outcomes, cuts = labels_for(sample_shop_future(root, world_seed), options, different)
            data["sampled"].append(outcomes)
            data["sampled_truncations"] += cuts
    record["root"] = data
    return record


def plan(legacy_dir, smoke):
    previous = read(legacy_dir / "protocol.json")
    report = read(legacy_dir / "report.json")
    hashes = {"source_sha256": sha256(ab.SOURCE), "critic_sha256": sha256(EARLY_CRITIC),
              "script_sha256": sha256(Path(ab.__file__))}
    protocol_hash = sha256(legacy_dir / "protocol.json")
    legacy_hash = sha256(legacy_dir / "critics.pt")
    archive_path = SOURCE_RUN / "protocol.json"
    if (previous["checkpoints"] != hashes or previous["archive_protocol_sha256"] != sha256(archive_path)
            or report["protocol_sha256"] != protocol_hash or report["critic_sha256"] != legacy_hash
            or previous["smoke"] != smoke or report["smoke"] != smoke
            or previous["jackdaw"] != version("jackdaw") or previous["torch"] != str(torch.__version__)):
        raise ValueError("The frozen v1 inputs or runtime do not match its completed report")
    here = Path(__file__).parent
    implementation = {name: sha256(here / name) for name in previous["implementation"]}
    if implementation != previous["implementation"]:
        raise ValueError("A replay dependency changed since the archived experiment")
    implementation.update({name: sha256(here / name) for name in (Path(__file__).name, "ante7_delta_critic.py")})

    splits = {}
    for split in SPLITS[:2]:
        jobs = splits[split] = []
        for old_i, seed, policy_index, namespace, _, _ in previous["splits"][split]:
            path = legacy_dir / split / f"{old_i:05d}.json"
            saved = read(path)
            if (saved["index"], saved["seed"]) != (old_i, seed):
                raise ValueError(f"Archived game does not match the v1 manifest: {path}")
            if saved["root"] is not None:
                jobs.append({"index": len(jobs), "seed": seed, "policy_index": policy_index,
                             "option_key": f"ante7-critic-v1:{namespace}:{split}:{seed}",
                             "source": str(path), "source_sha256": sha256(path)})
        if len(jobs) != report["coverage"][split]["shops"]:
            raise ValueError(f"Archived shop count changed in {split}")

    if smoke:
        seeds = [(seed, index) for _, seed, index, *_ in previous["splits"]["confirmation"]]
    else:
        seeds = [(f"ANTE7DELTA_V2_CONFIRMATION_{i:08d}", i) for i in range(2048)]
        excluded = set(read(archive_path)["seeds"])
        excluded.update(job[1] for group in previous["splits"].values() for job in group)
        if excluded.intersection(seed for seed, _ in seeds):
            raise ValueError("A confirmation seed has been used in the prior experiment")
    namespace = "smoke" if smoke else "full"
    splits["confirmation"] = [
        {"index": i, "seed": seed, "policy_index": policy_index,
         "world_key": f"ante7-delta-v2:{namespace}:confirmation:worlds:{seed}", "world_count": 3 if smoke else 24}
        for i, (seed, policy_index) in enumerate(seeds)
    ]
    all_seeds = [job["seed"] for jobs in splits.values() for job in jobs]
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("An original game seed appeared in two splits")
    return {"smoke": smoke, "splits": splits, "metrics": list(METRICS), "margin": MARGIN, "action_cap": CAP,
            "checkpoints": hashes, "prior_protocol_sha256": protocol_hash, "prior_critic_sha256": legacy_hash,
            "prior_report_sha256": sha256(legacy_dir / "report.json"), "implementation": implementation,
            "jackdaw": previous["jackdaw"], "torch": previous["torch"],
            "target": "mean paired candidate minus standard outcome, with equal shop weight",
            "confirmation_candidate_sampling": "deterministic from the public observation digest",
            "primary": "sampled confirmation reach Ante 8, paired-delta critic minus standard"}


def progress(split, done, total):
    print(f"{split}: {done}/{total} ({done / total:.1%})", flush=True)


def collect(out, split, jobs, pool, workers):
    folder = out / split
    folder.mkdir(exist_ok=True)
    paths = [folder / f"{j['index']:05d}.json" for j in jobs]
    pending = [(job, path) for job, path in zip(jobs, paths, strict=True) if not path.is_file()]
    done = len(jobs) - len(pending)
    progress(split, done, len(jobs))
    batch_size = 4 * workers
    for start in range(0, len(pending), batch_size):
        futures = {pool.submit(one_game, job): path for job, path in pending[start:start + batch_size]}
        for future in as_completed(futures):
            write(futures[future], future.result())
            done += 1
            if done % 8 == 0 or done == len(jobs):
                progress(split, done, len(jobs))
    rows = [read(path) for path in paths]
    if [(r["index"], r["seed"]) for r in rows] != [(j["index"], j["seed"]) for j in jobs]:
        raise ValueError(f"The saved game records do not match the {split} manifest")
    return [r["root"] for r in rows if r["root"] is not None]


def freeze(out, train, development):
    path = out / "critic.pt"
    marker = out / "frozen.json"
    if marker.is_file():
        saved = read(marker)
        if saved["critic_sha256"] != sha256(path):
            raise ValueError("The frozen paired-delta checkpoint changed")
    else:
        if (out / "confirmation").exists():
            raise ValueError("Confirmation exists without a frozen checkpoint")
        model, stats = fit(train, development)
        temporary = path.with_suffix(".tmp")
        torch.save({"width": model.center.numel(), "weights": model.state_dict(), "development": stats}, temporary)
        temporary.replace(path)
        write(marker, {"critic_sha256": sha256(path)})
        print(f"Paired-delta critic frozen at epoch {stats['epoch']}", flush=True)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = DeltaCritic(saved["width"])
    model.load_state_dict(saved["weights"])
    return model.eval(), saved["development"]


def status(out):
    manifest = read(out / "protocol.json")
    for split, jobs in manifest["splits"].items():
        progress(split, len(list((out / split).glob("*.json"))), len(jobs))
    if (out / "report.json").is_file():
        print(f"Complete | {out / 'report.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Worker count must be positive")
    out = (args.out_dir or (OUT.with_name("ante7_delta_critic_v2_smoke") if args.smoke else OUT)).resolve()
    if args.status:
        if not (out / "protocol.json").is_file():
            print(f"Run has not started | {out}", flush=True)
            return
        status(out)
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    legacy_dir = V1.with_name("ante7_upgrade_critic_smoke") if args.smoke else V1
    manifest = plan(legacy_dir, args.smoke)
    if args.resume:
        if read(out / "protocol.json") != manifest:
            raise ValueError("The fixed experiment protocol changed")
        if (out / "report.json").is_file():
            status(out)
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "protocol.json", manifest)
    print(f"Output: {out}", flush=True)
    jobs = manifest["splits"]
    started = time.monotonic()
    with ProcessPoolExecutor(args.workers, initializer=ab.init_worker, initargs=(EARLY_CRITIC,)) as pool:
        train = collect(out, "train", jobs["train"], pool, args.workers)
        dev = collect(out, "development", jobs["development"], pool, args.workers)
        model, development = freeze(out, train, dev)
        confirmation = collect(out, "confirmation", jobs["confirmation"], pool, args.workers)
    if not confirmation:
        raise ValueError("No Ante 7 shop in the confirmation split")
    worlds = [seed for data in (train, dev, confirmation) for r in data for seed in r["world_seeds"]]
    if len(set(worlds)) != len(worlds):
        raise ValueError("A scenario seed was reused across splits")

    legacy_path = legacy_dir / "critics.pt"
    if sha256(legacy_path) != manifest["prior_critic_sha256"]:
        raise ValueError("The frozen v1 checkpoint changed")
    saved = torch.load(legacy_path, map_location="cpu", weights_only=True)
    legacy = Ante7Critic(saved["width"])
    legacy.load_state_dict(saved["models"]["upgrade"])
    public = [{field: row[field] for field in PUBLIC_FIELDS} for row in confirmation]
    scored = predict(model, legacy.eval(), public)
    coverage = {}
    for split, data in zip(SPLITS, (train, dev, confirmation), strict=True):
        coverage[split] = {"games": len(jobs[split]), "shops": len(data),
                           "shops_with_distinct_action": sum(bool(r["different_actions"]) for r in data),
                           "duplicate_actions": sum(len(r["options"]) - 1 - len(r["different_actions"]) for r in data),
                           "sampled_worlds": sum(len(r["world_seeds"]) for r in data),
                           "sampled_truncations": sum(r["sampled_truncations"] for r in data),
                           "natural_truncations": sum(r.get("natural_truncations", 0) for r in data)}
    rows = [{"seed": root["seed"], **score} for root, score in zip(confirmation, scored, strict=True)]
    selected_types = {arm: dict(Counter(r["options"][p["choices"][arm]]["kind"]
                                        for r, p in zip(confirmation, scored, strict=True)))
                      for arm in ("v1", "v1_filtered", "delta")}
    write(out / "report.json", {"protocol_sha256": sha256(out / "protocol.json"), "smoke": args.smoke,
                                "critic_sha256": read(out / "frozen.json")["critic_sha256"],
                                "metrics": list(METRICS), "coverage": coverage, "development": development,
                                "selected_types": selected_types, "summary": evaluate(confirmation, scored),
                                "games": rows, "elapsed_seconds": time.monotonic() - started})
    print(f"Complete | {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Saved games and the frozen critic are preserved. Resume with --resume.", flush=True)
        raise SystemExit(130) from None
