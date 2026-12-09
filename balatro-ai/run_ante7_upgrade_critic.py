"""Train and confirm an offline public upgrade critic for Ante 7 shops."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
import random
import time

import torch
from jackdaw.env import ActionType as A

import evaluate_shop_swap_critic as ab
from analyze_ante67_shop_upgrades import SOURCE_RUN, continuation, first_shop
from analyze_violet_vessel_shop import CAP, Option, canonical_shop, options_for, scenarios
from ante7_upgrade_critic import Ante7Critic, MARGIN, METRICS, MODES, evaluate, fit, predict
from replay_recording import observation_digest
from run_b433 import read, write
from shop_future_sampling import sample_shop_future
from train_b44 import sha256


OUT = ab.RUNS / "ante7_upgrade_critic_v1"
SPLITS = ("train", "development", "confirmation")
ACTION_TYPES = ("standard", "swap", "BuyCard", "BuyAndUse", "RedeemVoucher", "OpenBooster", "UseConsumable")


def public_features(root, options):
    state = root._state
    features = ab.cf.MODEL.encode([state.observation])
    width = ab.cf.MODEL.config.embedding_dim
    empty = [0.] * width
    public_actions = []
    for option in options:
        sold, acquired = empty, empty
        sale, cost = 0., 0.
        if option.kind == "swap":
            sold = features.rows("jokers", 0)[option.moves[0][1]].tolist()
            acquired = features.rows("shop_jokers", 0)[option.moves[1][1]].tolist()
            sale, cost = option.label["sell_cost"] / 10., option.label["buy_cost"] / 10.
        elif option.moves:
            name, entity, _ = option.moves[0]
            area = state.actions.entity_area(A[name])
            acquired = features.rows(area, 0)[entity].tolist()
            cost = (option.label.get("cost") or 0.) / 10.
        kind_flags = [float(kind == option.kind) for kind in ACTION_TYPES]
        public_actions.append([*sold, *acquired, sale, cost, *kind_flags])
    return features.context[0].tolist(), public_actions


def paired_labels(world, options):
    origin = world._game.state_hash()
    results = [continuation(world, option) for option in options]
    if world._game.state_hash() != origin:
        raise RuntimeError("An intervention changed the immutable sampled future")
    if any(r["won"] and not r["reached_ante8"] for r in results):
        raise RuntimeError("A win must pass through Ante 8")
    return [[r[m] for m in METRICS] for r in results], sum(r["truncated"] for r in results)


@torch.inference_mode()
def one_game(job):
    index, seed, policy_index, namespace, split, world_count = job
    env = first_shop(seed, policy_index, 7)
    record = {"seed": seed, "index": index, "root": None}
    if env is None:
        return record
    root, id_change = canonical_shop(env)
    key = f"ante7-critic-v1:{namespace}:{split}:{seed}"
    options, direct_count, swap_count = options_for(root, random.Random("options:" + key))
    standard = Option("standard", {"kind": "standard"}, ())
    options[0] = standard
    natural_control = continuation(env, standard) if id_change else None
    if id_change and continuation(root, standard) != natural_control:
        raise RuntimeError("A changed card-tracking ID altered the natural continuation")
    state, actions = public_features(root, options)
    worlds = scenarios(key + ":worlds", world_count)
    labels = []
    cuts = 0
    for seed_world in worlds:
        outcomes, truncated = paired_labels(sample_shop_future(root, seed_world), options)
        labels.append(outcomes)
        cuts += truncated
    data = {"seed": seed, "step": root._env.episode_length,
            "observation_sha256": observation_digest(root._state.observation),
            "public_state": state, "public_actions": actions, "options": [o.label for o in options],
            "direct_count": direct_count, "swap_count": swap_count, "sampled": labels,
            "world_seeds": worlds, "sampled_truncations": cuts}
    if split == "confirmation":
        natural, cuts = paired_labels(root, options)
        data.update(natural=[natural], natural_truncations=cuts)
    record["root"] = data
    return record


def historical_roots(parent, count):
    # Old A/B seeding restricts collection to games that reached Ante 7.
    # No win, Ante 8 result, shop action, or future label is used for nomination.
    seeds = []
    for index, seed in enumerate(parent["seeds"]):
        record = read(SOURCE_RUN / "games" / f"{index:05d}.json")
        if record["seed"] != seed:
            raise ValueError("An archived game does not match its seed")
        if 7 in record["arms"]["critic"]["reached_antes"]:
            seeds.append((seed, index))
            if len(seeds) == count:
                return seeds
    raise ValueError("The archive has too few previously reached Ante 7 seeds")


def make_jobs(parent, smoke):
    counts = (5, 3, 4) if smoke else (192, 1024, 1536)
    worlds = (2, 2, 3) if smoke else (8, 12, 24)
    archived = historical_roots(parent, sum(counts) if smoke else counts[0])
    namespace = "smoke" if smoke else "full"
    offset = 0
    jobs = {}
    for split, count, n_worlds in zip(SPLITS, counts, worlds, strict=True):
        if smoke:
            rows = archived[offset:offset + count]
        elif split == "train":
            rows = archived
        else:
            rows = [(f"ANTE7CRITIC_V1_{split.upper()}_{i:08d}", i) for i in range(count)]
        jobs[split] = [[i, seed, policy_index, namespace, split, n_worlds]
                       for i, (seed, policy_index) in enumerate(rows)]
        offset += count
    seeds = [job[1] for split in jobs.values() for job in split]
    if len(set(seeds)) != len(seeds):
        raise ValueError("An original game seed appeared in two splits")
    if not smoke and set(parent["seeds"]).intersection(j[1] for s in SPLITS[1:] for j in jobs[s]):
        raise ValueError("A held-out game seed is already in the archive")
    return jobs


def collect(root, split, jobs, pool, batch_size):
    out = root / split
    out.mkdir(exist_ok=True)
    pending = [job for job in jobs if not (out / f"{job[0]:05d}.json").is_file()]
    already = len(jobs) - len(pending)
    print(f"{split}: {already}/{len(jobs)} games", flush=True)
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        for done, (job, record) in enumerate(zip(batch, pool.map(one_game, batch), strict=True), already + start + 1):
            write(out / f"{job[0]:05d}.json", record)
            if done % 8 == 0 or done == len(jobs):
                print(f"{split}: {done}/{len(jobs)} ({done / len(jobs):.1%})", flush=True)
    data = [read(out / f"{job[0]:05d}.json") for job in jobs]
    if [(r["index"], r["seed"]) for r in data] != [(j[0], j[1]) for j in jobs]:
        raise ValueError(f"Saved game records disagree with the {split} manifest")
    return [r["root"] for r in data if r["root"] is not None]


def freeze(out, train, dev):
    path = out / "critics.pt"
    if path.is_file():
        weights = torch.load(path, map_location="cpu", weights_only=True)
        models = {mode: Ante7Critic(weights["width"]) for mode in MODES}
        for mode, model in models.items():
            model.load_state_dict(weights["models"][mode])
            model.eval()
        return models, weights["development"]
    models, development = {}, {}
    for mode in MODES:
        models[mode], development[mode] = fit(train, dev, mode)
        print(f"Frozen {mode} at epoch {development[mode]['epoch']}", flush=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"width": models["upgrade"].center.numel(), "development": development,
                "models": {name: net.state_dict() for name, net in models.items()}}, temporary)
    temporary.replace(path)
    return models, development


def status(out):
    manifest = read(out / "protocol.json")
    for split, jobs in manifest["splits"].items():
        print(f"{split}: {len(list((out / split).glob('*.json')))}/{len(jobs)} games", flush=True)
    if (out / "report.json").is_file():
        print(f"Complete | {out / 'report.json'}", flush=True)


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
    out = (args.out_dir or (OUT.with_name("ante7_upgrade_critic_smoke") if args.smoke else OUT)).resolve()
    if args.status:
        status(out)
        return
    parent_path = SOURCE_RUN / "protocol.json"
    parent = read(parent_path)
    critic = ab.OFFLINE_RUN / "critics.pt"
    hashes = {"source_sha256": sha256(ab.SOURCE), "critic_sha256": sha256(critic), "script_sha256": sha256(Path(ab.__file__))}
    if any(parent[k] != v for k, v in hashes.items()):
        raise ValueError("The frozen early policy or its A/B evaluator changed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jobs = make_jobs(parent, args.smoke)
    modules = (Path(__file__).name, "ante7_upgrade_critic.py", "analyze_ante67_shop_upgrades.py",
               "analyze_violet_vessel_shop.py", "shop_future_sampling.py", "actor_critic.py")
    manifest = {"checkpoints": hashes, "archive_protocol_sha256": sha256(parent_path),
                "jackdaw": version("jackdaw"), "torch": str(torch.__version__),
                "implementation": {f: sha256(Path(__file__).with_name(f)) for f in modules},
                "splits": jobs, "smoke": args.smoke, "metrics": list(METRICS), "action_cap_per_group": CAP,
                "margin": MARGIN, "root_rule": "first shop at Ante 7 before the ordinary policy acts",
                "train_seed_rule": "first 192 critic-arm seeds with recorded reach of Ante 7 from the existing A/B",
                "primary_metric": "confirmation sampled reach Ante 8, upgrade critic minus standard",
                "choice_rule": "best predicted reach Ante 8 gain at least five percentage points, otherwise standard"}
    if args.resume:
        if read(out / "protocol.json") != manifest:
            raise ValueError("The fixed data or model protocol changed")
        if (out / "report.json").is_file():
            status(out)
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "protocol.json", manifest)
    print(f"Output: {out}", flush=True)
    started = time.monotonic()
    batch_size = args.workers * 2
    with ProcessPoolExecutor(args.workers, initializer=ab.init_worker, initargs=(critic,)) as pool:
        train = collect(out, "train", jobs["train"], pool, batch_size)
        dev = collect(out, "development", jobs["development"], pool, batch_size)
        models, development = freeze(out, train, dev)
        confirmation = collect(out, "confirmation", jobs["confirmation"], pool, batch_size)
    if not confirmation:
        raise ValueError("No Ante 7 shops in the confirmation split")
    worlds = [s for r in (*train, *dev, *confirmation) for s in r["world_seeds"]]
    if len(set(worlds)) != len(worlds):
        raise RuntimeError("A future scenario seed was reused across splits")
    predictions = predict(models, confirmation)
    results, selections = evaluate(confirmation, predictions)
    rows = [{"seed": r["seed"], "choices": c, "predictions": p}
            for r, c, p in zip(confirmation, selections, predictions, strict=True)]
    coverage = {split: {"games": len(jobs[split]), "shops": len(data),
                       "shops_with_upgrade": sum(len(r["options"]) > 1 for r in data),
                       "sampled_worlds": sum(len(r["world_seeds"]) for r in data),
                       "sampled_truncations": sum(r["sampled_truncations"] for r in data)}
                for split, data in zip(SPLITS, (train, dev, confirmation), strict=True)}
    selected_types = Counter(r["options"][c["upgrade"]]["kind"] for r, c in zip(confirmation, selections, strict=True))
    write(out / "report.json", {"protocol_sha256": sha256(out / "protocol.json"), "critic_sha256": sha256(out / "critics.pt"),
                                "coverage": coverage, "development": development, "metrics": list(METRICS),
                                "selected_types": dict(selected_types), "summary": results, "games": rows,
                                "smoke": args.smoke, "elapsed_seconds": time.monotonic() - started})
    print(f"Complete | {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Saved games and frozen critics are preserved. Resume with --resume.", flush=True)
        raise SystemExit(130) from None
