"""Collect matched shop outcomes, fit public critics, and score untouched game roots."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
import random
import time

import numpy as np
import torch
from jackdaw.core import random_seed
from jackdaw.env import ActionType as A

import analyze_counterfactual as cf
from analyze_shop_swap_horizons import reaches, score_suffix, step
from factored_environment import FactoredEnvironment
from replay_recording import observation_digest
from reward_function import RewardConfig, make_reward
from run_b433 import read, write
from run_shop_replacement import SOURCE, SOURCE_SHA256
from shop_future_sampling import sample_shop_future
from shop_replacement import compound_pairs
from shop_swap_critic import HORIZONS, MODES, SWAP_MARGIN, ShopCritic, evaluate, fit, predict
from train_b44 import sha256


RUNS = SOURCE.parents[2]
SPLITS = ("train", "development", "confirmation")
ANTES = (2, 3, 4, 5)
PAIR_CAP = 4


def game_root(seed, target_ante):
    config = cf.CONFIG
    env = FactoredEnvironment(back_keys=[config["deck"]], stakes=[config["stake"]],
                              max_steps=config["max_steps"], information_mode=config["information_mode"],
                              reward_fn=make_reward(config["reward_profile"], RewardConfig(**config["reward_config"])))
    state = env.reset(seed=seed)
    while env.player_view["game"]["ante"] <= target_ante:
        decision = cf.MODEL.act([state], deterministic=True).decisions[0]
        if (env.player_view["game"]["ante"] == target_ante and decision.action_type == A.NextRound
                and env._env.episode_length + 3 <= config["max_steps"]):
            pairs = compound_pairs(env.player_view, state.actions)
            if pairs:
                return env, pairs
        result = cf.checked_step(env, decision)
        if result.terminated or result.truncated:
            break
        state = result.state
    return None, ()


def public_features(env, pairs):
    features = cf.MODEL.encode([env._state.observation])
    view = env.player_view
    sold = features.rows("jokers", 0)
    bought = features.rows("shop_jokers", 0)
    info = []
    for i, j in pairs:
        old, new = view["jokers"][i], view["shop"]["jokers"][j]
        info.append({"sell": old["key"], "buy": new["key"], "sell_slot": i, "buy_slot": j,
                     "sold_embedding": sold[i].tolist(), "bought_embedding": bought[j].tolist(),
                     "sell_cost": old["sell_cost"], "buy_cost": new["cost"]})
    return features.context[0].tolist(), info


def paired_labels(world, pairs):
    origin = world._game.state_hash()
    start = world.blinds_beaten
    results = [score_suffix(cf.clone_env(world), start)]
    offers = world.player_view["shop"]["jokers"]
    for i, j in pairs:
        branch = cf.clone_env(world)
        sale = step(branch, A.SellJoker, i)
        if sale.truncated or sale.terminated or branch.player_view["phase"] != "shop":
            raise RuntimeError("Sale ended the shop")
        if branch.player_view["shop"]["jokers"][j]["id"] != offers[j]["id"]:
            raise RuntimeError("The planned purchase changed after the sale")
        bought = step(branch, A.BuyCard, j)
        if bought.terminated or bought.truncated:
            raise RuntimeError("Purchase ended the episode before leaving the shop")
        results.append(score_suffix(branch, start))
    if world._game.state_hash() != origin:
        raise RuntimeError("A paired intervention changed the original world")
    return [[reaches(r, horizon) for horizon in HORIZONS] for r in results], sum(r["truncated"] for r in results)


@torch.inference_mode()
def collect_game(job):
    split, index, seed, ante, world_count = job
    root, pairs = game_root(seed, ante)
    record = {"seed": seed, "target_ante": ante, "root": None}
    if root is None:
        return record
    pair_rng = np.random.default_rng([47033, SPLITS.index(split), index])
    indices = sorted(pair_rng.choice(len(pairs), min(PAIR_CAP, len(pairs)), replace=False).tolist())
    choices = [pairs[i] for i in indices]
    features, candidates = public_features(root, choices)
    rng = random.Random(f"critic-world-v1:{seed}")
    worlds = [random_seed(rng) for _ in range(world_count)]
    if len(set(worlds)) != world_count:
        raise RuntimeError("Duplicate world seed inside a group")
    sampled = []
    truncations = 0
    for world_seed in worlds:
        labels, cut = paired_labels(sample_shop_future(root, world_seed), choices)
        sampled.append(labels)
        truncations += cut
    trial = {"seed": seed, "ante": ante, "step": root._env.episode_length,
             "observation_sha256": observation_digest(root._state.observation), "public_state": features,
             "legal_pairs": len(pairs), "pairs": candidates, "sampled": sampled,
             "world_seeds": worlds, "sampled_truncations": truncations}
    if split == "confirmation":
        natural, cut = paired_labels(root, choices)
        trial.update(natural=[natural], natural_truncations=cut)
    return {**record, "root": trial}


def collect_split(root, split, jobs, pool, batch_size):
    out = root / split
    out.mkdir(exist_ok=True)
    pending = [j for j in jobs if not (out / f"{j[1]:05d}.json").is_file()]
    offset = len(jobs) - len(pending)
    print(f"{split}: {offset}/{len(jobs)} games", flush=True)
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        for done, (job, record) in enumerate(zip(batch, pool.map(collect_game, batch), strict=True), offset + start + 1):
            write(out / f"{job[1]:05d}.json", record)
            if done % 4 == 0 or done == len(jobs):
                print(f"{split}: {done}/{len(jobs)} games", flush=True)
    records = [read(out / f"{job[1]:05d}.json") for job in jobs]
    if [r["seed"] for r in records] != [j[2] for j in jobs]:
        raise ValueError(f"Wrong game seeds in {split}")
    return [record["root"] for record in records if record["root"] is not None]


def train_or_load(root, train, dev):
    path = root / "critics.pt"
    if path.is_file():
        frozen = torch.load(path, map_location="cpu", weights_only=True)
        models = {m: ShopCritic(frozen["width"]) for m in MODES}
        for name, model in models.items():
            model.load_state_dict(frozen["weights"][name])
            model.eval()
        return models, frozen["validation"]
    models, validation = {}, {}
    for mode in MODES:
        models[mode], validation[mode] = fit(train, dev, mode)
        print(f"Frozen {mode} critic at development epoch {validation[mode]['epoch']}", flush=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"width": models["pair"].center.numel(), "weights": {m: model.state_dict() for m, model in models.items()},
                "validation": validation}, temporary)
    temporary.replace(path)
    return models, validation


def status(root):
    manifest = read(root / "protocol.json")
    for split, jobs in manifest["splits"].items():
        done = len(list((root / split).glob("*.json")))
        print(f"{split}: {done}/{len(jobs)} games")
    if (root / "report.json").is_file():
        print(f"Complete | {root / 'report.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Workers must be positive")
    root = (args.out_dir or RUNS / ("shop_swap_critic_smoke" if args.smoke else "shop_swap_critic_v1")).resolve()
    if args.status:
        status(root)
        return
    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("Frozen Shop Credit checkpoint changed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    games = (12, 8, 8) if args.smoke else (256, 96, 128)
    worlds = (2, 2, 3) if args.smoke else (8, 8, 16)
    namespace = "SWAPCRITIC_SMOKE" if args.smoke else "SWAPCRITIC_V1"
    splits = {split: [[split, i, f"{namespace}_{split.upper()}_{i:08d}", ANTES[i % len(ANTES)], n_worlds]
                     for i in range(n_games)] for split, n_games, n_worlds in zip(SPLITS, games, worlds, strict=True)}
    files = (Path(__file__).name, "shop_swap_critic.py", "shop_future_sampling.py", "analyze_shop_swap_horizons.py")
    manifest = {"source_sha256": SOURCE_SHA256, "jackdaw": version("jackdaw"), "torch": str(torch.__version__),
                "implementation": {f: sha256(Path(__file__).with_name(f)) for f in files},
                "splits": splits, "horizons": list(HORIZONS), "pair_cap": PAIR_CAP, "swap_margin": SWAP_MARGIN,
                "primary_metric": "confirmation sampled H3 pair critic minus keep, paired by original game",
                "decision_rule": "Choose the sampled pair with maximum predicted H3 lift at or above 5 pp; otherwise keep."}
    if args.resume:
        if read(root / "protocol.json") != manifest:
            raise ValueError("Run protocol changed; use the original settings or a new output directory")
        if (root / "report.json").is_file():
            status(root)
            return
    else:
        root.mkdir(parents=True, exist_ok=False)
        write(root / "protocol.json", manifest)
    started = time.monotonic()
    print(f"Logs and reports: {root}", flush=True)
    batch_size = args.workers * 2
    with ProcessPoolExecutor(args.workers, initializer=cf.init_worker, initargs=(SOURCE,)) as pool:
        train = collect_split(root, "train", splits["train"], pool, batch_size)
        dev = collect_split(root, "development", splits["development"], pool, batch_size)
        models, validation = train_or_load(root, train, dev)
        test = collect_split(root, "confirmation", splits["confirmation"], pool, batch_size)
    if not test:
        raise ValueError("The confirmation split contained no eligible shops")
    synthetic = [seed for row in (*train, *dev, *test) for seed in row["world_seeds"]]
    if len(synthetic) != len(set(synthetic)):
        raise RuntimeError("A simulator world seed was reused across shop roots")
    predictions = predict(models, test)
    summary, rows = evaluate(test, predictions)
    result = {"smoke": args.smoke, "horizons": list(HORIZONS), "validation": validation,
              "coverage": {split: dict(sorted(Counter(row["ante"] for row in rows).items()))
                           for split, rows in zip(SPLITS, (train, dev, test), strict=True)},
              "critic_sha256": sha256(root / "critics.pt"), "elapsed_seconds": time.monotonic() - started,
              "summary": summary, "games": [{k: row[k] for k in ("seed", "ante", "choices", "predictions")}
                                             for row in rows]}
    write(root / "report.json", result)
    print(f"Complete | {root / 'report.json'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Completed game files and any frozen critics are preserved. Resume with --resume.", flush=True)
        raise SystemExit(130) from None
