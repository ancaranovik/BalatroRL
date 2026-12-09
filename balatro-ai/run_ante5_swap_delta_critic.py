"""Fit an Ante 5 swap critic, freeze it, and evaluate complete paired games."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from jackdaw.env import ActionType as A

import analyze_ante5_entry_shop as entry
from analyze_counterfactual import action_key, clone_env
from analyze_violet_vessel_shop import act, canonical_shop, options_for
from ante5_swap_delta_critic import MARGIN, Ante5SwapDelta, choose, fit
from replay_recording import observation_digest
from run_b433 import read, write
from train_b44 import sha256


ab = entry.ab
baseline = entry.base
OUT = ab.RUNS / "ante5_entry_swap_delta_v1"
SPLITS = ("train", "development")
ARMS = ("standard", "ante5_delta")
SMOKE_INDICES = (10, 31, 3964, 56)
FULL_GAMES = 8192
MODEL = None


def candidates_at(shop):
    digest = observation_digest(shop._state.observation)
    options, _, _ = options_for(shop, random.Random("ante5-entry-options-v1:" + digest))
    return digest, options[1:]


def swap_pairs(options):
    return [(o.moves[0][1], o.moves[1][1]) for o in options]


@torch.inference_mode()
def encode_archive(job):
    index, seed, source_i, source_hash = job
    path = entry.OUT / "games" / f"{source_i:05d}.json"
    if sha256(path) != source_hash:
        raise ValueError(f"Archived game {source_i} has changed")
    row = read(path)
    root = row["root"]
    env, _ = entry.prefix(seed, source_i)
    if env is None:
        raise ValueError(f"The archived shop did not replay for {seed}")
    shop, _ = canonical_shop(env)
    digest, options = candidates_at(shop)
    first = action_key(ab.cf.MODEL.act([shop._state], deterministic=True).decisions[0])
    kept = [baseline.STANDARD, *(o for o in options if o.moves != (first,))]
    move_json = json.loads(json.dumps([o.moves for o in kept]))
    if (row["seed"] != seed or row["index"] != source_i or root["observation_sha256"] != digest
            or root["shop_step"] != shop._env.episode_length or root["options"] != [o.label for o in kept]
            or root["moves"] != move_json):
        raise ValueError(f"The public replay or its candidate list changed for {seed}")
    indices = [i for i, o in enumerate(kept) if o.kind == "swap"]
    worlds = np.asarray([[o["reached_ante6"] for o in trial] for trial in root["discovery"]], dtype=np.float32)
    targets = (worlds[:, indices] - worlds[:, [0]]).mean(axis=0)
    public_state, pairs = ab.public_features(shop, swap_pairs([kept[i] for i in indices]))
    return {"index": index, "seed": seed, "public_state": public_state, "pairs": pairs,
            "target_delta": targets.tolist(), "paired_worlds": len(worlds)}


def load_worker(path, digest):
    global MODEL
    ab.init_worker(baseline.EARLY_CRITIC)
    if sha256(path) != digest:
        raise ValueError("The frozen Ante 5 critic changed")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    MODEL = Ante5SwapDelta(saved["width"])
    MODEL.load_state_dict(saved["weights"])
    MODEL.eval()


def force_swap(env, pair):
    sell, buy = pair
    offer_id = env.player_view["shop"]["jokers"][buy]["id"]
    result = act(env, A.SellJoker, sell)
    if result.terminated or result.truncated or env.player_view["phase"] != "shop":
        raise RuntimeError("The forced sale ended the shop")
    if env.player_view["shop"]["jokers"][buy]["id"] != offer_id:
        raise RuntimeError("The forced purchase changed after selling")
    return act(env, A.BuyCard, buy)


def outcome(result, env, reached):
    return {"reached_antes": sorted(a for a in reached if 1 <= a <= 8), "won": result.won,
            "truncated": result.truncated and not result.terminated, "ante": result.ante,
            "blinds": result.blinds_beaten, "bosses": result.bosses_beaten, "steps": env._env.episode_length}


def play_swap(root, rng_state, reached, pair):
    env = clone_env(root)
    rng = np.random.default_rng(0)
    rng.bit_generator.state = rng_state
    result = force_swap(env, pair)
    visited = reached | {result.ante}
    while not (result.terminated or result.truncated):
        result = baseline.baseline_turn(env, rng)
        visited.add(result.ante)
    return outcome(result, env, visited)


@torch.inference_mode()
def evaluate_game(job):
    index, seed, policy_index, smoke = job
    config = ab.cf.CONFIG
    env = ab.FactoredEnvironment(back_keys=[config["deck"]], stakes=[config["stake"]],
                                 max_steps=config["max_steps"], information_mode=config["information_mode"],
                                 reward_fn=ab.ProgressReward())
    env.reset(seed=seed)
    rng = np.random.default_rng([ab.POLICY_RNG, policy_index])
    reached = {1}
    checked = False
    target = alternative = None
    while True:
        view = env.player_view
        ante = view["game"]["ante"]
        if not checked and ante == 5:
            phase = view["phase"]
            if phase == "shop" and view["game"]["blind_on_deck"] == "Small":
                checked = True
                digest, options = candidates_at(env)
                pairs = swap_pairs([o for o in options if o.kind == "swap"])
                target = {"shop_step": env._env.episode_length, "observation_sha256": digest,
                          "pairs": [], "predicted_deltas": [], "selected": None}
                if pairs and env._env.episode_length + 3 <= config["max_steps"]:
                    public_state, pair_features = ab.public_features(env, pairs)
                    selected, deltas = choose(MODEL, public_state, pair_features)
                    target["pairs"] = [{k: pair[k] for k in ("sell", "buy", "sell_cost", "buy_cost")}
                                       for pair in pair_features]
                    target.update(selected=selected, predicted_deltas=deltas)
                    if selected is not None:
                        alternative = play_swap(env, rng.bit_generator.state, reached, pairs[selected])
            elif phase == "blind_select":
                checked = True
        result = baseline.baseline_turn(env, rng)
        reached.add(result.ante)
        if result.terminated or result.truncated:
            break
    standard = outcome(result, env, reached)
    if smoke:
        source = read(baseline.SOURCE_RUN / "games" / f"{policy_index:05d}.json")
        expected = source["arms"]["critic"]
        expected_metrics = {k: expected["episode"][k] for k in standard if k != "reached_antes"}
        expected_metrics["reached_antes"] = [a for a in expected["reached_antes"] if 1 <= a <= 8]
        if source["seed"] != seed or standard != expected_metrics:
            raise RuntimeError(f"The standard A/B game disagrees with the archived evaluator for {seed}")
    return {"index": index, "seed": seed, "shop": target,
            "arms": {"standard": standard, "ante5_delta": alternative if alternative is not None else standard}}


def plan(smoke):
    source_protocol = entry.OUT / "protocol.json"
    report_path = entry.OUT / "report.json"
    source = read(source_protocol)
    report = read(report_path)
    if source != entry.plan(False) or report["smoke"] or report["protocol_sha256"] != sha256(source_protocol):
        raise ValueError("The finished Ante 5 pilot or its implementation changed")
    eligible = []
    for index, seed, _, _, _, _ in source["jobs"]:
        path = entry.OUT / "games" / f"{index:05d}.json"
        row = read(path)
        if (row["index"], row["seed"]) != (index, seed):
            raise ValueError(f"Ante 5 archive does not match its manifest: {path}")
        if row["root"] and any(o["kind"] == "swap" for o in row["root"]["options"]):
            eligible.append((seed, index, sha256(path)))
    random.Random(50570).shuffle(eligible)
    if smoke:
        eligible = eligible[:8]
    dev_size = max(2, len(eligible) // 5)
    groups = {"train": eligible[dev_size:], "development": eligible[:dev_size]}
    if not groups["train"]:
        raise ValueError("Too few distinct shops with archived swap labels")
    splits = {split: [[i, *row] for i, row in enumerate(group)] for split, group in groups.items()}
    archive = read(baseline.SOURCE_RUN / "protocol.json")
    if smoke:
        seeds = [archive["seeds"][i] for i in SMOKE_INDICES]
        jobs = [[i, seed, j, True] for i, (seed, j) in enumerate(zip(seeds, SMOKE_INDICES, strict=True))]
    else:
        seeds = [f"ANTE5_SWAP_DELTA_AB_V1_{i:08d}" for i in range(FULL_GAMES)]
        used = set(archive["seeds"]) | {row[1] for row in source["jobs"]}
        if len(set(seeds)) != len(seeds) or used.intersection(seeds):
            raise ValueError("A full-game confirmation seed has already been used")
        jobs = [[i, seed, i, False] for i, seed in enumerate(seeds)]
    if {row[0] for row in eligible}.intersection(seeds):
        raise ValueError("Evaluation overlaps fitting data")
    modules = (Path(__file__).name, "ante5_swap_delta_critic.py", "shop_swap_critic.py",
               "run_shop_swap_critic.py", "analyze_counterfactual.py", "evaluate_shop_swap_critic.py")
    return {"smoke": smoke, "splits": splits, "jobs": jobs, "source_report_sha256": sha256(report_path),
            "source_protocol_sha256": sha256(source_protocol), "checkpoints": source["checkpoints"],
            "implementation": {f: sha256(Path(__file__).with_name(f)) for f in modules},
            "candidate_cap": source["action_cap_per_group"], "margin": MARGIN,
            "target": "mean paired discovery reach of Ante 6 for forced swap minus standard",
            "root_rule": "one opportunity at the first Ante 5 shop before Small Blind",
            "metric_primary": "full-game reach of Ante 6 under natural RNG",
            "metric_wins": "full-game wins under natural RNG, key secondary outcome"}


def collect(folder, jobs, worker, workers, init, initargs):
    folder.mkdir(exist_ok=True)
    paths = [folder / f"{j[0]:05d}.json" for j in jobs]
    pending = [(job, path) for job, path in zip(jobs, paths, strict=True) if not path.is_file()]
    offset = len(jobs) - len(pending)
    print(f"{folder.name} | {ab.progress_line(offset, len(jobs), 0., 0)}", flush=True)
    started = time.monotonic()
    completed = 0
    if pending:
        with ProcessPoolExecutor(workers, initializer=init, initargs=initargs) as pool:
            amount = workers * 2
            for start in range(0, len(pending), amount):
                batch = {pool.submit(worker, job): path for job, path in pending[start:start + amount]}
                for future in as_completed(batch):
                    write(batch[future], future.result())
                    completed += 1
                    if completed == 1 or completed % 16 == 0 or completed == len(pending):
                        msg = ab.progress_line(offset + completed, len(jobs), time.monotonic() - started, completed)
                        print(f"{folder.name} | {msg}", flush=True)
    rows = [read(path) for path in paths]
    if [(r["index"], r["seed"]) for r in rows] != [(j[0], j[1]) for j in jobs]:
        raise ValueError(f"Saved records do not match the manifest in {folder.name}")
    return rows


def freeze(out, train, development):
    marker, path = out / "frozen.json", out / "critic.pt"
    if marker.is_file():
        saved = read(marker)
        if saved["critic_sha256"] != sha256(path):
            raise ValueError("The frozen critic checkpoint changed")
        return saved
    if (out / "games").exists():
        raise ValueError("Full-game results exist without a frozen checkpoint")
    model, stats = fit(train, development)
    temporary = path.with_suffix(".tmp")
    torch.save({"width": model.center.numel(), "weights": model.state_dict()}, temporary)
    temporary.replace(path)
    saved = {"critic_sha256": sha256(path), "development": stats}
    write(marker, saved)
    print(f"Critic frozen | epoch {stats['epoch']}", flush=True)
    return saved


def summarize(rows):
    selected = [row for row in rows if row["shop"] and row["shop"]["selected"] is not None]
    groups = {"all": rows, "entry_shop": [row for row in rows if row["shop"] is not None], "selected": selected}
    result = {}
    generator = np.random.default_rng(50572)
    for label, group in groups.items():
        summary = {"games": len(group), "metrics": {}}
        for metric in ("reached_ante5", "reached_ante6", "reached_ante7", "reached_ante8", "won", "truncated"):
            if not group:
                break
            outcomes = [row["arms"][arm] for row in group for arm in ARMS]
            if metric.startswith("reached"):
                ante = int(metric[-1])
                values = [ante in arm["reached_antes"] for arm in outcomes]
            else:
                values = [arm[metric] for arm in outcomes]
            left, right = values[::2], values[1::2]
            exact = ab.paired_binary(left, right)
            gains, losses = exact["critic_only"], exact["control_only"]
            boot = generator.multinomial(len(group), [losses / len(group), gains / len(group),
                                                     1. - (gains + losses) / len(group)], size=10000)
            summary["metrics"][metric] = {
                "counts": dict(zip(ARMS, (sum(left), sum(right)), strict=True)),
                "rates": dict(zip(ARMS, (sum(left) / len(group), sum(right) / len(group)), strict=True)),
                "delta": (gains - losses) / len(group),
                "ci95": np.quantile((boot[:, 1] - boot[:, 0]) / len(group), [.025, .975]).tolist(), **exact}
        result[label] = summary
    return result


def status(out):
    path = out / "protocol.json"
    if not path.is_file():
        print(f"Run has not started | {out}", flush=True)
        return
    p = read(path)
    stages = {**p["splits"], "games": p["jobs"]}
    for split, jobs in stages.items():
        count = len(list((out / split).glob("*.json")))
        print(f"{split} | {ab.progress_line(count, len(jobs), 0., 0)}", flush=True)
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
    out = (args.out_dir or (OUT.with_name(OUT.name + "_smoke") if args.smoke else OUT)).resolve()
    if args.status:
        status(out)
        return
    p = plan(args.smoke)
    if args.resume:
        if read(out / "protocol.json") != p:
            raise ValueError("The locked experiment protocol changed")
        if (out / "report.json").is_file():
            status(out)
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "protocol.json", p)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    data = [collect(out / split, p["splits"][split], encode_archive, args.workers,
                    ab.init_worker, (baseline.EARLY_CRITIC,)) for split in SPLITS]
    frozen = freeze(out, *data)
    results = collect(out / "games", p["jobs"], evaluate_game, args.workers,
                      load_worker, (out / "critic.pt", frozen["critic_sha256"]))
    coverage = {split: {"shops": len(d), "candidate_pairs": sum(len(row["pairs"]) for row in d)}
                for split, d in zip(SPLITS, data, strict=True)}
    write(out / "report.json", {"protocol_sha256": sha256(out / "protocol.json"), "smoke": args.smoke,
                                "frozen": frozen, "fitting_data": coverage,
                                "eligible_shops": sum(bool(row["shop"] and row["shop"]["pairs"]) for row in results),
                                "summary": summarize(results), "elapsed_seconds": time.monotonic() - started})
    status(out)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Saved records and the frozen critic are preserved. Resume with --resume.", flush=True)
        raise SystemExit(130) from None
