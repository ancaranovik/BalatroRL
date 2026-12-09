"""Evaluate frozen Shop Credit with and without an offline Joker-swap critic."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from math import comb
from pathlib import Path
import time

import numpy as np
import torch
from jackdaw.env import ActionType as A

import analyze_counterfactual as cf
from evaluate_b44 import arm_summary, metrics_by_game, paired_uncertainty
from evaluate_ppo import EvalEpisode, EvalResult
from factored_environment import FactoredEnvironment
from policy_decoding import DecodingTrace
from reward_function import ProgressReward
from run_b433 import read, write
from run_shop_replacement import SOURCE, SOURCE_SHA256
from run_shop_swap_critic import ANTES, PAIR_CAP, public_features
from shop_replacement import compound_pairs
from shop_swap_critic import HORIZONS, SWAP_MARGIN, ShopCritic, choice, root_inputs
from train_b44 import sha256


RUNS = SOURCE.parents[2]
OFFLINE_RUN = RUNS / "shop_swap_critic_v1"
ARMS = ("control", "critic")
POLICY_RNG = 47034
CRITIC = None


def init_worker(critic_path):
    global CRITIC
    cf.init_worker(SOURCE)
    saved = torch.load(critic_path, map_location="cpu", weights_only=True)
    CRITIC = ShopCritic(saved["width"])
    CRITIC.load_state_dict(saved["weights"]["pair"])
    CRITIC.eval()


@torch.inference_mode()
def play(arm, seed, index):
    config = cf.CONFIG
    env = FactoredEnvironment(back_keys=[config["deck"]], stakes=[config["stake"]],
                              max_steps=config["max_steps"], information_mode=config["information_mode"],
                              reward_fn=ProgressReward())
    env.reset(seed=seed)
    rng = np.random.default_rng([POLICY_RNG, index])
    actions, phases, purchases = Counter(), Counter(), Counter()
    reached, cleared = set(), set()
    eligible, swaps = Counter(), []
    clear_hands, remaining_hands = [], []
    repeated = 0

    def apply(decision):
        nonlocal repeated
        view = env.player_view
        ante = view["game"]["ante"]
        reached.add(ante)
        phases[view["phase"]] += 1
        actions[decision.action_type.name] += 1
        if decision.action_type in (A.BuyCard, A.BuyAndUse, A.OpenBooster, A.RedeemVoucher):
            purchases[decision.action_type.name] += 1
        before = env.bosses_beaten
        result = cf.checked_step(env, decision)
        if result.bosses_beaten > before:
            cleared.add(ante)
        repeated += int(result.repeated_reorder)
        if result.hands_used_on_clear is not None:
            clear_hands.append(result.hands_used_on_clear)
            remaining_hands.append(result.hands_left_on_clear)
        return result

    while True:
        state = env._state
        decision = cf.MODEL.act([state], deterministic=True).decisions[0]
        ante = env.player_view["game"]["ante"]
        if (decision.action_type == A.NextRound and ante in ANTES
                and env._env.episode_length + 3 <= config["max_steps"]):
            pairs = compound_pairs(env.player_view, state.actions)
            if pairs:
                eligible[str(ante)] += 1
            if pairs and arm == "critic":
                positions = sorted(rng.choice(len(pairs), min(PAIR_CAP, len(pairs)), replace=False).tolist())
                candidates = [pairs[j] for j in positions]
                features, data = public_features(env, candidates)
                prediction = CRITIC(root_inputs({"public_state": features, "pairs": data}, "pair")).tolist()
                selected = choice(prediction, "pair")
                if selected:
                    i, j = candidates[selected - 1]
                    item = data[selected - 1]
                    offer = env.player_view["shop"]["jokers"][j]["id"]
                    sale = apply(state.actions.make_decision(A.SellJoker, entity_target=i))
                    if sale.terminated or sale.truncated or env.player_view["phase"] != "shop":
                        raise RuntimeError("The selected sale did not leave the shop open")
                    if env.player_view["shop"]["jokers"][j]["id"] != offer:
                        raise RuntimeError("The selected offer changed after the sale")
                    buy = apply(sale.state.actions.make_decision(A.BuyCard, entity_target=j))
                    if buy.terminated or buy.truncated or env.player_view["phase"] != "shop":
                        raise RuntimeError("The selected buy did not leave the shop open")
                    swaps.append({"ante": ante, "sell": item["sell"], "buy": item["buy"],
                                  "sell_cost": item["sell_cost"], "buy_cost": item["buy_cost"],
                                  "h1_h3_h6_hold": prediction[0], "h1_h3_h6_swap": prediction[selected]})
                    # Match the offline intervention. Execute one trade and leave.
                    decision = buy.state.actions.make_decision(A.NextRound)
        result = apply(decision)
        if result.terminated or result.truncated:
            break

    episode = EvalEpisode(arm, seed, result.ante, result.blinds_beaten, result.bosses_beaten,
                          result.won, result.truncated and not result.terminated,
                          env._env.episode_length, result.episode_return)
    return {"episode": asdict(episode), "actions": dict(actions), "reached_antes": sorted(reached),
            "cleared_antes": sorted(cleared), "phase_samples": dict(phases), "purchases": dict(purchases),
            "repeated_reorders": repeated, "cleared_hands": clear_hands, "remaining_hands": remaining_hands,
            "eligible_shops_by_ante": dict(eligible), "critic_swaps": swaps}


def evaluate_seed(job):
    index, seed = job
    return {"seed": seed, "arms": {arm: play(arm, seed, index) for arm in ARMS}}


def paired_binary(a, b):
    candidate_only = sum(y > x for x, y in zip(a, b, strict=True))
    control_only = sum(x > y for x, y in zip(a, b, strict=True))
    n = candidate_only + control_only
    p = min(1., 2 * sum(comb(n, k) for k in range(min(candidate_only, control_only) + 1)) / 2 ** n)
    return {"critic_only": candidate_only, "control_only": control_only, "exact_p_two_sided": p}


def report(records):
    results, summaries = {}, {}
    for arm in ARMS:
        rows = tuple(r["arms"][arm] for r in records)
        episodes = tuple(EvalEpisode(**row["episode"]) for row in rows)
        actions, eligible, completed = Counter(), Counter(), Counter()
        for row in rows:
            actions.update(row["actions"])
            eligible.update(row["eligible_shops_by_ante"])
            completed.update(str(s["ante"]) for s in row["critic_swaps"])
        # Worker episodes are independent. Wall time is reported at run level.
        result = EvalResult(episodes, actions, 0., 0., 0., sum(r["repeated_reorders"] for r in rows),
                            tuple(x for r in rows for x in r["cleared_hands"]),
                            tuple(x for r in rows for x in r["remaining_hands"]), rows)
        results[arm] = result
        summary = arm_summary(result, DecodingTrace())
        for key in ("elapsed_seconds", "steps_per_sec", "policy_seconds", "environment_seconds", "decoding_trace"):
            summary.pop(key, None)
        summaries[arm] = {**summary, "eligible_shops_by_ante": dict(eligible),
                          "critic_swaps_by_ante": dict(completed), "critic_swaps": sum(completed.values()),
                          "games_with_critic_swap": sum(bool(r["critic_swaps"]) for r in rows)}
    paired = paired_uncertainty(results["control"], results["critic"])
    a, b = (metrics_by_game(results[arm]) for arm in ARMS)
    for name in ("ante_6_reach", "wins"):
        paired[name].update(paired_binary(a[name], b[name]))
    return {"arms": summaries, "paired_critic_minus_control": paired}


def status(root):
    plan = read(root / "protocol.json")
    count = len(list((root / "games").glob("*.json")))
    print(f"Paired games: {count}/{len(plan['seeds'])}", flush=True)
    if (root / "report.json").is_file():
        print(f"Complete | {root / 'report.json'}", flush=True)


def progress_line(done, total, elapsed, completed_session):
    line = f"Paired games: {done:,}/{total:,} ({done / total:.1%})"
    if completed_session and elapsed > 0:
        rate = completed_session / elapsed
        remaining = round((total - done) / rate)
        hours, remainder = divmod(remaining, 3600)
        minutes = remainder // 60
        line += f" | {60 * rate:.1f} pairs/min | ETA {hours:02d}h {minutes:02d}m"
    return line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--smoke", action="store_true")
    size.add_argument("--pairs", type=int, help="Number of fresh matched game seeds (default: 512)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Workers must be positive")
    if args.pairs is not None and args.pairs < 1:
        parser.error("Paired game count must be positive")
    size = 12 if args.smoke else (args.pairs or 512)
    folder = "shop_swap_critic_ab_smoke" if args.smoke else "shop_swap_critic_ab_v1"
    if not args.smoke and size != 512:
        folder += f"_{size}"
    root = (args.out_dir or RUNS / folder).resolve()
    if args.status:
        status(root)
        return

    prior_protocol = read(OFFLINE_RUN / "protocol.json")
    prior_report = read(OFFLINE_RUN / "report.json")
    critic_path = OFFLINE_RUN / "critics.pt"
    critic_hash = sha256(critic_path)
    if (prior_report["smoke"] or sha256(SOURCE) != SOURCE_SHA256 or prior_protocol["source_sha256"] != SOURCE_SHA256
            or critic_hash != prior_report["critic_sha256"] or prior_protocol["horizons"] != list(HORIZONS)
            or prior_protocol["pair_cap"] != PAIR_CAP or prior_protocol["swap_margin"] != SWAP_MARGIN
            or prior_protocol["jackdaw"] != version("jackdaw") or prior_protocol["torch"] != str(torch.__version__)):
        raise ValueError("Frozen Shop Credit or offline critic protocol changed")
    for filename, expected in prior_protocol["implementation"].items():
        if sha256(Path(__file__).with_name(filename)) != expected:
            raise ValueError(f"Offline critic implementation changed: {filename}")

    namespace = "SWAPCRITIC_AB_SMOKE_V1" if args.smoke else "SWAPCRITIC_AB_CONFIRM_V1"
    if not args.smoke and size != 512:
        namespace += f"_N{size}"
    seeds = [f"{namespace}_{i:08d}" for i in range(size)]
    offline_seeds = {job[2] for split in prior_protocol["splits"].values() for job in split}
    if len(set(seeds)) != len(seeds) or offline_seeds.intersection(seeds):
        raise ValueError("Evaluation seeds overlap with offline data")
    plan = {"source_sha256": SOURCE_SHA256, "critic_sha256": critic_hash, "seeds": seeds,
            "script_sha256": sha256(Path(__file__)), "jackdaw": version("jackdaw"), "torch": str(torch.__version__),
            "paired_statistics_sha256": sha256(Path(__file__).with_name("evaluate_b44.py")),
            "prior_protocol_sha256": sha256(OFFLINE_RUN / "protocol.json"),
            "primary_metric": "actual Ante 6 reach, critic minus control",
            "success_rule": "The paired 95% bootstrap lower bound for Ante 6 reach must exceed zero.",
            "critic_call": "Before the frozen policy exits an eligible full-slot shop at Ante 2 through 5",
            "swap_margin": SWAP_MARGIN, "pair_cap": PAIR_CAP, "policy_rng": POLICY_RNG,
            "engine_rng": "natural from Ante 1 in both arms"}
    if args.resume:
        if read(root / "protocol.json") != plan:
            raise ValueError("Run protocol changed; use the original settings or a new output directory")
        if (root / "report.json").is_file():
            status(root)
            return
    else:
        root.mkdir(parents=True, exist_ok=False)
        write(root / "protocol.json", plan)
    out = root / "games"
    out.mkdir(exist_ok=True)
    jobs = [(i, seed) for i, seed in enumerate(seeds) if not (out / f"{i:05d}.json").is_file()]
    offset = len(seeds) - len(jobs)
    start = time.monotonic()
    print(f"{progress_line(offset, len(seeds), 0., 0)} | {root}", flush=True)
    batch_size = args.workers * 2
    progress_every = 32 if len(seeds) >= 1024 else 4
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(critic_path,)) as pool:
        for i in range(0, len(jobs), batch_size):
            batch = jobs[i:i + batch_size]
            for done, ((index, seed), record) in enumerate(zip(batch, pool.map(evaluate_seed, batch), strict=True), offset + i + 1):
                if record["seed"] != seed:
                    raise RuntimeError("A worker returned the wrong game")
                write(out / f"{index:05d}.json", record)
                if done % progress_every == 0 or done == len(seeds):
                    print(progress_line(done, len(seeds), time.monotonic() - start, done - offset), flush=True)
    records = [read(out / f"{i:05d}.json") for i in range(len(seeds))]
    if [row["seed"] for row in records] != seeds:
        raise ValueError("Saved games don't match the locked panel")
    result = report(records)
    write(root / "report.json", {"smoke": args.smoke, "elapsed_seconds": time.monotonic() - start,
                                 "protocol_sha256": sha256(root / "protocol.json"), **result})
    for arm, outcome in result["arms"].items():
        print(f"{arm}: {outcome['by_ante'][6]['reached']}/{len(seeds)} reach Ante 6 | "
              f"{outcome['wins']} wins | {outcome['critic_swaps']} critic swaps", flush=True)
    print(f"Complete | {root / 'report.json'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Completed game pairs are preserved. Resume with --resume.", flush=True)
        raise SystemExit(130) from None
