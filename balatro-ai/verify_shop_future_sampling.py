"""Check public invariance and repeatability of sampled shop continuations."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256 as digest
import json
from pathlib import Path
import random

import torch
from jackdaw.core import random_seed
from jackdaw.env import ActionType as A

import analyze_counterfactual as cf
from analyze_shop_swap_horizons import step
from evaluate_ppo import load_policy
from factored_environment import FactoredEnvironment
from reward_function import RewardConfig, make_reward
from run_b433 import write
from run_shop_replacement import SOURCE, SOURCE_SHA256
from shop_future_sampling import install_shop_snapshot, public_signature, sample_shop_future, shop_snapshot
from shop_replacement import compound_pairs
from train_b44 import sha256


SWAP_MODEL = None
SWAP_CHECKPOINT = SOURCE.parents[2] / "shop_swap_100k" / "swap" / "step_000102400.pt"
DEFAULT_OUT = SOURCE.parents[2] / "verify_shop_future_sampling_v2"


def init_worker():
    global SWAP_MODEL
    cf.init_worker(SOURCE)
    SWAP_MODEL, _ = load_policy(SWAP_CHECKPOINT)


def policy_signature(env):
    ordinary = cf.MODEL.act([env._state], deterministic=True)
    state = env.swap_policy_state()
    compounds = [replace(state.actions.make_decision(A.SellJoker, entity_target=sell), shop_buy_target=buy)
                 for sell, buy in state.shop_swap_pairs]
    scored = SWAP_MODEL.evaluate_actions([state] * len(compounds), compounds)
    selected = SWAP_MODEL.act([state], deterministic=True).decisions[0]
    return (cf.action_key(ordinary.decisions[0]), ordinary.values.item(),
            tuple(scored.log_probs.tolist()), cf.action_key(selected), selected.shop_buy_target)


def without_card_ids(value):
    if isinstance(value, dict):
        return {key: without_card_ids(v) for key, v in value.items() if key != "id"}
    if isinstance(value, list):
        return [without_card_ids(v) for v in value]
    return value


def verify_roundtrip(root):
    reference = cf.clone_env(root)
    edited = install_shop_snapshot(root, shop_snapshot(root))
    for n in range(17):
        # Snapshot restoration may reset the view epochs of cards while
        # they are hidden. Compare their public content when they reappear.
        if (reference._game.state_hash() != edited._game.state_hash()
                or without_card_ids(reference.player_view) != without_card_ids(edited.player_view)
                or public_signature(reference) != public_signature(edited)):
            raise RuntimeError(f"No-op snapshot changed a continuation at step {n}")
        if n == 16 or reference._done:
            return n
        chosen = cf.MODEL.act([reference._state], deterministic=True).decisions[0]
        matched = edited._state.actions.make_decision(chosen.action_type, entity_target=chosen.entity_target,
                                                      card_target=chosen.card_target)
        left = cf.checked_step(reference, chosen)
        right = cf.checked_step(edited, matched)
        if cf.termination(left) != cf.termination(right) or left.reward != right.reward:
            raise RuntimeError("No-op snapshot changed a reward or terminal result")


def generated_worlds(sample_key, count):
    rng = random.Random(f"shop-verify-v1:{sample_key}")
    worlds = [random_seed(rng) for _ in range(count)]
    if len(set(worlds)) != count:
        raise RuntimeError("A sampled seed was duplicated")
    return worlds


def opening_hand(world):
    step(world, A.NextRound)
    step(world, A.SelectBlind)
    hand = world.player_view["hand"]
    if not hand:
        raise RuntimeError("The next blind did not expose any cards")
    cards = [{k: card.get(k) for k in ("key", "rank", "suit", "edition", "seal")} for card in hand]
    # All cards can be face down on a particular first deal. Measure the
    # underlying deal as well, in this diagnostic only.
    dealt = world._game.to_dict()["areas"]["hand"]
    return (digest(json.dumps(cards, sort_keys=True).encode()).hexdigest(),
            digest(json.dumps(dealt, sort_keys=True).encode()).hexdigest())


def verify_shop(root, sample_key, world_count):
    snapshot = shop_snapshot(root)
    origin_hash = root._game.state_hash()
    root_policy = policy_signature(root)
    parity_steps = verify_roundtrip(root)
    # Create a second starting state with a different hidden deck order and
    # RNG. Its use here is to test that sampling replaces both sources.
    alternate = sample_shop_future(root, generated_worlds(f"{sample_key}:alternate", 1)[0])
    if alternate._game.state_hash() == origin_hash:
        raise RuntimeError("The alternate hidden state did not change")
    worlds = []
    for world_seed in generated_worlds(sample_key, world_count):
        branch = sample_shop_future(root, world_seed)
        hash_before = branch._game.state_hash()
        from_alternate = sample_shop_future(alternate, world_seed)
        if hash_before != from_alternate._game.state_hash() or policy_signature(branch) != root_policy:
            raise RuntimeError("Sampling depends on the discarded hidden state or changes the policy")
        sampled = branch._game.to_dict()
        if (sampled["rng"]["seed"] == snapshot["rng"]["seed"]
                or sampled["areas"]["deck"] == snapshot["areas"]["deck"]):
            raise RuntimeError("A sampled shop kept the original RNG or deck order")
        first_hand = opening_hand(branch)
        if first_hand != opening_hand(from_alternate) or branch._game.state_hash() != from_alternate._game.state_hash():
            raise RuntimeError("A repeated synthetic future did not reproduce its first deal")
        visible_hand, dealt = first_hand
        worlds.append({"scenario_seed": world_seed, "sampled_hash": hash_before,
                       "first_visible_hand_sha256": visible_hand, "first_deal_sha256": dealt})
    if root._game.state_hash() != origin_hash or len({w["first_deal_sha256"] for w in worlds}) < 2:
        raise RuntimeError("Sampling modified the root or produced no first-deal diversity")
    return {"ante": root.player_view["game"]["ante"], "public_observation_sha256": public_signature(root)[0],
            "legal_pairs": len(root.swap_policy_state().shop_swap_pairs), "noop_steps": parity_steps, "worlds": worlds}


@torch.inference_mode()
def one_game(job):
    index, seed, world_count = job
    config = cf.CONFIG
    env = FactoredEnvironment(back_keys=[config["deck"]], stakes=[config["stake"]],
                              max_steps=config["max_steps"], information_mode=config["information_mode"],
                              reward_fn=make_reward(config["reward_profile"], RewardConfig(**config["reward_config"])))
    state = env.reset(seed=seed)
    shops = {}
    while env.player_view["game"]["ante"] <= 5:
        ante = env.player_view["game"]["ante"]
        choice = cf.MODEL.act([state], deterministic=True).decisions[0]
        if (2 <= ante <= 5 and ante not in shops and choice.action_type == A.NextRound
                and compound_pairs(env.player_view, state.actions)):
            shops[ante] = verify_shop(env, f"{index}:{ante}", world_count)
        result = cf.checked_step(env, choice)
        if result.terminated or result.truncated:
            break
        state = result.state
    return {"seed": seed, "shops": shops}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--games", type=int, default=16)
    parser.add_argument("--worlds", type=int, default=8)
    args = parser.parse_args()
    if min(args.games, args.workers) < 1 or args.worlds < 2:
        parser.error("Use at least one game and worker and at least two worlds")
    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("Frozen Shop Credit checkpoint changed")
    seeds = [f"COMPSWAPH_RESAMPLE_VERIFY_V1_{i:08d}" for i in range(args.games)]
    args.out_dir.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        jobs = [(i, seed, args.worlds) for i, seed in enumerate(seeds)]
        games = []
        for i, game in enumerate(pool.map(one_game, jobs), 1):
            games.append(game)
            print(f"Checked {i}/{len(seeds)} games | {sum(len(g['shops']) for g in games)} shops", flush=True)
    roots = [r for game in games for r in game["shops"].values()]
    if not roots:
        raise RuntimeError("The verification panel contained no eligible shops")
    write(args.out_dir / "verification.json", {
        "source_sha256": SOURCE_SHA256, "swap_policy_sha256": sha256(SWAP_CHECKPOINT),
        "sampler_sha256": sha256(Path(__file__).with_name("shop_future_sampling.py")),
        "verifier_sha256": sha256(Path(__file__)),
        "worlds_per_shop": args.worlds, "games": games, "shops_checked": len(roots),
        "noop_steps_checked": sum(r["noop_steps"] for r in roots),
    })


if __name__ == "__main__":
    main()
