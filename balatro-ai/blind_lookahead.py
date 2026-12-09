"""Diagnose Ante 4-5 blinds: frozen PPO play versus a public-information lookahead.

The build is held fixed. A natural panel of fresh seeds is played by the
current baseline (Shop Credit PPO + mid-game swap critic). Every Ante 4 and
Ante 5 blind start reached by that baseline is a root, chosen before any
outcome is known. From each root two players finish only that blind on the
game's original RNG:

* ``ppo``: the frozen PPO actor, greedy (identical to the natural game).
* ``lookahead``: at every PlayHand/Discard decision, candidate actions come
  from the PPO policy (prior), each candidate is scored by PPO-greedy rollouts
  to the end of the blind in determinized worlds, and the best mean is played.
  Other action types (consumables, reorders, sales) follow PPO.

Determinized worlds use only public information: the unseen pool (draw pile
plus face-down hand cards, whose multiset the deck display shows) is shuffled
by a seed derived from the decision's public observation, and the engine RNG
is re-keyed. The true RNG is never read to choose a move.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
from importlib.metadata import version
from math import comb
from pathlib import Path
import random
import time

import numpy as np
import torch
from jackdaw.core import Game
from jackdaw.env import ActionType as A

import analyze_ante4_boss_shop as base
from analyze_counterfactual import action_key, checked_step, clone_env
from replay_recording import observation_digest
from run_b433 import read, write
from shop_future_sampling import public_signature
from train_b44 import sha256


ab = base.ab
OUT = ab.RUNS / "blind_lookahead_v1"
ANTES = (4, 5)
CHOICE_TYPES = (A.PlayHand, A.Discard)
PRIOR_SAMPLES = 64      # PPO samples per decision used to propose candidates
CANDIDATES = 8          # at most this many distinct PlayHand/Discard candidates (greedy always kept)
WORLDS = 16             # determinized worlds per decision, shared by all candidates
ROLLOUT_BATCH = 32      # live rollout branches at once (memory bound)
FULL_SEEDS = 640
SMOKE_SEEDS = 6
NAMESPACE = "BLINDLOOKAHEAD_V1"
GO_POINT = 0.10         # +10 percentage points, Ante 5 blind pass rate
SMALL_UPPER = 0.05      # CI upper bound below +5 points => little play headroom


# ---------------------------------------------------------------- determinization

def _digest(*parts) -> str:
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def _install(root, snapshot):
    branch = clone_env(root)
    branch._game.replace_state(snapshot)
    state = branch._read({"game": branch._game}, None)
    branch._state = replace(state, observation=replace(
        state.observation, reorder_context=root._state.observation.reorder_context))
    return branch


def blind_snapshot(root):
    if root.information_mode != "public-v2" or root._done or root.player_view["phase"] != "selecting_hand":
        raise ValueError("A public-v2 hand-selection decision is required")
    return root._game.to_dict()


def determinize(root, world_seed: str):
    """One world consistent with the public information at ``root``.

    The unseen pool is the draw pile plus face-down hand cards. Its multiset is
    public (deck display); its order and the face-down identities are not.
    Canonical sort then a world-seeded shuffle discards the true arrangement.
    """
    snapshot = blind_snapshot(root)
    if not world_seed or world_seed == snapshot["run"]["seed"]:
        raise ValueError("Each world needs its own nonempty seed")
    areas = snapshot["areas"]
    hidden_slots = [i for i, card in enumerate(areas["hand"]) if card.get("facing") == "back"]
    deck_facing = [card.get("facing") for card in areas["deck"]]
    pool = [*areas["deck"], *(areas["hand"][i] for i in hidden_slots)]
    pool.sort(key=lambda c: c["sort_id"])
    random.Random("blind-world-v1:" + world_seed).shuffle(pool)
    for i in hidden_slots:
        areas["hand"][i] = {**pool.pop(), "facing": "back"}
    areas["deck"] = [{**card, "facing": facing} for card, facing in zip(pool, deck_facing, strict=True)]
    donor = Game.new(seed=world_seed).to_dict()["rng"]
    snapshot["run"]["seed"] = donor["seed"]
    snapshot["rng"] = {**donor, "streams": {}}
    world = _install(root, snapshot)
    if public_signature(world) != public_signature(root):
        raise RuntimeError("Determinization changed public information")
    return world


# ---------------------------------------------------------------- rollouts

def blind_outcome(env):
    view = env.player_view
    target = float(view["blind"]["chips"] or 1)
    return float(view["game"]["chips"]) / target


@torch.inference_mode()
def rollouts(envs):
    """Finish the current blind with PPO greedy in every env, in lockstep.

    Returns per env (cleared, chip fraction at the end of the blind).
    """
    out = [None] * len(envs)
    active = list(range(len(envs)))
    fractions = [blind_outcome(e) for e in envs]
    while active:
        decisions = ab.cf.MODEL.act([envs[i]._state for i in active], deterministic=True).decisions
        still = []
        for i, d in zip(active, decisions, strict=True):
            env = envs[i]
            target = float(env.player_view["blind"]["chips"] or 1)
            r = checked_step(env, d)
            fractions[i] = float(env.player_view["game"]["chips"]) / target
            if r.hands_used_on_clear is not None:
                out[i] = (True, max(1.0, fractions[i]))
            elif r.terminated or r.truncated:
                out[i] = (False, fractions[i])
            else:
                still.append(i)
        active = still
    return out


def value(outcome):
    cleared, fraction = outcome
    return float(cleared) + 1e-3 * min(1.0, fraction)


# ---------------------------------------------------------------- lookahead player

@torch.inference_mode()
def candidates(env, greedy):
    state = env._state
    torch.manual_seed(int(_digest("prior-v1", observation_digest(state.observation))[:15], 16))
    sampled = [d for k in range(0, PRIOR_SAMPLES, 32)
               for d in ab.cf.MODEL.act([state] * min(32, PRIOR_SAMPLES - k)).decisions]
    counts = Counter(action_key(d) for d in sampled if d.action_type in CHOICE_TYPES)
    by_key = {action_key(d): d for d in sampled}
    keys = [action_key(greedy)] + [k for k, _ in counts.most_common() if k != action_key(greedy)]
    keys = keys[:CANDIDATES]
    return [greedy if k == action_key(greedy) else by_key[k] for k in keys]


def rebind(env, d):
    return env._state.actions.make_decision(d.action_type, entity_target=d.entity_target, card_target=d.card_target)


@torch.inference_mode()
def lookahead_decision(env, tag):
    greedy = ab.cf.MODEL.act([env._state], deterministic=True).decisions[0]
    if greedy.action_type not in CHOICE_TYPES:
        return greedy, None
    options = candidates(env, greedy)
    if len(options) == 1:
        return greedy, {"candidates": 1, "chose_greedy": True}
    public = observation_digest(env._state.observation)
    worlds = [determinize(env, _digest("world-v1", tag, public, w)) for w in range(WORLDS)]
    totals = [0.] * len(options)
    clears = [0] * len(options)
    jobs = [(c, w) for c in range(len(options)) for w in range(WORLDS)]
    for start in range(0, len(jobs), ROLLOUT_BATCH):  # bounded memory: at most ROLLOUT_BATCH live branches
        opened, owners = [], []
        for c, w in jobs[start:start + ROLLOUT_BATCH]:
            branch = clone_env(worlds[w])
            r = checked_step(branch, rebind(branch, options[c]))
            if r.hands_used_on_clear is not None or r.terminated or r.truncated:
                cleared = r.hands_used_on_clear is not None
                outcome = (cleared, 1.0 if cleared else blind_outcome(branch))
                totals[c] += value(outcome)
                clears[c] += int(cleared)
            else:
                opened.append(branch)
                owners.append(c)
        for c, outcome in zip(owners, rollouts(opened), strict=True):
            totals[c] += value(outcome)
            clears[c] += int(outcome[0])
        del opened
    best = max(range(len(options)), key=lambda c: (totals[c], -c))  # ties keep greedy / prior order
    return options[best], {"candidates": len(options), "chose_greedy": best == 0,
                           "greedy_clears": clears[0], "chosen_clears": clears[best], "worlds": WORLDS}


def play_blind(root, player, tag):
    env = clone_env(root)
    steps, deviations, decisions = 0, 0, 0
    while True:
        if player == "lookahead":
            decision, info = lookahead_decision(env, f"{tag}:{steps}")
            if info is not None:
                decisions += 1
                deviations += int(not info["chose_greedy"])
        else:
            decision = ab.cf.MODEL.act([env._state], deterministic=True).decisions[0]
        target = float(env.player_view["blind"]["chips"] or 1)
        r = checked_step(env, decision)
        steps += 1
        fraction = float(env.player_view["game"]["chips"]) / target
        if r.hands_used_on_clear is not None or r.terminated or r.truncated:
            return {"cleared": r.hands_used_on_clear is not None, "fraction": fraction,
                    "truncated": bool(r.truncated and not r.terminated), "steps": steps,
                    "choice_decisions": decisions, "deviations": deviations}


# ---------------------------------------------------------------- invariance check

def check_information_invariance(root, world_seed):
    """Changing hidden information must not change a sampled world."""
    snap = blind_snapshot(root)
    areas = snap["areas"]
    hidden = [i for i, c in enumerate(areas["hand"]) if c.get("facing") == "back"]
    deck = list(areas["deck"])
    random.Random("invariance:" + world_seed).shuffle(deck)
    if hidden and deck:  # swap a face-down identity with a deck card
        i = hidden[0]
        deck[0], areas["hand"][i] = {**areas["hand"][i], "facing": deck[0].get("facing")}, {**deck[0], "facing": "back"}
    areas["deck"] = deck
    donor = Game.new(seed="invariance-rng:" + world_seed).to_dict()["rng"]
    snap["run"]["seed"] = donor["seed"]
    snap["rng"] = {**donor, "streams": {}}
    altered = _install(root, snap)
    if public_signature(altered) != public_signature(root):
        raise RuntimeError("Invariance edit changed public information")
    a, b = determinize(root, world_seed), determinize(altered, world_seed)
    if a._game.state_hash() != b._game.state_hash():
        raise RuntimeError("A sampled world depends on hidden information")


# ---------------------------------------------------------------- panel

def blind_key(view):
    return view["game"]["blind_on_deck"]


@torch.inference_mode()
def one_game(job):
    index, seed, smoke = job
    config = ab.cf.CONFIG
    env = ab.FactoredEnvironment(back_keys=[config["deck"]], stakes=[config["stake"]],
                                 max_steps=config["max_steps"], information_mode=config["information_mode"],
                                 reward_fn=ab.ProgressReward())
    env.reset(seed=seed)
    rng = np.random.default_rng([ab.POLICY_RNG, index])
    roots, pending = [], None
    started = time.monotonic()
    fresh_blind = False
    while True:
        view = env.player_view
        if fresh_blind and view["game"]["ante"] in ANTES:
            root = clone_env(env)
            tag = _digest(NAMESPACE, seed, len(roots))
            t0 = time.monotonic()
            if smoke:
                check_information_invariance(root, tag)
            look = play_blind(root, "lookahead", tag)
            ppo_clone = play_blind(root, "ppo", tag) if smoke else None
            pending = {"ante": view["game"]["ante"], "blind": blind_key(view), "key": view["blind"]["key"],
                       "target": view["blind"]["chips"], "hands": view["current_round"]["hands_left"],
                       "discards": view["current_round"]["discards_left"], "jokers": [j["key"] for j in view["jokers"]],
                       "observation_sha256": observation_digest(root._state.observation),
                       "lookahead": look, "ppo_clone": ppo_clone, "seconds": time.monotonic() - t0,
                       "ppo": {"cleared": False}}
            roots.append(pending)
        before = view["phase"]
        result = base.baseline_turn(env, rng)
        fresh_blind = (before == "blind_select" and not (result.terminated or result.truncated)
                       and env.player_view["phase"] == "selecting_hand")
        if pending is not None:
            if result.hands_used_on_clear is not None:
                pending["ppo"] = {"cleared": True}
                pending = None
            elif result.terminated or result.truncated:
                pending["ppo"] = {"cleared": False, "truncated": bool(result.truncated and not result.terminated)}
                pending = None
        if result.terminated or result.truncated or result.ante > max(ANTES):
            break
    if smoke:
        for r in roots:
            if r["ppo_clone"]["cleared"] != r["ppo"]["cleared"]:
                raise RuntimeError("Cloned PPO play differs from the natural game")
    return {"index": index, "seed": seed, "final_ante": result.ante, "roots": roots,
            "seconds": time.monotonic() - started}


# ---------------------------------------------------------------- statistics

def mcnemar(saves, harms):
    n = saves + harms
    if n == 0:
        return 1.0
    return min(1., 2 * sum(comb(n, k) for k in range(min(saves, harms) + 1)) / 2 ** n)


def clustered(rows, filt):
    """Paired pass-rate difference, bootstrap over game seeds (cluster)."""
    games = {}
    for g in rows:
        pairs = [(int(r["ppo"]["cleared"]), int(r["lookahead"]["cleared"])) for r in g["roots"] if filt(r)]
        if pairs:
            games[g["seed"]] = np.array(pairs)
    if not games:
        return {"blinds": 0}
    arrays = list(games.values())
    allp = np.concatenate(arrays)
    n = len(allp)
    saves = int(((allp[:, 1] == 1) & (allp[:, 0] == 0)).sum())
    harms = int(((allp[:, 1] == 0) & (allp[:, 0] == 1)).sum())
    sums = np.array([a.sum(axis=0) for a in arrays], dtype=float)
    counts = np.array([len(a) for a in arrays], dtype=float)
    rng = np.random.default_rng(44000)
    draws = rng.integers(len(arrays), size=(10_000, len(arrays)))
    s = sums[draws].sum(axis=1)
    c = counts[draws].sum(axis=1)
    diff = (s[:, 1] - s[:, 0]) / c
    return {"blinds": n, "games": len(arrays), "ppo_pass": float(allp[:, 0].mean()),
            "lookahead_pass": float(allp[:, 1].mean()), "difference": float(allp[:, 1].mean() - allp[:, 0].mean()),
            "ci95": [float(np.quantile(diff, .025)), float(np.quantile(diff, .975))],
            "saves": saves, "harms": harms, "exact_p_two_sided": mcnemar(saves, harms)}


def summarize(rows):
    out = {}
    for ante in ANTES:
        out[f"ante_{ante}"] = clustered(rows, lambda r, a=ante: r["ante"] == a)
        for blind in ("Small", "Big", "Boss"):
            out[f"ante_{ante}_{blind}"] = clustered(rows, lambda r, a=ante, b=blind: r["ante"] == a and r["blind"] == b)
    roots = [r for g in rows for r in g["roots"]]
    out["lookahead_choice_decisions"] = sum(r["lookahead"]["choice_decisions"] for r in roots)
    out["lookahead_deviations"] = sum(r["lookahead"]["deviations"] for r in roots)
    out["root_seconds_mean"] = float(np.mean([r["seconds"] for r in roots])) if roots else None
    primary = out["ante_5"]
    if primary.get("blinds"):
        lo, hi = primary["ci95"]
        if primary["difference"] >= GO_POINT and lo > 0:
            verdict = "play_headroom_large"
        elif hi < SMALL_UPPER:
            verdict = "play_headroom_small_build_bottleneck"
        else:
            verdict = "inconclusive"
        out["verdict"] = verdict
    return out


# ---------------------------------------------------------------- driver

def protocol(seeds, smoke):
    files = ("blind_lookahead.py", "analyze_ante4_boss_shop.py", "evaluate_shop_swap_critic.py", "shop_future_sampling.py")
    return {"smoke": smoke, "seeds": seeds, "source_sha256": ab.SOURCE_SHA256,
            "critic_sha256": sha256(ab.OFFLINE_RUN / "critics.pt"),
            "implementation": {f: sha256(Path(__file__).with_name(f)) for f in files},
            "jackdaw": version("jackdaw"), "torch": str(torch.__version__),
            "panel": "Natural baseline (Shop Credit + mid-game critic) games from Ante 1 on fresh seeds; "
                     "every Ante 4 and Ante 5 blind start (first hand decision after SelectBlind) is a root.",
            "arms": {"ppo": "frozen PPO greedy, original RNG (= natural game)",
                     "lookahead": "PPO-prior candidates scored by PPO-greedy rollouts in determinized worlds; original RNG"},
            "budget": {"prior_samples": PRIOR_SAMPLES, "candidates": CANDIDATES, "worlds": WORLDS, "rollout_batch": ROLLOUT_BATCH},
            "value": "1[blind cleared] + 0.001*min(1, chips/target); ties keep PPO greedy",
            "information": "worlds shuffle draw pile + face-down hand cards and re-key engine RNG; true RNG never used to choose",
            "primary_metric": "Ante 5 blind pass rate, lookahead minus PPO, all Ante 5 roots, seed-cluster bootstrap 95% CI",
            "decision_rule": {"play_headroom_large": f"difference >= {GO_POINT} and CI lower > 0",
                              "play_headroom_small_build_bottleneck": f"CI upper < {SMALL_UPPER}",
                              "inconclusive": "otherwise"},
            "secondary": ["Ante 4 blind pass rate", "by blind type", "saves/harms", "deviation rate"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", type=int, default=FULL_SEEDS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--status", action="store_true")
    args = parser.parse_args()
    size = SMOKE_SEEDS if args.smoke else args.seeds
    root = (ab.RUNS / ("blind_lookahead_smoke" if args.smoke else "blind_lookahead_v1")).resolve()
    namespace = NAMESPACE + ("_SMOKE" if args.smoke else "")
    seeds = [f"{namespace}_{i:08d}" for i in range(size)]
    out = root / "games"
    if args.status:
        done = len(list(out.glob("*.json"))) if out.exists() else 0
        print(f"Games: {done}/{size}" + (" | complete" if (root / "report.json").is_file() else ""))
        return
    plan = protocol(seeds, args.smoke)
    if args.resume:
        if read(root / "protocol.json") != plan:
            raise ValueError("Protocol changed; use a new output directory")
    else:
        if not args.smoke and out.exists() and any(out.glob("*.json")):
            raise ValueError("Saved games exist; use --resume or a new output directory")
        root.mkdir(parents=True, exist_ok=True)  # a run that saved no game may be restarted
        write(root / "protocol.json", plan)
    out.mkdir(exist_ok=True)
    jobs = [(i, s, args.smoke) for i, s in enumerate(seeds) if not (out / f"{i:05d}.json").is_file()]
    start, done = time.monotonic(), len(seeds) - len(jobs)
    print(f"Games {done}/{len(seeds)} | {root}", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=ab.init_worker, initargs=(ab.OFFLINE_RUN / "critics.pt",)) as pool:
        for job, row in zip(jobs, pool.map(one_game, jobs)):
            write(out / f"{job[0]:05d}.json", row)
            done += 1
            el = time.monotonic() - start
            rate = (done - (len(seeds) - len(jobs))) / el
            print(f"Games {done}/{len(seeds)} | {len(row['roots'])} roots | ETA {(len(seeds) - done) / rate / 60:.0f} min", flush=True)
    rows = [read(out / f"{i:05d}.json") for i in range(len(seeds))]
    report = {"protocol_sha256": sha256(root / "protocol.json"), "elapsed_seconds": time.monotonic() - start,
              **summarize(rows)}
    write(root / "report.json", report)
    p = report["ante_5"]
    if p.get("blinds"):
        print(f"Ante 5: PPO {p['ppo_pass']:.3f} -> lookahead {p['lookahead_pass']:.3f} | diff {p['difference']:+.3f} "
              f"CI [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] | saves {p['saves']} harms {p['harms']} | {report.get('verdict')}")
    print(f"Complete | {root / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
