"""Paired Ante 4–5 blind diagnosis with public-information rollouts."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
from jackdaw.bridge.live import VetoedActionError
from jackdaw.core import Game
from jackdaw.core.game import IllegalActionError, NotPortedError
from jackdaw.engine.actions import SelectBlind

import blind_lookahead as previous
from analyze_counterfactual import action_key, checked_step, clone_env
from factored_environment import DecisionState, ReorderHistory
from public_blind_world import BlindEnvironment, PublicBlindWorlds, UnsupportedWorld, rollout_environment, without_card_ids
from replay_recording import observation_digest
from run_b433 import read, write
from train_b44 import sha256


ab = previous.ab
ANTES = previous.ANTES
RUN = "blind_lookahead_public_v3"
SEED_PREFIX = "BLINDLOOKAHEAD_PUBLIC_FIX_CONFIRM_20261204"
SMOKE_PREFIX = "BLINDLOOKAHEAD_PUBLIC_FIX_SMOKE_20261204"
SMOKE_SEEDS = 6
CRITIC = ab.OFFLINE_RUN / "critics.pt"
CRITIC_SHA256 = "1de82a26b270f1009c04bb4488187f0106f19fd6aeca636ced1bd2b0c8ed9bd7"


@dataclass(frozen=True)
class PublicDecision:
    view: dict
    state: DecisionState
    hand_sort: str
    history: ReorderHistory
    steps_left: int
    max_free_moves: int

    @classmethod
    def read(cls, env):
        if env.information_mode != "public-v2":
            raise ValueError("The planner requires public-v2 inputs")
        return cls(without_card_ids(env.player_view), env._state, env.hand_sort, env.reorder_history,
                   env._env._max_steps - env._env.episode_length, env._max_free_moves)


def _score_choices(worlds, options):
    scores = [0.] * len(options)
    jobs = [(i, world) for i in range(len(options)) for world in worlds]
    for start in range(0, len(jobs), previous.ROLLOUT_BATCH):
        opened, owners = [], []
        for i, world in jobs[start:start + previous.ROLLOUT_BATCH]:
            branch = clone_env(world)
            target = float(branch.player_view["blind"]["chips"] or 1)
            result = checked_step(branch, previous.rebind(branch, options[i]))
            cleared = result.hands_used_on_clear is not None
            if cleared or result.terminated or result.truncated:
                fraction = float(branch.player_view["game"]["chips"]) / target
                scores[i] += previous.value((cleared, max(1., fraction) if cleared else fraction))
            else:
                opened.append(branch)
                owners.append(i)
        for i, outcome in zip(owners, previous.rollouts(opened), strict=True):
            scores[i] += previous.value(outcome)
    return scores


@torch.inference_mode()
def plan_move(public, *, audit=False):
    """Choose a move using only public input and deterministic planner randomness."""
    greedy = ab.cf.MODEL.act([public.state], deterministic=True).decisions[0]
    if greedy.action_type not in previous.CHOICE_TYPES:
        return greedy, None
    options = previous.candidates(SimpleNamespace(_state=public.state), greedy)
    info = {"candidates": len(options), "searched": False, "deviated": False}
    if audit:
        info["actions"] = [action_key(option) for option in options]
    if len(options) == 1:
        return greedy, info

    digest = observation_digest(public.state.observation)
    try:
        sampler = PublicBlindWorlds(public.view, public.hand_sort)
        worlds = []
        for i in range(previous.WORLDS):
            seed = previous._digest("blind-public-world-v2", digest, public.hand_sort, i)
            game = sampler.sample(seed)
            world = rollout_environment(game, steps_left=public.steps_left,
                                        max_free_moves=public.max_free_moves, history=public.history,
                                        blind_hands=public.view["current_round"]["hands_played"],
                                        hand_sort=public.hand_sort)
            restored = without_card_ids(world.player_view)
            fields = [k for k in public.view if public.view[k] != restored[k]]
            if fields:
                raise UnsupportedWorld("public_snapshot_mismatch:" + ",".join(fields))
            worlds.append(world)
    except UnsupportedWorld as exc:
        info["fallback"] = str(exc)
        return greedy, info

    if audit:
        info["world_hashes"] = [world._game.state_hash() for world in worlds]
    try:
        scores = _score_choices(worlds, options)
    except (IllegalActionError, NotPortedError, VetoedActionError):
        info["fallback"] = "synthetic_transition_unsupported"
        return greedy, info
    except RuntimeError as exc:
        if not str(exc).startswith("Simulator failure:"):
            raise
        info["fallback"] = "synthetic_transition_unsupported"
        return greedy, info
    best = max(range(len(options)), key=lambda i: (scores[i], -i))
    info.update(searched=True, deviated=best != 0)
    if audit:
        info["scores"] = scores
    return options[best], info


def play_blind(root, *, lookahead):
    env = clone_env(root)
    counts, fallback = Counter(), Counter()
    while True:
        if lookahead:
            decision, info = plan_move(PublicDecision.read(env))
            if info is not None:
                counts["choice_decisions"] += 1
                counts["candidates"] += info["candidates"]
                counts["searched"] += int(info["searched"])
                counts["deviations"] += int(info["deviated"])
                if "fallback" in info:
                    fallback[info["fallback"]] += 1
        else:
            decision = ab.cf.MODEL.act([env._state], deterministic=True).decisions[0]
        result = checked_step(env, decision)
        counts["steps"] += 1
        cleared = result.hands_used_on_clear is not None
        if cleared or result.terminated or result.truncated:
            return {**counts, "cleared": cleared, "truncated": bool(result.truncated and not result.terminated),
                    "fallback": dict(fallback)}


@torch.inference_mode()
def one_game(job):
    index, seed, smoke = job
    config = ab.cf.CONFIG
    env = BlindEnvironment(back_keys=[config["deck"]], stakes=[config["stake"]],
                           max_steps=config["max_steps"], information_mode=config["information_mode"])
    env.reset(seed=seed)
    rng = np.random.default_rng([ab.POLICY_RNG, index])
    roots, pending, fresh_blind = [], None, False
    reached = set()
    started = time.monotonic()
    while True:
        view = env.player_view
        ante = view["game"]["ante"]
        reached.add(ante)
        if fresh_blind and ante in ANTES:
            t0 = time.monotonic()
            lookahead = play_blind(env, lookahead=True)
            pending = {"ante": ante, "blind": view["game"]["blind_on_deck"], "key": view["blind"]["key"],
                       "target": view["blind"]["chips"], "hands": view["current_round"]["hands_left"],
                       "discards": view["current_round"]["discards_left"], "jokers": [j["key"] for j in view["jokers"]],
                       "observation_sha256": observation_digest(env._state.observation),
                       "lookahead": lookahead, "seconds": time.monotonic() - t0}
            if smoke:
                pending["ppo_clone"] = play_blind(env, lookahead=False)
            roots.append(pending)
        result = previous.base.baseline_turn(env, rng)
        active = not (result.terminated or result.truncated)
        fresh_blind = view["phase"] == "blind_select" and active and env.player_view["phase"] == "selecting_hand"
        cleared = result.hands_used_on_clear is not None
        if pending is not None and (cleared or not active):
            pending["ppo"] = {"cleared": cleared, "truncated": bool(result.truncated and not result.terminated)}
            if smoke and any(pending["ppo"][k] != pending["ppo_clone"][k] for k in pending["ppo"]):
                raise RuntimeError("Cloned PPO differs from natural PPO")
            pending = None
        if not active or result.ante > max(ANTES):
            reached.add(result.ante)
            break
    if pending is not None:
        raise RuntimeError("Blind outcome was not recorded")
    return {"index": index, "seed": seed, "reached": sorted(reached), "roots": roots,
            "seconds": time.monotonic() - started}


def _fixture(seed, boss):
    game = Game.new(seed=seed)
    if boss:
        game.apply_setup({"op": "force_boss", "key": boss})
    game.debug_set(ante=5)
    game.debug_add("j_joker")
    game.step(SelectBlind())
    return rollout_environment(game, steps_left=100, max_free_moves=10, history=ReorderHistory(),
                               blind_hands=0, hand_sort="desc")


def _perturb(env, *, swap_hidden):
    """Edit private state for the smoke fixture outside the planner path."""
    snap = env._game.to_dict()
    areas = snap["areas"]
    deck = areas["deck"]
    random.Random(4102).shuffle(deck)
    if swap_hidden:
        hand = areas["hand"]
        hand[0], deck[0] = {**deck[0], "facing": "back"}, {**hand[0], "facing": deck[0]["facing"]}
    donor = Game.new(seed="BLIND_PUBLIC_SMOKE_REKEY").to_dict()["rng"]
    snap["rng"] = {**donor, "streams": {"wheel": .63, "lucky_mult": .27}}
    snap["run"]["seed"] = donor["seed"]
    altered = Game.from_dict(snap)
    if env._game.state_hash() == altered.state_hash():
        raise RuntimeError("Smoke did not change hidden state")
    return rollout_environment(altered, steps_left=100, max_free_moves=10, history=env.reorder_history,
                               blind_hands=0, hand_sort=env.hand_sort, view_key=188)


@torch.inference_mode()
def preflight():
    ab.init_worker(CRITIC)
    tests = {}
    for joker, field in (("j_mail", "mail_card"), ("j_idol", "idol_card")):
        game = Game.new(seed=f"BLIND_PUBLIC_ROUND_CARD_{joker}")
        game.debug_add(joker)
        game.step(SelectBlind())
        view = without_card_ids(game.player_view(1))
        original = deepcopy(view)
        world = PublicBlindWorlds(view, "desc").sample("BLIND_PUBLIC_ROUND_CARD_WORLD")
        if field not in original["current_round"] or view != original:
            raise RuntimeError(f"Rollout reconstruction changed its public input for {joker}")
        if without_card_ids(world.player_view(2)) != original:
            raise RuntimeError(f"Rollout reconstruction lost public state for {joker}")
        tests[joker] = {"public_round_card": field}
        print(f"Preflight {joker} OK | public input preserved", flush=True)
    for name, boss, swap_hidden, fallback in (("face_up", None, False, None),
                                               ("face_down_house", "bl_house", True, None),
                                               ("fallback_pillar", "bl_pillar", False, "pillar_hidden_play_history")):
        for i in range(24):
            env = _fixture(f"BLIND_PUBLIC_FIXTURE_{name}_{i}", boss)
            decision, info = plan_move(PublicDecision.read(env), audit=True)
            if info and (info.get("fallback") == fallback if fallback else info["searched"]):
                break
        else:
            raise RuntimeError(f"No usable preflight fixture for {name}")
        altered = _perturb(env, swap_hidden=swap_hidden)
        if without_card_ids(env.player_view) != without_card_ids(altered.player_view):
            raise RuntimeError(f"Hidden state perturbation changed public input for {name}")
        changed, changed_info = plan_move(PublicDecision.read(altered), audit=True)
        if action_key(decision) != action_key(changed) or info != changed_info:
            raise RuntimeError(f"Planner depends on actual hidden state for {name}")
        if fallback and action_key(decision) != action_key(ab.cf.MODEL.act([env._state], deterministic=True).decisions[0]):
            raise RuntimeError(f"Expected PPO fallback for {name}")
        tests[name] = info
        print(f"Preflight {name} OK | {info['candidates']} candidates | {len(info.get('world_hashes', []))} worlds", flush=True)
    return tests


def clustered(rows, ante, blind=None):
    totals, counts = [], []
    saves = harms = ppo_clear = look_clear = ppo_truncated = look_truncated = 0
    for game in rows:
        roots = [r for r in game["roots"] if r["ante"] == ante and (blind is None or r["blind"] == blind)]
        if not roots:
            continue
        control = np.array([r["ppo"]["cleared"] for r in roots], dtype=int)
        search = np.array([r["lookahead"]["cleared"] for r in roots], dtype=int)
        delta = search - control
        saves += int((delta == 1).sum())
        harms += int((delta == -1).sum())
        ppo_clear += int(control.sum())
        look_clear += int(search.sum())
        ppo_truncated += sum(r["ppo"]["truncated"] for r in roots)
        look_truncated += sum(r["lookahead"]["truncated"] for r in roots)
        totals.append(int(delta.sum()))
        counts.append(len(roots))
    n = sum(counts)
    if not n:
        return {"blinds": 0, "games": 0}
    samples = np.random.default_rng(44000).integers(len(counts), size=(10_000, len(counts)))
    diff = np.asarray(totals)[samples].sum(axis=1) / np.asarray(counts)[samples].sum(axis=1)
    return {"games": len(counts), "blinds": n, "ppo_cleared": ppo_clear, "lookahead_cleared": look_clear,
            "ppo_pass": ppo_clear / n, "lookahead_pass": look_clear / n, "difference": (look_clear - ppo_clear) / n,
            "ci95": np.quantile(diff, [.025, .975]).tolist(), "saves": saves, "harms": harms,
            "ppo_truncated": ppo_truncated, "lookahead_truncated": look_truncated}


def summarize(rows, smoke):
    out = {"games": len(rows), "natural_games_reaching": {str(a): sum(a in row["reached"] for row in rows)
                                                          for a in (4, 5, 6)}}
    for ante in ANTES:
        out[f"ante_{ante}"] = clustered(rows, ante)
        for blind in ("Small", "Big", "Boss"):
            out[f"ante_{ante}_{blind}"] = clustered(rows, ante, blind)
    roots = [r for row in rows for r in row["roots"]]
    coverage = Counter()
    fallback = Counter()
    for r in roots:
        look = r["lookahead"]
        for name in ("choice_decisions", "candidates", "searched", "deviations"):
            coverage[name] += look.get(name, 0)
        fallback.update(look["fallback"])
    eligible = coverage["choice_decisions"]
    out["coverage"] = {**coverage, "fallback_by_reason": dict(fallback),
                       "searched_fraction": coverage["searched"] / eligible if eligible else None,
                       "fallback_fraction": sum(fallback.values()) / eligible if eligible else None,
                       "mean_candidates": coverage["candidates"] / eligible if eligible else None}
    out["root_seconds_mean"] = float(np.mean([r["seconds"] for r in roots])) if roots else None
    primary = out["ante_5"]
    if smoke:
        out["verdict"] = "technical_smoke"
    elif not primary["blinds"]:
        out["verdict"] = "inconclusive"
    else:
        lo, hi = primary["ci95"]
        if primary["difference"] >= previous.GO_POINT and lo > 0:
            out["verdict"] = "advance_to_full_game_ab"
        elif hi < previous.SMALL_UPPER:
            out["verdict"] = "small_effect_for_tested_planner"
        else:
            out["verdict"] = "inconclusive"
    return out


def protocol(seeds, smoke):
    source_hash, critic_hash = sha256(ab.SOURCE), sha256(CRITIC)
    if source_hash != ab.SOURCE_SHA256 or critic_hash != CRITIC_SHA256:
        raise ValueError("Frozen PPO or mid-game critic differs from the selected baseline")
    source_dir = Path(__file__).resolve().parent
    files = ["blind_lookahead_public.py", "public_blind_world.py", "blind_lookahead.py", "analyze_ante4_boss_shop.py",
             "evaluate_shop_swap_critic.py", "shop_swap_critic.py", "run_shop_swap_critic.py", "shop_replacement.py",
             "analyze_counterfactual.py", "factored_environment.py", "public_action_mask.py", "observation_encoder.py",
             "evaluate_ppo.py", "actor_critic.py", "action_interface.py", "policy_decoding.py", "replay_recording.py",
             "research/BLIND_LOOKAHEAD_PROTOCOL.md"]
    return {"smoke": smoke, "seeds": seeds, "source_sha256": source_hash, "critic_sha256": critic_hash,
            "control": "Frozen baseline: Shop Credit PPO greedy + mid-game Joker-swap critic",
            "lookahead": "Same frozen baseline and blind starts, with public rollouts for PlayHand and Discard",
            "implementation": {f: sha256(source_dir / f) for f in files},
            "jackdaw": version("jackdaw"), "numpy": np.__version__, "torch": str(torch.__version__),
            "budget": {"prior_samples": previous.PRIOR_SAMPLES, "candidates": previous.CANDIDATES,
                       "worlds": previous.WORLDS, "bootstrap": 10_000},
            "primary": "Paired Ante 5 blind-clear difference on all reached roots",
            "gate": {"point_estimate_at_least": previous.GO_POINT, "lower_ci_above": 0,
                     "upper_ci_small_effect_below": previous.SMALL_UPPER}}


@contextmanager
def run_lock(root):
    with (root / "writer.lock").open("a+b") as fd:
        if os.name == "nt":
            import msvcrt
            fd.seek(0)
            msvcrt.locking(fd.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def collect(jobs, workers, games, size):
    if not jobs:
        return
    pool = ProcessPoolExecutor(workers, initializer=ab.init_worker, initargs=(CRITIC,))
    started = time.monotonic()
    done = size - len(jobs)
    session_done = roots = 0
    pending = {}
    upcoming = iter(jobs)
    try:
        for _ in range(min(len(jobs), 2 * workers)):
            job = next(upcoming)
            pending[pool.submit(one_game, job)] = job
        while pending:
            finished, _ = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
            for future in finished:
                job = pending.pop(future)
                row = future.result()
                write(games / f"{job[0]:05d}.json", row)
                done += 1
                session_done += 1
                roots += len(row["roots"])
                if new := next(upcoming, None):
                    pending[pool.submit(one_game, new)] = new
            elapsed = time.monotonic() - started
            progress = ab.progress_line(done, size, elapsed, session_done).replace("Paired games", "Games")
            print(f"{progress} | {roots} new roots | {len(pending)} submitted", flush=True)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown()


def run(root, seeds, smoke, workers, resume):
    games = root / "games"
    plan = protocol(seeds, smoke)
    if resume:
        if not (root / "protocol.json").is_file() or read(root / "protocol.json") != plan:
            raise ValueError("Saved protocol is missing or differs from this run")
    else:
        if (root / "report.json").is_file() or any(games.glob("*.json")):
            raise ValueError("Saved games exist. Use --resume with the same protocol.")
        write(root / "protocol.json", plan)
    jobs = [(i, seed, smoke) for i, seed in enumerate(seeds) if not (games / f"{i:05d}.json").is_file()]
    print(f"Games {len(seeds) - len(jobs)}/{len(seeds)} | {root}", flush=True)
    started = time.monotonic()
    technical = preflight() if smoke else None
    games.mkdir(exist_ok=True)
    collect(jobs, workers, games, len(seeds))
    rows = [read(games / f"{i:05d}.json") for i in range(len(seeds))]
    if [(r["index"], r["seed"]) for r in rows] != list(enumerate(seeds)):
        raise RuntimeError("Saved games do not match the frozen seed list")
    report = {"protocol_sha256": sha256(root / "protocol.json"), "session_seconds": time.monotonic() - started,
              "preflight": technical, **summarize(rows, smoke)}
    write(root / "report.json", report)
    if not smoke and report["ante_5"]["blinds"]:
        result = report["ante_5"]
        lo, hi = result["ci95"]
        print(f"Ante 5 PPO {result['ppo_pass']:.1%} | lookahead {result['lookahead_pass']:.1%} | "
              f"difference {result['difference']:+.1%} | 95% CI [{lo:+.1%}, {hi:+.1%}] | {report['verdict']}", flush=True)
    print(f"Complete | {root / 'report.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    size = SMOKE_SEEDS if args.smoke else previous.FULL_SEEDS
    prefix = SMOKE_PREFIX if args.smoke else SEED_PREFIX
    seeds = [f"{prefix}_{i:08d}" for i in range(size)]
    root = (ab.RUNS / (f"{RUN}_smoke" if args.smoke else RUN)).resolve()
    if args.status:
        count = sum((root / "games" / f"{i:05d}.json").is_file() for i in range(size))
        print(f"Games {count}/{size}" + (" | complete" if (root / "report.json").is_file() else ""))
        return
    root.mkdir(exist_ok=True, parents=True)
    with run_lock(root):
        run(root, seeds, args.smoke, args.workers, args.resume)


if __name__ == "__main__":
    main()
