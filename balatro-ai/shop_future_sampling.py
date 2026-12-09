"""Analysis-only continuation sampling at a public-v2 Jackdaw shop."""
from dataclasses import replace
import random

from jackdaw.core import Game

from analyze_counterfactual import action_key, clone_env, enumerate_actions
from replay_recording import observation_digest


def public_signature(env):
    state = env._state
    return (observation_digest(state.observation), state.observation.reorder_context,
            tuple(action_key(d) for d in enumerate_actions(state.actions)))


def shop_snapshot(root):
    if (root.information_mode != "public-v2" or root.player_view["phase"] != "shop"
            or root._done or root._committed_shop_buy is not None):
        raise ValueError("A stable public-v2 shop decision is required")
    view = root.player_view
    if view["hand"] or view.get("last_play") is not None:
        raise ValueError("Sampling requires an empty hand and a snapshot without a scoring trace")
    if any(card.get("face_down") for cards in (view["jokers"], view["consumables"], *view["shop"].values())
           for card in cards):
        raise ValueError("Sampling does not support a hidden shop item or inventory item")
    return root._game.to_dict()


def install_shop_snapshot(root, snapshot):
    branch = clone_env(root)
    branch._game.replace_state(snapshot)
    state = branch._read({"game": branch._game}, None)
    branch._state = replace(state, observation=replace(
        state.observation, reorder_context=root._state.observation.reorder_context))
    if branch.player_view != root.player_view or public_signature(branch) != public_signature(root):
        raise RuntimeError("Snapshot replacement changed information at the shop")
    return branch


def sample_shop_future(root, world_seed: str):
    """Re-key future RNG and permute the hidden deck in a cloned simulator.

    This is an interventional continuation, not the posterior over the
    original game's seed given its entire public history.
    """
    snapshot = shop_snapshot(root)
    if not world_seed or world_seed == snapshot["run"]["seed"]:
        raise ValueError("Each continuation needs a separate nonempty seed")
    donor = Game.new(seed=world_seed).to_dict()["rng"]
    snapshot["run"]["seed"] = donor["seed"]
    snapshot["rng"] = {**donor, "streams": {}}
    deck = sorted(snapshot["areas"]["deck"], key=lambda c: c["sort_id"])
    random.Random("shop-deck-v1:" + world_seed).shuffle(deck)
    snapshot["areas"]["deck"] = deck
    return install_shop_snapshot(root, snapshot)
