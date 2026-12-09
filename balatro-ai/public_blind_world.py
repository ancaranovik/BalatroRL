"""Construct approximate Jackdaw blind continuations from Player View alone."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from functools import lru_cache
import random

from jackdaw.core import Game
from jackdaw.env import ActionType as A
from jackdaw.env.game_interface import game_state

from factored_environment import FactoredEnvironment


class UnsupportedWorld(ValueError):
    """The public information is insufficient for this reconstruction."""


class BlindEnvironment(FactoredEnvironment):
    """Track the visible sort setting through ordinary actions."""

    def reset(self, **kwargs):
        self.hand_sort = "desc"
        return super().reset(**kwargs)

    def step(self, decision):
        result = super().step(decision)
        if result.error is None:
            if decision.action_type == A.SortHandRank:
                self.hand_sort = "desc"
            elif decision.action_type == A.SortHandSuit:
                self.hand_sort = "suit desc"
        return result


CARD_AREAS = ("hand", "play", "jokers", "consumables")
FACE_RANKS = {"Jack", "Queen", "King"}
SUIT_DEBUFF = {"bl_club": "Clubs", "bl_goad": "Spades", "bl_window": "Diamonds", "bl_head": "Hearts"}
RANK_IDS = {**{str(n): n for n in range(2, 11)}, "Jack": 11, "Queen": 12, "King": 13, "Ace": 14}


def without_card_ids(view):
    # These opaque tokens depend on simulator identity and have no role in rollouts.
    return {**view, **{area: [{k: v for k, v in card.items() if k != "id"} for card in view[area]]
                       for area in CARD_AREAS}}


def signature(card, *, deck=False):
    perma = card["perma_bonus"] if deck else card["ability"]["perma_bonus"]
    return tuple(card[k] for k in ("key", "front", "rank", "suit", "edition", "seal")) + (perma,)


@lru_cache(maxsize=4096)
def _template(key, front, edition, seal):
    # The fixed catalog game supplies default card definitions, never live state.
    game = Game.new(seed="BLIND_PUBLIC_CARD_CATALOG")
    sort_id = game.debug_add(front or key, enhancement=key if front and key != "c_base" else None,
                             edition=edition, seal=seal)
    return next(card for cards in game.to_dict()["areas"].values() for card in cards
                if card["sort_id"] == sort_id)


def make_card(spec, *, visible=None, active_blind, inflation, jokers):
    key, front, rank, suit, edition, seal, perma = spec
    if key == "m_stone":
        front = "S_A"  # immaterial to scoring while the card is Stone
    card = deepcopy(_template(key, front, edition, seal))
    card["added_to_deck"] = True
    card["ability"]["perma_bonus"] = perma
    card["costs"]["extra_cost"] += inflation
    if visible is not None:
        card["ability"] = deepcopy(visible["ability"])
        card["stickers"] = dict(visible["stickers"])
        card["costs"].update(cost=visible["cost"], sell_cost=visible["sell_cost"])
        card["debuff"] = visible["debuff"]
    elif active_blind:
        target_suit = SUIT_DEBUFF.get(active_blind)
        if target_suit is not None and key != "m_stone":
            red = {"Hearts", "Diamonds"}
            card["debuff"] = (key == "m_wild" or suit == target_suit
                              or ("j_smeared" in jokers and (suit in red) == (target_suit in red)))
        elif active_blind == "bl_plant":
            card["debuff"] = rank in FACE_RANKS or "j_pareidolia" in jokers
    return card


def _sort_key(card, sort_mode):
    base = card["base"]
    mult = -1000 if card["center"] == "m_stone" else (1000 if sort_mode == "suit desc" else 1)
    return (base["nominal"] + base["face_nominal"] + mult *
            (base["suit_nominal"] + base["suit_nominal_original"] * .0001), -card["sort_id"])


class PublicBlindWorlds:
    """A fixed public decision reconstructed on independently seeded new games."""

    def __init__(self, view, hand_sort):
        self.view = view = without_card_ids(view)
        self.hand_sort = hand_sort
        if (view["format"] != "jackdaw.player_view/1" or view["phase"] != "selecting_hand"
                or view["run"]["back"] != "b_red" or view["run"]["stake"] != 1
                or view["run"]["challenge"] is not None or view["blind"] is None
                or view["play"] or view["last_play"] is not None):
            raise UnsupportedWorld("unsupported_public_state")

        self.blind = blind = view["blind"]["key"] if not view["blind"]["disabled"] else None
        if blind == "bl_pillar":
            raise UnsupportedWorld("pillar_hidden_play_history")
        if blind == "bl_final_leaf":
            raise UnsupportedWorld("verdant_leaf_hidden_debuff")
        if any(c["face_down"] for area in ("jokers", "consumables") for c in view[area]):
            raise UnsupportedWorld("hidden_inventory")
        if any(c["shaking"] for area in CARD_AREAS for c in view[area]):
            raise UnsupportedWorld("snapshot_cannot_represent_shaking")
        self.jokers = {c["key"] for c in view["jokers"]}
        if blind in {"bl_water", "bl_needle"} and "j_luchador" in self.jokers:
            raise UnsupportedWorld("boss_restore_count_unobserved")

        hidden = sum(c["face_down"] for c in view["hand"])
        if hidden and (blind != "bl_house" or hidden != len(view["hand"]) or view["discard_size"]):
            raise UnsupportedWorld("ambiguous_face_down_hand")
        self.hidden = hidden
        remaining = [signature(c, deck=True) for c in view["deck"] if c["remaining"]]
        if len(remaining) != view["deck_size"] + hidden:
            raise UnsupportedWorld("ambiguous_face_down_discard")
        self.remaining = remaining
        spent = Counter(signature(c, deck=True) for c in view["deck"] if not c["remaining"])
        for c in view["hand"]:
            if not c["face_down"]:
                spent[signature(c)] -= 1
        if any(n < 0 for n in spent.values()) or sum(spent.values()) != view["discard_size"]:
            raise UnsupportedWorld("unreconciled_public_deck")

        card_rules = {"active_blind": blind, "inflation": view["game"]["inflation"], "jokers": self.jokers}
        self.inventory = {area: [make_card(signature(c), visible=c, **card_rules) for c in view[area]
                                 if not c["face_down"]]
                          for area in ("hand", "jokers", "consumables")}
        self.discard = list(spent.elements())
        self._ready_cards = {spec: make_card(spec, **card_rules)
                             for spec in set(self.remaining + self.discard)}

    def sample(self, world_seed):
        view = self.view
        snapshot = Game.new(seed=world_seed).to_dict()
        snapshot["phase"] = view["phase"]
        snapshot["run"].update(view["run"])
        game = snapshot["game"]
        game.update({k: v for k, v in view["game"].items() if k in game})
        game["hand_sort"] = self.hand_sort
        resets = snapshot["round_resets"]
        for k in ("ante", "boss_rerolled"):
            resets[k] = view["game"][k]
        resets["blind_ante"] = resets["ante"]
        resets["blind_states"] = {slot: blind["state"] for slot, blind in view["blinds"].items()}
        resets["blind_choices"] = {slot: blind["key"] for slot, blind in view["blinds"].items()
                                    if blind["key"] is not None}
        resets["blind_tags"] = {slot: view["blinds"][slot]["tag"] for slot in ("Small", "Big")}
        orbital = {slot: blind["orbital_hand"] or "High Card" for slot, blind in view["blinds"].items()}
        game["orbital_choices"] = {str(resets["ante"]): orbital}
        current = snapshot["current_round"]
        current.update(view["current_round"])
        current["most_played_poker_hand"] = view["game"]["most_played_hand"]
        for k in ("mail_card", "idol_card"):
            card = current[k]
            current[k] = {**card, "id": RANK_IDS[card["rank"]]}
        blind = {k: v for k, v in view["blind"].items() if k != "name"}
        snapshot["blind"] = {**blind, "prepped": False, "triggered": False,
                             "hands_sub": None, "discards_sub": None}
        snapshot["hands"] = view["hands"]
        snapshot["tags"] = [{"key": key} for key in view["tags"]]
        snapshot["sets"]["used_vouchers"] = view["vouchers"]
        snapshot["sets"]["used_jokers"] = sorted(self.jokers)
        snapshot["consumeable_usage"]["totals"] = view["consumable_usage"]
        snapshot["sim"].update(last_score=view["last_score"], last_blind_was_boss=blind["boss"])
        snapshot["rng"]["streams"] = {}

        slots = {area: [] for area in snapshot["areas"]}
        pool = self.remaining.copy()
        random.Random(f"blind-public-deck:{world_seed}").shuffle(pool)
        for area, cards in self.inventory.items():
            slots[area] = cards
        slots["deck"] = [{**self._ready_cards[c], "facing": "back"} for c in pool[self.hidden:]]
        slots["discard"] = [self._ready_cards[c] for c in self.discard]
        if self.hidden:
            hidden_hand = [{**self._ready_cards[c], "facing": "back"} for c in pool[:self.hidden]]
            slots["hand"] = sorted(hidden_hand, key=lambda c: _sort_key(c, self.hand_sort), reverse=True)
        next_id = 1
        for area, cards in slots.items():
            snapshot["areas"][area] = [{**c, "sort_id": next_id + i} for i, c in enumerate(cards)]
            next_id += len(cards)
        snapshot["sim"]["next_sort_id"] = next_id
        return Game.from_dict(snapshot)


def rollout_environment(game, *, steps_left, max_free_moves, history, blind_hands, hand_sort, view_key=0):
    env = BlindEnvironment(max_steps=steps_left, max_free_moves=max_free_moves, information_mode="public-v2")
    env._view_key = view_key
    env._done = False
    env._committed_shop_buy = None
    env.hand_sort = hand_sort
    env._env._adapter._game = game
    env._env._state = game_state(game)
    env._public_free_moves = env._env._free_moves = history.streak
    env.reorder_history = deepcopy(history)
    env.hands_played_in_blind = blind_hands
    env._state = env._read({"game": game}, None)
    return env
