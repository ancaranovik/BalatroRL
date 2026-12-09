"""Versioned, player-visible one-hot observation for our Balatro agent.

Input: jackdaw.player_view/1, never Game, snapshots, RNG or hidden deck order.
Output: float32 feature arrays with variable entity counts; row order is preserved
in every targetable area. No action table and no policy decisions here.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np
from jackdaw.engine.data import load


ENCODER_VERSION = "player-onehot-v1"
UNKNOWN = "<unknown>"
NONE = "<none>"
RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace")
SUITS = ("Clubs", "Diamonds", "Hearts", "Spades")
CENTERS = load("centers")
HANDS = tuple(sorted(load("hands")))
BLINDS = tuple(sorted(load("blinds")))
TAGS = tuple(sorted(load("tags")))
VOUCHERS = tuple(sorted(k for k, c in CENTERS.items() if c.get("set") == "Voucher"))
CONSUMABLES = tuple(sorted(k for k, c in CENTERS.items() if c.get("set") in {"Tarot", "Planet", "Spectral"}))
ITEMS = tuple(sorted(k for k, c in CENTERS.items() if c.get("set") in {"Joker", "Tarot", "Planet", "Spectral", "Booster", "Voucher", "Enhanced", "Default"}))
ENHANCEMENTS = ("c_base", *sorted(k for k, c in CENTERS.items() if c.get("set") == "Enhanced"))
EDITIONS = ("foil", "holo", "polychrome", "negative")
SEALS = ("Red", "Blue", "Gold", "Purple")
PHASES = ("blind_select", "selecting_hand", "round_eval", "shop", "pack_opening", "game_over")
SLOTS = ("Small", "Big", "Boss")


def linear(value: object, scale: float = 1.0) -> float:
    """Linear normalization; no clipping of large legitimate values."""
    if not isinstance(value, (int, float)):
        return 0.0
    x = float(value)
    if math.isnan(x):
        return 0.0
    return max(-1e30, min(1e30, x / scale))


def log_scaled(value: object, scale: float = 1.0) -> float:
    """Signed logarithm; keeps debts negative and extreme scores finite."""
    if not isinstance(value, (int, float)):
        return 0.0
    x = float(value)
    if math.isnan(x):
        return 0.0
    return math.copysign(math.log1p(min(abs(x), 1e300)) / math.log1p(scale), x)


@dataclass(frozen=True)
class Field:
    name: str
    categories: tuple[str, ...] | None = None
    scale: float = 1.0
    logarithmic: bool = False
    binary: bool = False


def cat(name: str, values: tuple[str, ...]) -> Field:
    return Field(name, (NONE, UNKNOWN, *values))


def num(name: str, scale: float = 1.0, log: bool = False) -> Field:
    return Field(name, scale=scale, logarithmic=log)


def flag(name: str) -> Field:
    return Field(name, binary=True)


class Schema:
    def __init__(self, fields: tuple[Field, ...]):
        self.fields = fields
        self.columns = tuple(col for f in fields for col in (
            (f.name,) if f.categories is None else tuple(f"{f.name}={v}" for v in f.categories)
        ))
        self.index = {name: i for i, name in enumerate(self.columns)}
        if len(self.index) != len(self.columns):
            raise ValueError("Duplicate observation feature")
        self.width = len(self.columns)
        self._compiled = tuple(
            (f, self.index[f.name] if f.categories is None else
             {v: self.index[f"{f.name}={v}"] for v in f.categories})
            for f in fields
        )

    def encode(self, rows: list[Mapping]) -> np.ndarray:
        result = np.zeros((len(rows), self.width), dtype=np.float32)
        for i, row in enumerate(rows):
            for f, index in self._compiled:
                value = row.get(f.name, UNKNOWN if f.categories is not None else None)
                if f.categories is not None:
                    v = NONE if value is None else str(value)
                    result[i, index.get(v, index[UNKNOWN])] = 1.0
                elif f.binary:
                    result[i, index] = float(value is True or value == 1)
                else:
                    result[i, index] = (log_scaled if f.logarithmic else linear)(value, f.scale)
        return result


CARD_IDENTITY = (cat("rank", RANKS), cat("suit", SUITS), cat("enhancement", ENHANCEMENTS),
                 cat("edition", EDITIONS), cat("seal", SEALS))
VISIBLE_FLAGS = (flag("face_down"), flag("forced"), flag("shaking"), flag("debuff"))
STICKERS = (flag("eternal"), flag("perishable"), flag("rental"), flag("pinned"), num("perish_tally", 5))
# Numeric ability fields are kept separate; never sum unrelated values into one feature.
ABILITY_FIELDS = ("bonus", "perma_bonus", "mult", "x_mult", "t_chips", "t_mult", "h_mult", "h_x_mult",
                  "h_dollars", "p_dollars", "h_size", "d_size", "extra_value", "hands_played_at_create")
EXTRA_FIELDS = tuple(sorted({k for c in CENTERS.values() if isinstance(c.get("config"), dict)
    and isinstance(c["config"].get("extra"), dict) for k in c["config"]["extra"]
    if k not in {"poker_hand", "suit"}}))
ABILITY = (*tuple(num(f"ability.{k}", 10, True) for k in ABILITY_FIELDS),
           num("extra.scalar", 10, True),
           *tuple(num(f"extra.{k}", 10, True) for k in EXTRA_FIELDS),
           cat("extra.suit", SUITS), cat("extra.poker_hand", HANDS))
CARD_SCHEMA = Schema((*CARD_IDENTITY, *VISIBLE_FLAGS, num("position", 10), *ABILITY))
ITEM_SCHEMA = Schema((cat("identity", ITEMS), cat("kind", ("Joker", "Tarot", "Planet", "Spectral", "Booster", "Voucher", "Enhanced", "Default")),
                      *CARD_IDENTITY, *VISIBLE_FLAGS, *STICKERS, num("position", 10),
                      num("cost", 10, True), num("sell_cost", 10, True), cat("rarity", ("1", "2", "3", "4")), *ABILITY))
DECK_SCHEMA = Schema((*CARD_IDENTITY, num("perma_bonus", 10, True), num("total_count", 52), num("remaining_count", 52)))
HAND_LEVEL_SCHEMA = Schema((cat("hand_type", HANDS), num("level", 10, True), num("chips", 100, True),
                            num("mult", 10, True), num("played", 10, True), num("played_this_round", 10), flag("visible")))
BLIND_SCHEMA = Schema((cat("slot", SLOTS), cat("identity", BLINDS), cat("state", ("Upcoming", "Select", "Current", "Defeated", "Skipped")),
                       cat("tag", TAGS), cat("orbital_hand", HANDS), num("chips", 300, True)))

# All state comes from the current view; normalization scales are reference units, not caps.
GLOBAL_SCHEMA = Schema((
    cat("phase", PHASES), cat("back", tuple(sorted(k for k, c in CENTERS.items() if c.get("set") == "Back"))),
    cat("stake", tuple(str(i) for i in range(1, 9))), cat("challenge", tuple(sorted(c["id"] for c in load("challenges")))),
    cat("blind_on_deck", SLOTS), cat("blind", BLINDS), cat("last_hand_played", HANDS), cat("most_played_hand", HANDS),
    cat("last_tarot_planet", CONSUMABLES), cat("mouth_hand", HANDS), cat("last_score.hand_type", HANDS),
    cat("pack_kind", ("Arcana", "Celestial", "Spectral", "Standard", "Buffoon")),
    cat("idol_rank", RANKS), cat("idol_suit", SUITS), cat("mail_rank", RANKS), cat("ancient_suit", SUITS), cat("castle_suit", SUITS),
    num("ante", 8), num("win_ante", 8), num("round", 24), num("dollars", 25, True), num("chips", 300, True),
    num("blind_chips", 300, True), num("blind_mult", 2), num("blind_dollars", 5),
    num("hands_left", 4), num("discards_left", 3), num("hand_size", 8), num("joker_slots", 5), num("consumable_slots", 2),
    num("deck_size", 52), num("discard_size", 52), num("hands_played", 24, True), num("round_hands_played", 4),
    num("discards_used", 3), num("unused_discards", 3), num("skips", 8), num("reroll_cost", 5), num("free_rerolls", 5),
    num("interest_cap", 25), num("interest_amount", 1), num("discount_percent", 100), num("inflation", 5),
    num("rental_rate", 3), num("bankrupt_at", 20, True), num("probabilities_normal", 1), num("pack_choices", 2),
    num("last_score.chips", 300, True), num("last_score.mult", 10, True), num("last_score.total", 300, True), num("last_score.dollars", 5, True),
    flag("boss_rerolled"), flag("won"), flag("blind_boss"), flag("blind_disabled"), flag("last_score.debuffed"),
    *tuple(flag(f"voucher.{v}") for v in VOUCHERS), *tuple(flag(f"tag_present.{t}") for t in TAGS),
    *tuple(num(f"tag_count.{t}", 1) for t in TAGS), *tuple(flag(f"eye_played.{h}") for h in HANDS),
    *tuple(num(f"used.{k}", 10, True) for k in CONSUMABLES),
))

SCHEMAS = {"global": GLOBAL_SCHEMA, "hand": CARD_SCHEMA, "play": CARD_SCHEMA, "deck": DECK_SCHEMA,
           "jokers": ITEM_SCHEMA, "consumables": ITEM_SCHEMA, "shop_jokers": ITEM_SCHEMA,
           "shop_vouchers": ITEM_SCHEMA, "shop_boosters": ITEM_SCHEMA, "pack": ITEM_SCHEMA,
           "hands": HAND_LEVEL_SCHEMA, "blinds": BLIND_SCHEMA}


def entity_row(card: Mapping, position: int) -> dict:
    row = {"position": position, **{k: card.get(k, False) for k in ("face_down", "forced", "shaking")}}
    if card.get("face_down"):
        # No identity, sticker, ability, or cost from a concealed object.
        return row
    key = card.get("key")
    center = CENTERS.get(key, {})
    row.update({k: card.get(k) for k in ("rank", "suit", "edition", "seal", "debuff", "cost", "sell_cost")})
    row.update(identity=key, kind=center.get("set", UNKNOWN), rarity=center.get("rarity"),
               enhancement=key if key in ENHANCEMENTS else None)
    row.update(card.get("stickers") or {})
    ability = card.get("ability") or {}
    row.update({f"ability.{k}": ability.get(k) for k in ABILITY_FIELDS})
    extra = ability.get("extra")
    row["extra.scalar"] = extra if isinstance(extra, (int, float)) else None
    row["extra.suit"] = None
    row["extra.poker_hand"] = None
    if isinstance(extra, dict):
        for k, v in extra.items():
            if k == "remaining" and isinstance(v, str):
                # Loyalty Card exposes display text such as '5 remaining'.
                first = v.split()[0] if v.split() else ""
                v = int(first) if first.isdigit() else 0
            row[f"extra.{k}"] = v
    return row


def deck_rows(deck: list[Mapping]) -> list[dict]:
    """Multiset grouped by visible card properties; never use actual draw order."""
    totals: Counter = Counter()
    remaining: Counter = Counter()
    keys = ("rank", "suit", "key", "edition", "seal", "perma_bonus")
    for card in deck:
        signature = tuple(card.get(k) for k in keys)
        totals[signature] += 1
        remaining[signature] += int(bool(card.get("remaining")))
    rows = []
    for signature in sorted(totals, key=repr):
        row = dict(zip(keys, signature, strict=True))
        row["enhancement"] = row.pop("key")
        row.update(total_count=totals[signature], remaining_count=remaining[signature])
        rows.append(row)
    return rows


def global_row(view: Mapping) -> dict:
    game, run, current = view["game"], view["run"], view["current_round"]
    blind, pack, score = view.get("blind") or {}, view.get("pack") or {}, view.get("last_score") or {}
    tags, vouchers, usage = Counter(view.get("tags", [])), set(view.get("vouchers", [])), view.get("consumable_usage", {})
    row = {**game, **run, **current, "phase": view["phase"], "hands_played": game["hands_played"],
           "round_hands_played": current["hands_played"], "deck_size": view["deck_size"], "discard_size": view["discard_size"],
           "blind": blind.get("key"), "blind_chips": blind.get("chips"), "blind_mult": blind.get("mult"),
           "blind_dollars": blind.get("dollars"), "blind_boss": blind.get("boss"), "blind_disabled": blind.get("disabled"),
           "mouth_hand": blind.get("mouth_hand"), "pack_kind": pack.get("kind"), "pack_choices": pack.get("choices_remaining")}
    for name in ("hand_type", "chips", "mult", "total", "dollars", "debuffed"):
        row[f"last_score.{name}"] = score.get(name)
    for name, field, source in (("idol_rank", "rank", "idol_card"), ("idol_suit", "suit", "idol_card"),
                                ("mail_rank", "rank", "mail_card"), ("ancient_suit", "suit", "ancient_card"),
                                ("castle_suit", "suit", "castle_card")):
        row[name] = (current.get(source) or {}).get(field)
    row.update({f"voucher.{v}": v in vouchers for v in VOUCHERS})
    row.update({f"tag_present.{t}": tags[t] > 0 for t in TAGS})
    row.update({f"tag_count.{t}": tags[t] for t in TAGS})
    row.update({f"eye_played.{h}": h in blind.get("eye_hands", []) for h in HANDS})
    row.update({f"used.{k}": usage.get(k, 0) for k in CONSUMABLES})
    return row


REORDER_CONTEXT_DIM = 5
REORDER_CONTEXT_ZERO = (0.0,) * REORDER_CONTEXT_DIM


@dataclass(frozen=True)
class EncodedObservation:
    arrays: dict[str, np.ndarray]
    reorder_context: tuple[float, ...] = REORDER_CONTEXT_ZERO

    @property
    def shapes(self) -> dict[str, tuple[int, ...]]:
        return {name: a.shape for name, a in self.arrays.items()}


def encode_observation(view: Mapping) -> EncodedObservation:
    if view.get("format") != "jackdaw.player_view/1":
        raise ValueError("Expected jackdaw.player_view/1, not a private engine snapshot")
    shop = view.get("shop") or {}
    pack = view.get("pack") or {}
    areas = {name: view[name] for name in ("hand", "play", "jokers", "consumables")}
    areas.update({f"shop_{name}": shop.get(name, []) for name in ("jokers", "vouchers", "boosters")})
    areas["pack"] = pack.get("cards", [])
    arrays = {name: SCHEMAS[name].encode([entity_row(c, i) for i, c in enumerate(cards)]) for name, cards in areas.items()}
    arrays["global"] = GLOBAL_SCHEMA.encode([global_row(view)])[0]
    arrays["deck"] = DECK_SCHEMA.encode(deck_rows(view["deck"]))
    arrays["hands"] = HAND_LEVEL_SCHEMA.encode([{"hand_type": h, **view["hands"][h]} for h in HANDS])
    arrays["blinds"] = BLIND_SCHEMA.encode([{"slot": s, "identity": view["blinds"][s].get("key"),
                                         **view["blinds"][s]} for s in SLOTS])
    return EncodedObservation(arrays)
