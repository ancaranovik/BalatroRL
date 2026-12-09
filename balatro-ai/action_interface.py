"""Factored, masked decisions aligned with the player-onehot-v1 entity rows.

No flat action table. A decision is (type, optional entity, optional card subset).
Card subsets are generated in strictly ascending hand-position order, followed by
STOP, so every legal subset has exactly one autoregressive representation.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import count
from numbers import Integral
from types import MappingProxyType
from typing import Mapping

import numpy as np
from jackdaw.env import ActionType, FactoredAction, factored_to_engine_action, get_consumable_target_info


ACTION_INTERFACE_VERSION = "factored-pointer-v1"
INFORMATION_MODES = ("legacy", "public-v1", "public-v2")
PUBLIC_INFORMATION_VERSION = "public-conservative-v1"
INFORMATION_CONTRACTS = {"legacy": "legacy", "public-v1": PUBLIC_INFORMATION_VERSION,
                         "public-v2": "public-derived-v2"}
NUM_TYPES = len(ActionType)
CARD_ONLY = frozenset({ActionType.PlayHand, ActionType.Discard})
ENTITY_CARDS = frozenset({ActionType.UseConsumable, ActionType.PickPackCard})
# Native indices are local to the relevant area, not concatenated shop indices.
ENTITY_AREAS = MappingProxyType({
    ActionType.BuyCard: "shop_jokers", ActionType.BuyAndUse: "shop_jokers",
    ActionType.SellJoker: "jokers", ActionType.SellConsumable: "consumables",
    ActionType.UseConsumable: "consumables", ActionType.RedeemVoucher: "shop_vouchers",
    ActionType.OpenBooster: "shop_boosters", ActionType.PickPackCard: "pack",
    ActionType.SwapJokersLeft: "jokers", ActionType.SwapJokersRight: "jokers",
    ActionType.SwapHandLeft: "hand", ActionType.SwapHandRight: "hand",
})
_TOKENS = count(1)


def _readonly_mask(values) -> np.ndarray:
    out = np.array(values, dtype=np.bool_, copy=True)
    if out.ndim != 1:
        raise ValueError("A mask must be one-dimensional")
    out.setflags(write=False)
    return out


def _indices(values) -> tuple[int, ...]:
    values = tuple(values)
    if any(not isinstance(v, Integral) or isinstance(v, (bool, np.bool_)) for v in values):
        raise ValueError("Card positions must be integers")
    return tuple(int(v) for v in values)


@dataclass(frozen=True)
class CardSelection:
    allowed: np.ndarray  # bool[N_hand]
    minimum: int
    maximum: int
    forced: int | None = None

    @property
    def stop_index(self) -> int:
        return len(self.allowed)

    def _valid_prefix(self, prefix: tuple[int, ...]) -> bool:
        return (len(prefix) <= self.maximum and
                all(0 <= i < len(self.allowed) and self.allowed[i] for i in prefix) and
                all(a < b for a, b in zip(prefix, prefix[1:])))

    def can_finish(self, prefix=()) -> bool:
        p = _indices(prefix)
        if not self._valid_prefix(p):
            return False
        if not (self.minimum <= len(p) <= self.maximum):
            return False
        return self.forced is None or self.forced in p

    def feasible(self, prefix=()) -> bool:
        """Whether a prefix can be extended to at least one legal subset."""
        p = _indices(prefix)
        if not self._valid_prefix(p):
            return False
        last = p[-1] if p else -1
        remaining = int(np.count_nonzero(self.allowed[last + 1:]))
        missing_forced = self.forced is not None and self.forced not in p
        if missing_forced and not (last < self.forced < len(self.allowed) and self.allowed[self.forced]):
            return False
        needed = max(0, self.minimum - len(p), int(missing_forced))
        return needed <= min(remaining, self.maximum - len(p))

    def next_mask(self, prefix=()) -> np.ndarray:
        """Allowed next card positions followed by one STOP slot (index N_hand)."""
        p = _indices(prefix)
        if not self.feasible(p):
            raise ValueError("Illegal or impossible card-selection prefix")
        out = np.zeros(len(self.allowed) + 1, dtype=np.bool_)
        out[-1] = self.can_finish(p)
        if len(p) < self.maximum:
            last = p[-1] if p else -1
            for i in np.flatnonzero(self.allowed[last + 1:]) + last + 1:
                out[i] = self.feasible((*p, int(i)))
        return _readonly_mask(out)


@dataclass(frozen=True)
class Decision:
    state_token: int
    action_type: ActionType
    entity_target: int | None = None
    card_target: tuple[int, ...] | None = None
    shop_buy_target: int | None = None  # policy-only commitment on a SellJoker


@dataclass(frozen=True)
class ActionContext:
    token: int
    type_mask: np.ndarray
    entity_masks: Mapping[ActionType, np.ndarray]
    selections: Mapping[tuple[ActionType, int | None], CardSelection]

    def entity_area(self, action_type: ActionType) -> str | None:
        return ENTITY_AREAS.get(ActionType(action_type))

    def entity_mask(self, action_type: ActionType) -> np.ndarray | None:
        return self.entity_masks.get(ActionType(action_type))

    def selection(self, action_type: ActionType, entity_target: int | None = None) -> CardSelection | None:
        return self.selections.get((ActionType(action_type), entity_target))

    def make_decision(self, action_type: ActionType, *, entity_target: int | None = None,
                      card_target=None) -> Decision:
        if not isinstance(action_type, Integral) or isinstance(action_type, (bool, np.bool_)):
            raise ValueError("Action type must be an integer enum")
        t = ActionType(action_type)
        if not self.type_mask[t]:
            raise ValueError(f"{t.name} is masked out")
        if t in ENTITY_AREAS:
            mask = self.entity_masks.get(t)
            if (not isinstance(entity_target, Integral) or isinstance(entity_target, (bool, np.bool_))
                    or mask is None or not 0 <= entity_target < len(mask) or not mask[entity_target]):
                raise ValueError(f"Illegal entity target for {t.name}")
            entity_target = int(entity_target)
        elif entity_target is not None:
            raise ValueError(f"{t.name} does not take an entity target")
        spec = self.selection(t, entity_target)
        if spec is None:
            if card_target is not None:
                raise ValueError(f"{t.name} does not take card targets here")
        else:
            if card_target is None:
                raise ValueError(f"{t.name} requires an explicit card selection")
            card_target = _indices(card_target)
            if not spec.can_finish(card_target):
                raise ValueError(f"Illegal complete card selection for {t.name}: {card_target}")
        return Decision(self.token, t, entity_target, card_target)

    def decode(self, decision: Decision) -> FactoredAction:
        if decision.state_token != self.token:
            raise ValueError("Stale decision: observation has changed")
        d = self.make_decision(decision.action_type, entity_target=decision.entity_target,
                               card_target=decision.card_target)
        return FactoredAction(action_type=d.action_type, entity_target=d.entity_target,
                              card_target=d.card_target)


def _area(view, name):
    if name.startswith("shop_"):
        return (view.get("shop") or {}).get(name.removeprefix("shop_"), [])
    if name == "pack":
        return (view.get("pack") or {}).get("cards", [])
    return view[name]


def terminal_context() -> ActionContext:
    return ActionContext(next(_TOKENS), _readonly_mask(np.zeros(NUM_TYPES, dtype=bool)),
                         MappingProxyType({}), MappingProxyType({}))


def build_action_context(game, view: Mapping, engine_mask, *, information_mode="legacy") -> ActionContext:
    """Construct legality only; never return Game, score previews or RNG to the policy.

    Use the current environment mask (including free-move limits), not a freshly
    computed unrestricted mask. Game is consulted only for consumable constraints.
    """
    if view.get("format") != "jackdaw.player_view/1":
        raise ValueError("Expected a player view")
    if information_mode not in INFORMATION_MODES:
        raise ValueError("Unknown information mode")
    if information_mode == "public-v2":
        raise ValueError("Use public_action_mask.build_public_action_context with public action history")
    public = information_mode == "public-v1"
    hidden = lambda card: bool(card.get("face_down"))
    visible_editionless_joker = any(not hidden(c) and c.get("edition") is None
                                    for c in view["jokers"])
    types = np.array(engine_mask.type_mask, dtype=bool, copy=True)
    if types.shape != (NUM_TYPES,):
        raise ValueError("Unexpected action type mask width")
    card_mask = _readonly_mask(engine_mask.card_mask)
    if len(card_mask) != len(view["hand"]):
        raise ValueError("Hand mask and visible hand row count disagree")
    # Engine mask omits the forced card in some phases. Preserve the visible flag.
    forced = engine_mask.forced_card
    if forced is None:
        forced = next((i for i, c in enumerate(view["hand"]) if c.get("forced")), None)
    entities = {}
    selections = {}
    for t in ActionType:
        if not types[t]:
            continue
        if t in CARD_ONLY:
            spec = CardSelection(card_mask, int(engine_mask.min_card_select),
                                 min(int(engine_mask.max_card_select), len(card_mask)), forced)
            if spec.feasible():
                selections[t, None] = spec
            else:
                types[t] = False
            continue
        if t not in ENTITY_AREAS:
            continue
        area = ENTITY_AREAS[t]
        cards = _area(view, area)
        em = np.array(engine_mask.entity_masks[t], dtype=bool, copy=True)
        if em.shape != (len(cards),):
            raise ValueError(f"Mask alignment error: {t.name} -> {area}")
        if public:
            # Conservative observable legality. A hidden identity/edition/sticker
            # is never queried to decide whether a particular target is available.
            for i in np.flatnonzero(em):
                card = cards[i]
                if t in (ActionType.SellJoker, ActionType.BuyCard, ActionType.BuyAndUse,
                         ActionType.UseConsumable, ActionType.PickPackCard,
                         ActionType.RedeemVoucher, ActionType.OpenBooster) and hidden(card):
                    em[i] = False
                if t in (ActionType.SwapJokersLeft, ActionType.SwapJokersRight):
                    neighbor = i - 1 if t == ActionType.SwapJokersLeft else i + 1
                    if hidden(card) or hidden(cards[neighbor]):
                        em[i] = False
                if t in (*ENTITY_CARDS, ActionType.BuyAndUse):
                    if card.get("key") in {"c_wheel_of_fortune", "c_ectoplasm", "c_hex"} and not visible_editionless_joker:
                        em[i] = False
                    # The legacy BuyAndUse decoder supplies implicit targets. Shop
                    # normally has no hand; don't permit implicit hidden targeting.
                    if t == ActionType.BuyAndUse and any(hidden(c) for c in view["hand"]):
                        em[i] = False
        if t in ENTITY_CARDS:
            source = "consumables" if t == ActionType.UseConsumable else "pack_cards"
            for i in np.flatnonzero(em):
                i = int(i)
                lo, hi, needs = get_consumable_target_info(game, source, i)
                allowed = card_mask
                # v0.3.1's generic target-info reports Aura as untargeted, despite
                # the real rule allowing explicit selection of an editionless card.
                if cards[i].get("key") == "c_aura":
                    lo, hi, needs = 1, 1, True
                    candidates = card_mask.copy()
                    for j in np.flatnonzero(candidates):
                        if forced is not None and j != forced:
                            candidates[j] = False
                            continue
                        if public:
                            card = view["hand"][j]
                            candidates[j] = not hidden(card) and card.get("edition") is None
                        else:
                            fa = FactoredAction(t, card_target=(int(j),), entity_target=i)
                            candidates[j] = game.check(factored_to_engine_action(fa, game)) is None
                    allowed = _readonly_mask(candidates)
                if needs:
                    spec = CardSelection(allowed, int(lo), min(int(hi), 5, len(card_mask)), forced)
                    if spec.feasible():
                        selections[t, i] = spec
                    else:
                        em[i] = False
        if not em.any():
            types[t] = False
            # Normalize so the presence of an empty native entity mask cannot
            # itself expose whether the private engine originally allowed it.
            if public:
                continue
        entities[t] = _readonly_mask(em)
    return ActionContext(next(_TOKENS), _readonly_mask(types), MappingProxyType(entities),
                         MappingProxyType(selections))


def random_decision(context: ActionContext, rng: np.random.Generator) -> Decision:
    """Random hierarchical baseline; chooses legal type, entity, then pointer tokens.

    This is NOT uniform over all complete game actions.
    """
    t = ActionType(int(rng.choice(np.flatnonzero(context.type_mask))))
    em = context.entity_mask(t)
    entity = int(rng.choice(np.flatnonzero(em))) if em is not None else None
    spec = context.selection(t, entity)
    cards = None
    if spec is not None:
        p = ()
        while True:
            i = int(rng.choice(np.flatnonzero(spec.next_mask(p))))
            if i == spec.stop_index:
                cards = p
                break
            p = (*p, i)
    return context.make_decision(t, entity_target=entity, card_target=cards)
