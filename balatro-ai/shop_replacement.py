"""Public-only opportunities and telemetry for replacing a Joker in one shop."""
from dataclasses import dataclass

from jackdaw.env import ActionType as A
from observation_encoder import CENTERS


@dataclass(frozen=True)
class ReplacementOptions:
    action: A
    targets: tuple[int, ...]


@dataclass(frozen=True)
class ReplacementExploration:
    options: ReplacementOptions
    probability: float


def visible_joker(card):
    return not card.get("face_down") and CENTERS.get(card.get("key"), {}).get("set") == "Joker"


def sell_targets(view, actions):
    """Public estimates of sales that free a slot and leave a different offer affordable."""
    game = view["game"]
    owned = view["jokers"]
    slots = game["joker_slots"]
    if len(owned) < slots or not actions.type_mask[A.SellJoker]:
        return ()
    offers = [card for card in view["shop"]["jokers"]
              if visible_joker(card) and card.get("edition") != "negative" and card.get("cost") is not None]
    if not offers:
        return ()
    budget = game["dollars"] - game["bankrupt_at"]
    allowed = actions.entity_mask(A.SellJoker)
    return tuple(i for i, joker in enumerate(owned)
                 if allowed[i] and joker.get("sell_cost") is not None
                 and len(owned) - 1 < slots - int(joker.get("edition") == "negative")
                 and any(card["key"] != joker["key"] and card["cost"] <= budget + joker["sell_cost"] for card in offers))


def compound_pairs(view, actions):
    """Public full-slot pairs whose purchase is legal after the sale."""
    if view["phase"] != "shop":
        return ()
    game = view["game"]
    owned = view["jokers"]
    slots = game["joker_slots"]
    allowed = actions.entity_mask(A.SellJoker)
    if len(owned) < slots or allowed is None:
        return ()
    budget = game["dollars"] - game["bankrupt_at"]
    # These sales can change the borrowing limit or create a Joker. They
    # remain available as primitive actions followed by a fresh legal mask.
    special_sales = {"j_credit_card", "j_invisible"}
    offers = [(i, c) for i, c in enumerate(view["shop"]["jokers"])
              if visible_joker(c) and c.get("cost") is not None and c.get("edition") != "negative"]
    return tuple((i, j) for i, joker in enumerate(owned)
                 if allowed[i] and joker["key"] not in special_sales and joker.get("sell_cost") is not None
                 and len(owned) - 1 < slots - int(joker.get("edition") == "negative")
                 for j, offer in offers
                 if offer["key"] != joker["key"] and offer["cost"] <= max(0, budget + joker["sell_cost"]))


class ReplacementTracker:
    def __init__(self):
        self.sold_key = None
        self.followup = False
        self.awaiting_blind = 0

    def options(self, view, actions):
        if view["phase"] != "shop" or view["game"]["ante"] not in (4, 5):
            return None
        if self.followup:
            mask = actions.entity_mask(A.BuyCard)
            targets = tuple(i for i, card in enumerate(view["shop"]["jokers"])
                            if mask is not None and mask[i] and visible_joker(card)
                            and card["key"] != self.sold_key and card.get("edition") != "negative")
            return ReplacementOptions(A.BuyCard, targets) if targets else None
        targets = sell_targets(view, actions)
        return ReplacementOptions(A.SellJoker, targets) if targets else None

    def record(self, view, decision, options, counts, pairs):
        self.followup = False
        if view["phase"] == "pack_opening":
            return
        if view["phase"] != "shop" or view["game"]["ante"] not in (4, 5):
            self.sold_key = None
            return

        action, target = decision.action_type, decision.entity_target
        if options is not None:
            prefix = "eligible_sale" if options.action == A.SellJoker else "followup_buy"
            counts[prefix + "_opportunities"] += 1
            counts[prefix + "_chosen"] += int(action == options.action and target in options.targets)
        if action == A.SellJoker and len(view["jokers"]) >= view["game"]["joker_slots"]:
            counts["full_slot_sales"] += 1
            self.sold_key = view["jokers"][target]["key"]
            self.followup = options is not None and options.action == A.SellJoker and target in options.targets
        elif self.sold_key is not None and action == A.BuyCard:
            bought = view["shop"]["jokers"][target]
            if visible_joker(bought):
                if bought["key"] != self.sold_key:
                    counts["replacements"] += 1
                    pairs[(self.sold_key, bought["key"])] += 1
                    self.awaiting_blind += 1
                self.sold_key = None
        elif action == A.NextRound:
            self.sold_key = None

    def observe_result(self, result, counts):
        if self.awaiting_blind and (result.hands_used_on_clear is not None or result.terminated or result.truncated):
            counts["replacements_with_blind_outcome"] += self.awaiting_blind
            counts["replacement_next_blind_cleared"] += self.awaiting_blind * (result.hands_used_on_clear is not None)
            self.awaiting_blind = 0
        if result.terminated or result.truncated:
            self.sold_key = None
            self.followup = False


def replacement_report(counts, pairs):
    metrics = ("eligible_sale_opportunities", "eligible_sale_chosen", "followup_buy_opportunities",
               "followup_buy_chosen", "full_slot_sales", "replacements", "replacements_with_blind_outcome",
               "replacement_next_blind_cleared")
    return {**{k: counts[k] for k in metrics}, **counts,
            "pairs": [{"sell": sell, "buy": buy, "count": n} for (sell, buy), n in sorted(pairs.items())]}
