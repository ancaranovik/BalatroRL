"""Small player-visible baseline (not a scoring oracle or a complete strategy)."""
from collections import Counter
from itertools import combinations
import math

import numpy as np
from jackdaw.env import ActionType as A

from action_interface import random_decision
from observation_encoder import CARD_SCHEMA, ITEM_SCHEMA, HAND_LEVEL_SCHEMA, HANDS, RANKS, SUITS


def category(row, schema, field, values):
    return next((v for v in values if row[schema.index[f"{field}={v}"]] == 1), None)


def decode_log(x, scale):
    return math.copysign(math.expm1(min(abs(float(x))*math.log1p(scale), 690)), float(x))


def basic_hand_score(cards, levels):
    """Approximate known rank/suit score, ignoring Joker and enhancement interactions."""
    ranks = [r for r,s in cards if r is not None]
    counts = Counter(ranks)
    groups = sorted(counts.items(), key=lambda x:(x[1],x[0]), reverse=True)
    flush = len(cards)==5 and all(s is not None and s==cards[0][1] for r,s in cards)
    straight = len(counts)==5 and (max(counts)-min(counts)==4 or set(counts)=={14,2,3,4,5})
    shape = [n for _,n in groups]
    if shape==[5] and flush: kind, scoring = "Flush Five", ranks
    elif shape==[3,2] and flush: kind, scoring = "Flush House", ranks
    elif shape==[5]: kind, scoring = "Five of a Kind", ranks
    elif straight and flush: kind, scoring = "Straight Flush", ranks
    elif shape and shape[0]==4: kind, scoring = "Four of a Kind", [groups[0][0]]*4
    elif shape==[3,2]: kind, scoring = "Full House", ranks
    elif flush: kind, scoring = "Flush", ranks
    elif straight: kind, scoring = "Straight", ranks
    elif shape and shape[0]==3: kind, scoring = "Three of a Kind", [groups[0][0]]*3
    elif len(shape)>1 and shape[:2]==[2,2]: kind, scoring = "Two Pair", [groups[0][0]]*2+[groups[1][0]]*2
    elif shape and shape[0]==2: kind, scoring = "Pair", [groups[0][0]]*2
    else: kind, scoring = "High Card", [max(ranks)] if ranks else []
    base, mult = levels[kind]
    return (base+sum(11 if r==14 else min(r,10) for r in scoring))*mult


def visible_heuristic(state, rng: np.random.Generator):
    c, obs = state.actions, state.observation.arrays
    def enabled(t): return bool(c.type_mask[t])
    def decision(t, **kw): return c.make_decision(t, **kw)
    if enabled(A.UseConsumable):
        for i in np.flatnonzero(c.entity_mask(A.UseConsumable)):
            if obs["consumables"][i, ITEM_SCHEMA.index["kind=Planet"]] == 1 and c.selection(A.UseConsumable,int(i)) is None:
                return decision(A.UseConsumable, entity_target=int(i))
    if enabled(A.SelectBlind): return decision(A.SelectBlind)
    if enabled(A.PlayHand):
        spec = c.selection(A.PlayHand)
        hand = [(category(row,CARD_SCHEMA,"rank",RANKS),category(row,CARD_SCHEMA,"suit",SUITS)) for row in obs["hand"]]
        rank_values = dict(zip(RANKS,range(2,15),strict=True))
        cards = [(rank_values.get(r),s) for r,s in hand]
        levels = {kind:(decode_log(row[HAND_LEVEL_SCHEMA.index["chips"]],100),
                        decode_log(row[HAND_LEVEL_SCHEMA.index["mult"]],10)) for kind,row in zip(HANDS,obs["hands"],strict=True)}
        # Enumeration is only this small heuristic comparator, never our PPO policy.
        choices = (p for k in range(spec.minimum,spec.maximum+1)
                   for p in combinations(np.flatnonzero(spec.allowed).tolist(),k) if spec.can_finish(p))
        best = max(choices,key=lambda p:(basic_hand_score([cards[i] for i in p],levels),len(p)))
        return decision(A.PlayHand,card_target=best)
    if enabled(A.CashOut): return decision(A.CashOut)
    if enabled(A.BuyCard):
        choices = [int(i) for i in np.flatnonzero(c.entity_mask(A.BuyCard))
                   if obs["shop_jokers"][i,ITEM_SCHEMA.index["kind=Joker"]] == 1]
        if choices:
            best = min(choices,key=lambda i:obs["shop_jokers"][i,ITEM_SCHEMA.index["cost"]])
            return decision(A.BuyCard,entity_target=best)
    if enabled(A.NextRound): return decision(A.NextRound)
    if enabled(A.SkipPack): return decision(A.SkipPack)
    return random_decision(c,rng)
