"""Public-v2 legality: no Game, engine mask, queries, or private snapshot.

Inputs are player_view/1, fixed game rule catalog and the publicly observed
number of consecutive reorder actions. Derived from Jackdaw 0.3.1 stable
decision-phase rules; ambiguous hidden targets are conservatively excluded.
"""
from types import MappingProxyType

import numpy as np
from jackdaw.env import ActionType as A
from jackdaw.env.action_space import FREE_ACTION_TYPES
from observation_encoder import CENTERS
from action_interface import ActionContext, CardSelection, NUM_TYPES, _TOKENS, _readonly_mask


def build_public_action_context(view, *, free_moves=0, max_free_moves=10):
    if view.get('format') != 'jackdaw.player_view/1':
        raise ValueError('Expected public player_view/1')
    phase = view['phase']
    if phase not in {'blind_select', 'selecting_hand', 'round_eval', 'shop', 'pack_opening', 'game_over'}:
        raise ValueError(f'Unknown phase: {phase}')
    types = np.zeros(NUM_TYPES, dtype=bool)
    entities, selections = {}, {}
    game, cr = view['game'], view['current_round']
    hand, jokers, cons = view['hand'], view['jokers'], view['consumables']
    shop, pack = view.get('shop') or {}, view.get('pack') or {}
    kind = pack.get('kind')
    n, nj, nc = len(hand), len(jokers), len(cons)
    forced = next((i for i,c in enumerate(hand) if c.get('forced')), None)
    all_cards = _readonly_mask(np.ones(n, dtype=bool))
    free = max_free_moves is None or free_moves < max_free_moves
    spendable = game['dollars'] - game['bankrupt_at']
    js, cs = game['joker_slots'], game['consumable_slots']

    def visible(c):
        return not c.get('face_down') and c.get('key') is not None

    def afford(c):
        cost = c.get('cost')
        return visible(c) and cost is not None and (cost <= 0 or cost <= spendable)

    def catalog(c):
        return CENTERS.get(c.get('key'), {}) if visible(c) else {}

    def enable(t, allowed=True):
        if allowed and (free or t not in FREE_ACTION_TYPES):
            types[t] = True

    def entity(t, cards, predicate):
        if not free and t in FREE_ACTION_TYPES:
            return
        mask = _readonly_mask([predicate(i,c) for i,c in enumerate(cards)])
        if mask.any():
            types[t] = True
            entities[t] = mask

    def selection(t, i, lo, hi, allowed=all_cards):
        spec = CardSelection(allowed, lo, min(hi, 5, n), forced)
        if spec.feasible():
            selections[t,i] = spec
            return True
        return False

    def swaps(cards, left, right, safe):
        entity(left, cards, lambda i,c: i>0 and safe(c) and safe(cards[i-1]))
        entity(right, cards, lambda i,c: i+1<len(cards) and safe(c) and safe(cards[i+1]))

    # Use only observable editionless targets, not a query about hidden items.
    editionless = any(visible(c) and c.get('edition') is None for c in jokers)
    targeted_phase = phase == 'selecting_hand' or (phase == 'pack_opening' and kind in {'Arcana','Spectral','Celestial'})

    def usable(t, i, card, *, held=False):
        center = catalog(card)
        if not center.get('consumeable') or view['play']:
            return False
        name = center['name']
        cfg = center.get('config')
        cfg = cfg if isinstance(cfg, dict) else {}
        if name == 'Aura':
            # No engine-selected implicit hidden card targets.
            if t == A.BuyAndUse:
                return False
            allowed = _readonly_mask([visible(c) and c.get('edition') is None and (forced is None or i==forced)
                                      for i,c in enumerate(hand)])
            return selection(t,i,1,1,allowed)
        if name in {'The Hermit','Temperance','Black Hole'} or 'hand_type' in cfg:
            return True
        if name in {'The Wheel of Fortune','Ectoplasm','Hex'}:
            return editionless
        if name == 'Ankh':
            return nj>0 and js>1 and (t == A.BuyAndUse or nj<js)
        room = nc<cs or held
        if name in {'The Emperor','The High Priestess'}:
            return room
        if name == 'The Fool':
            return room and game.get('last_tarot_planet') not in {None,'c_fool'}
        if name in {'Judgement','The Soul','Wraith'}:
            return nj<js
        if targeted_phase and cfg.get('max_highlighted'):
            if t == A.BuyAndUse:
                return False
            return selection(t,i,int(cfg.get('min_highlighted',1)),int(cfg['max_highlighted']))
        return targeted_phase and n>1 and name in {'Familiar','Grim','Incantation','Immolate','Sigil','Ouija'}

    if phase != 'game_over':
        entity(A.SellJoker,jokers,lambda i,c: visible(c) and not (c.get('stickers') or {}).get('eternal'))
        entity(A.SellConsumable,cons,lambda i,c: True)
        entity(A.UseConsumable,cons,lambda i,c: usable(A.UseConsumable,i,c,held=True))
        swaps(jokers,A.SwapJokersLeft,A.SwapJokersRight,
              lambda c: visible(c) and not (c.get('stickers') or {}).get('pinned'))
    if phase == 'blind_select':
        enable(A.SelectBlind)
        enable(A.SkipBlind,game['blind_on_deck'] in {'Small','Big'})
        vs = view['vouchers']
        enable(A.RerollBoss,spendable>=10 and ('v_retcon' in vs or ('v_directors_cut' in vs and not game['boss_rerolled'])))
    elif phase == 'selecting_hand':
        for t, field in ((A.PlayHand,'hands_left'),(A.Discard,'discards_left')):
            if n and cr[field]>0 and selection(t,None,1,5):
                enable(t)
        enable(A.SortHandRank,n>1)
        enable(A.SortHandSuit,n>1)
        swaps(hand,A.SwapHandLeft,A.SwapHandRight,lambda c: True)
    elif phase == 'round_eval':
        enable(A.CashOut)
    elif phase == 'shop':
        def buy(i,c):
            if not afford(c):
                return False
            s = catalog(c).get('set')
            bonus = int(c.get('edition')=='negative')
            return nj<js+bonus if s=='Joker' else nc<cs+bonus if s in {'Tarot','Planet','Spectral'} else bool(s)
        offered = shop.get('jokers',[])
        entity(A.BuyCard,offered,buy)
        entity(A.BuyAndUse,offered,lambda i,c: afford(c) and usable(A.BuyAndUse,i,c))
        entity(A.RedeemVoucher,shop.get('vouchers',[]),lambda i,c: visible(c) and c.get('cost') is not None and c['cost']<=spendable)
        entity(A.OpenBooster,shop.get('boosters',[]),lambda i,c: afford(c))
        enable(A.Reroll,cr['free_rerolls']>0 or cr['reroll_cost']<=0 or cr['reroll_cost']<=spendable)
        enable(A.NextRound)
    elif phase == 'pack_opening':
        offered = pack.get('cards',[])
        def pick(i,c):
            s = catalog(c).get('set')
            if s == 'Joker':
                return c.get('edition')=='negative' or nj<js
            if s in {'Tarot','Planet','Spectral'}:
                return usable(A.PickPackCard,i,c)
            return visible(c) and bool(s)
        if pack['choices_remaining']>0:
            entity(A.PickPackCard,offered,pick)
        enable(A.SkipPack,bool(offered) and (kind in {'Celestial','Standard','Buffoon'} or n>0 or game['hand_size']<=0))
        swaps(hand,A.SwapHandLeft,A.SwapHandRight,lambda c: True)
    return ActionContext(next(_TOKENS), _readonly_mask(types), MappingProxyType(entities), MappingProxyType(selections))
