"""Paired information-boundary probes (legacy vs public-v1), no training.
Fixtures include engine-generated boss states and synthetic perturbations.
"""
import copy
import json
import argparse

import numpy as np
import torch
from jackdaw.core import Game, GameBuilder
from jackdaw.env import ActionType as A, get_action_mask
from action_interface import build_action_context
from observation_encoder import encode_observation
from factored_environment import DecisionState
from actor_critic import FactoredActorCritic
from public_action_mask import build_public_action_context

from phase3_tests import dealt, shop, pack


def mask_signature(ctx):
    return {
        "types": ctx.type_mask.tolist(),
        "entities": {str(k): v.tolist() for k, v in ctx.entity_masks.items()},
        "selections": {
            str(k): (v.allowed.tolist(), v.minimum, v.maximum, v.forced)
            for k, v in ctx.selections.items()
        },
    }


def probe(name, s, t, model=None, mode='public-v1'):
    g, h = Game.from_dict(s), Game.from_dict(t)
    v, w = g.player_view(321), h.player_view(321)
    same_view = v == w
    def state(game, view, mode):
        if mode=='public-v2':
            return DecisionState(encode_observation(view),build_public_action_context(view))
        return DecisionState(encode_observation(view), build_action_context(game, view, get_action_mask(game), information_mode=mode))
    a, b = state(g, v, mode), state(h, w, mode)
    same_obs = (a.observation.arrays.keys() == b.observation.arrays.keys()
                and all(np.array_equal(v, b.observation.arrays[k])
                        for k, v in a.observation.arrays.items())
                and a.observation.reorder_context == b.observation.reorder_context)
    am, bm = mask_signature(a.actions), mask_signature(b.actions)
    la, lb = state(g, v, 'legacy'), state(h, w, 'legacy')
    result = dict(case=name, private_snapshots_differ=g.to_dict() != h.to_dict(),
                  same_public_view=same_view, same_encoded_observation=same_obs,
                  same_action_masks=am == bm,
                  legacy_same_action_masks=mask_signature(la.actions) == mask_signature(lb.actions))
    if model is not None:
        outputs = []
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            for x in (a, b):
                torch.manual_seed(321)
                out = model.act([x])
                d = out.decisions[0]
                outputs.append(((d.action_type, d.entity_target, d.card_target),
                                out.log_probs.detach(), out.values.detach(), out.path_entropies.detach()))
        result['same_fixed_rng_policy_output'] = outputs[0][0] == outputs[1][0] and all(
            torch.equal(x, y) for x, y in zip(outputs[0][1:], outputs[1][1:]))
    assert result['private_snapshots_differ'], name
    assert same_view, f'{name}: not a valid equal-public-view pair'
    if am != bm:
        result['different_mask_groups'] = [k for k in am if am[k] != bm[k]]
    if name == 'face_down_aura':
        result['aura_allowed_a'] = a.actions.selection(A.UseConsumable, 0).allowed.tolist()
        result['aura_allowed_b'] = b.actions.selection(A.UseConsumable, 0).allowed.tolist()
    print(json.dumps(result))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['public-v1','public-v2'],default='public-v1')
    mode=parser.parse_args().mode
    torch.set_num_threads(1)
    torch.manual_seed(321)
    model = FactoredActorCritic().eval()
    results = []
    for name, game in [('hand', dealt('AUDIT_PUBLIC')), ('shop', shop('AUDIT_PUBLIC')),
                       ('pack', pack())]:
        s = game.to_dict()
        t = copy.deepcopy(s)
        key = next(iter(t['rng']['streams']))
        t['rng']['streams'][key] = (t['rng']['streams'][key] + 0.137) % 1.0
        results.append(probe(name + '_rng', s, t, model,mode))
        t = copy.deepcopy(s)
        t['areas']['deck'].reverse()
        results.append(probe(name + '_deck_order', s, t, model,mode))

    game = dealt('AUD_AURA')
    game.debug_add('c_aura')
    game.debug_add('H_A', edition='foil')
    s = game.to_dict()
    cards = s['areas']['hand']
    i = next(i for i, card in enumerate(cards) if card['edition'])
    j = next(j for j, card in enumerate(cards) if not card['edition'])
    cards[i]['facing'] = cards[j]['facing'] = 'back'
    t = copy.deepcopy(s)
    a, b = t['areas']['hand'][i], t['areas']['hand'][j]
    # Swap the complete concealed card contents, not merely the edition.
    # This preserves the publicly inspectable deck multiset and slot IDs.
    for k in a.keys() - {'sort_id', 'facing'}:
        a[k], b[k] = b[k], a[k]
    results.append(probe('face_down_aura', s, t, model,mode))
    # Actual boss-generated all-face-down hand; add the foil before dealing.
    for n in range(100):
        game = (GameBuilder(seed=f'PUBHOUSE{n}').card('H_A', edition='foil')
                .consumable('c_aura').boss('bl_house').select_blind().build())
        s = game.to_dict()
        cards = s['areas']['hand']
        if any(c['edition'] for c in cards):
            break
    else:
        raise AssertionError('No dealt foil fixture')
    i = next(i for i, c in enumerate(cards) if c['edition'])
    j = next(j for j, c in enumerate(cards) if not c['edition'])
    t = copy.deepcopy(s)
    a, b = t['areas']['hand'][i], t['areas']['hand'][j]
    for k in a.keys() - {'sort_id', 'facing'}:
        a[k], b[k] = b[k], a[k]
    results.append(probe('house_aura', s, t, model,mode))
    # Amber Acorn conceals Joker editions. Wheel, Hex, Ectoplasm must not
    # reveal whether a hidden editionless Joker exists.
    for key in ('c_wheel_of_fortune', 'c_hex', 'c_ectoplasm'):
        game = (GameBuilder(seed='PUBACORN').joker('j_joker', edition='foil')
                .joker('j_jolly', edition='foil').consumable(key)
                .boss('bl_final_acorn').select_blind().build())
        s = game.to_dict()
        t = copy.deepcopy(s)
        t['areas']['jokers'][0]['edition'] = None
        results.append(probe('acorn_' + key, s, t, model,mode))
    # Check a synthetic hidden eternal sticker, even though White Stake
    # does not normally generate one. No hidden sale or swap eligibility.
    s = game.to_dict()
    t = copy.deepcopy(s)
    t['areas']['jokers'][0]['stickers']['eternal'] = True
    results.append(probe('acorn_eternal', s, t, model,mode))
    t = copy.deepcopy(s)
    t['areas']['jokers'][0]['stickers']['pinned'] = True
    results.append(probe('acorn_pinned', s, t, model,mode))
    violations = [r['case'] for r in results if r['same_public_view'] and
                  (not r['same_encoded_observation'] or not r['same_action_masks'] or
                   not r['same_fixed_rng_policy_output'])]
    print(json.dumps({'probes': len(results), 'information_contract_violations': violations}))
    # A nonzero exit correctly blocks a strict public-only information claim.
    return 1 if violations else 0


if __name__ == '__main__':
    raise SystemExit(main())
