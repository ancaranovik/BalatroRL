"""Public-v2 tests; native engine is used only as an offline legality oracle."""
import unittest

import numpy as np
import torch
from jackdaw.core import Game, GameBuilder
from jackdaw.env import ActionType as A, get_action_mask, factored_to_engine_action

from action_interface import build_action_context
from public_action_mask import build_public_action_context
from observation_encoder import CENTERS
from phase3_tests import dealt, shop, pack, round_eval, all_subsets
from factored_environment import FactoredEnvironment
from ppo_trainer import PPOConfig, PPOTrainer
from actor_critic import ModelConfig
from audit_public_information import mask_signature


def check_fixture(game, *, expected_equal=False):
    view = game.player_view(321)
    ctx = build_public_action_context(view)
    legacy = build_action_context(game,view,get_action_mask(game),information_mode='public-v1')
    if expected_equal:
        assert mask_signature(ctx)==mask_signature(legacy), (view['phase'], mask_signature(ctx),mask_signature(legacy))
    count = 0
    for t in A:
        if not ctx.type_mask[t]:
            continue
        assert legacy.type_mask[t], (view['phase'],t)
        em = ctx.entity_mask(t)
        indices = [None] if em is None else np.flatnonzero(em)
        for i in indices:
            if i is not None:
                assert legacy.entity_mask(t)[i], (view['phase'],t,i)
            spec = ctx.selection(t,i)
            targets = [None] if spec is None else all_subsets(spec)
            for target in targets:
                d = ctx.make_decision(t,entity_target=i,card_target=target)
                reason = game.check(factored_to_engine_action(ctx.decode(d),game))
                assert reason is None, (view['phase'],t,i,target,reason)
                count += 1
    return count


class PublicDerivedTests(unittest.TestCase):
    def test_basic_phases_and_packs(self):
        games = [Game.new(seed='PUB2_BLIND'),dealt(),round_eval(),shop()]
        games += [pack(k) for k in ('p_arcana_normal_1','p_celestial_normal_1','p_spectral_normal_1','p_standard_normal_1','p_buffoon_normal_1')]
        for g in games:
            with self.subTest(g=g.player_view(321)['phase']):
                check_fixture(g,expected_equal=True)

    def test_catalog_consumables_in_hand_shop_blind_and_forced_hand(self):
        keys = [k for k,c in CENTERS.items() if c.get('consumeable')]
        count = 0
        for key in keys:
            for phase in ('hand','shop','blind','bell'):
                with self.subTest(key=key,phase=phase):
                    if phase=='hand': g=dealt()
                    elif phase=='shop': g=shop()
                    elif phase=='blind': g=Game.new(seed='PUB2_BLIND')
                    else: g=GameBuilder(seed='PUB2_BELL').boss('bl_final_bell').select_blind().build()
                    g.debug_add('j_joker')
                    g.debug_add(key)
                    count+=check_fixture(g,expected_equal=True)
        print(f'Public-v2 exhaustive consumable fixture actions checked: {count}')

    def test_hidden_targets(self):
        for boss, key in [('bl_house','c_aura'),('bl_final_acorn','c_hex'),('bl_mark','c_aura')]:
            g=GameBuilder(seed='PUB2_HIDE').joker('j_joker').joker('j_jolly').consumable(key).boss(boss).select_blind().build()
            check_fixture(g,expected_equal=True)

    def test_free_move_history(self):
        env=FactoredEnvironment(information_mode='public-v2',max_free_moves=2)
        s=env.reset(seed='PUB2_CAP')
        s=env.step(s.actions.make_decision(A.SelectBlind)).state
        for _ in range(2):
            s=env.step(s.actions.make_decision(A.SortHandRank)).state
        self.assertFalse(s.actions.type_mask[A.SortHandRank])
        r=env.step(s.actions.make_decision(A.PlayHand,card_target=(0,)))
        self.assertEqual(env._public_free_moves,0)
        if not r.terminated:
            self.assertTrue(r.state.actions.type_mask[A.SortHandRank])

    def test_fresh_matched_construction(self):
        with self.assertRaises(ValueError):
            PPOConfig(information_mode='public-v2',counterfactual_coef=.2)
        c=PPOConfig(information_mode='public-v2',seed=40002,num_envs=1)
        base=dict(score_features=True,score_jokers=True,relation_attention=True,reorder_memory=True,investment_relations=True)
        a=PPOTrainer(c,ModelConfig(**base))
        b=PPOTrainer(c,ModelConfig(**base,joker_rules=True,joker_rule_mode='v2-identity'))
        wa,wb=a.model.state_dict(),b.model.state_dict()
        self.assertTrue(all(torch.equal(v,wb[k]) for k,v in wa.items()))
        self.assertEqual(a.trainable_parameter_count,809882)
        self.assertEqual(b.trainable_parameter_count,819354)
        self.assertEqual(a.global_step,b.global_step,0)
        self.assertFalse(a.optimizer.state)
        self.assertFalse(b.optimizer.state)


if __name__=='__main__':
    unittest.main()
