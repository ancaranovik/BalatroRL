"""Regression tests for the conservative public-v1 contract."""
import unittest

from jackdaw.core import GameBuilder
from jackdaw.env import ActionType as A, get_action_mask, factored_to_engine_action

from action_interface import build_action_context
from phase3_tests import dealt, all_subsets
from factored_environment import FactoredEnvironment
from ppo_trainer import PPOConfig, PPOTrainer


def context(game):
    return build_action_context(game, game.player_view(321), get_action_mask(game),
                                information_mode='public-v1')


class PublicInformationTests(unittest.TestCase):
    def test_aura_visible_remains_legal(self):
        game = dealt()
        game.debug_add('c_aura')
        game.debug_add('H_A', edition='foil')
        ctx = context(game)
        spec = ctx.selection(A.UseConsumable, 0)
        self.assertIsNotNone(spec)
        for target in all_subsets(spec):
            d = ctx.make_decision(A.UseConsumable, entity_target=0, card_target=target)
            self.assertIsNone(game.check(factored_to_engine_action(ctx.decode(d), game)))

    def test_house_aura_not_selectable_but_play_stays_legal(self):
        game = (GameBuilder(seed='PUBLIC_HOUSE').consumable('c_aura').boss('bl_house')
                .select_blind().build())
        ctx = context(game)
        self.assertTrue(all(c['face_down'] for c in game.player_view(321)['hand']))
        self.assertFalse(ctx.type_mask[A.UseConsumable])
        self.assertTrue(ctx.type_mask[A.PlayHand])
        self.assertTrue(ctx.type_mask[A.Discard])

    def test_acorn_hidden_jokers_and_edition_eligibility(self):
        game = (GameBuilder(seed='PUBLIC_ACORN').joker('j_joker').joker('j_jolly')
                .consumable('c_wheel_of_fortune').boss('bl_final_acorn').select_blind().build())
        ctx = context(game)
        for t in (A.SellJoker, A.SwapJokersLeft, A.SwapJokersRight, A.UseConsumable):
            self.assertFalse(ctx.type_mask[t], t)
            self.assertNotIn(t, ctx.entity_masks)
        self.assertTrue(ctx.type_mask[A.PlayHand])

    def test_public_config_blocks_privileged_objective_and_other_stake(self):
        with self.assertRaises(ValueError):
            PPOConfig(information_mode='public-v1', counterfactual_coef=.2)
        with self.assertRaises(ValueError):
            PPOConfig(information_mode='public-v1', stake=2)
        with self.assertRaises(ValueError):
            FactoredEnvironment(information_mode='public-v1', stakes=[2])
        self.assertEqual(PPOConfig().information_mode, 'legacy')

    def test_public_environment_starts_ante_one(self):
        env = FactoredEnvironment(information_mode='public-v1')
        state = env.reset(seed='AUDIT_PUBLIC_START')
        self.assertEqual(env.player_view['game']['ante'], 1)
        next_state = env.step(state.actions.make_decision(A.SelectBlind)).state
        self.assertTrue(next_state.actions.type_mask[A.PlayHand])


if __name__ == '__main__':
    unittest.main()
