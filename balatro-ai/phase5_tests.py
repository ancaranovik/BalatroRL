"""Reward arithmetic and integration checks, independent of PPO training."""
from dataclasses import replace
import math
import unittest

import numpy as np
from jackdaw.core import GameBuilder
from jackdaw.engine.actions import GamePhase, PlayHand
from jackdaw.env import ActionType as A, FactoredAction, ShapedReward, Transition
from jackdaw.env.game_interface import game_state

from action_interface import random_decision
from factored_environment import FactoredEnvironment
from reward_function import JackdawDemoReward, ProgressReward, RewardConfig, blind_progress_delta


def sample_transition(*, before=0, after=100, target=300, kind=A.PlayHand,
                      phase=GamePhase.SELECTING_HAND, **kwargs):
    state = game_state(GameBuilder(seed="REWARD").select_blind().build())
    prev = replace(state, chips=before, blind_chips=target)
    curr = replace(prev, chips=after, phase=phase, **kwargs)
    return Transition(prev, curr, FactoredAction(kind), curr.done, False)


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.reward = ProgressReward()

    def test_01_partial_progress(self):
        t = sample_transition(before=100, after=200)
        r = self.reward(t)
        self.assertAlmostEqual(r.score_progress, 0.2 / 3)
        self.assertAlmostEqual(r.total, 0.2 / 3 - 0.002)

    def test_02_overkill_is_capped_and_split_progress_equal(self):
        full = self.reward(sample_transition(after=900)).score_progress
        partial = sum(self.reward(sample_transition(before=a, after=b)).score_progress
                      for a, b in [(0, 120), (120, 170), (170, 400)])
        self.assertAlmostEqual(full, 0.2)
        self.assertAlmostEqual(partial, full)
        self.assertEqual(blind_progress_delta(sample_transition(before=300, after=500)), 0)

    def test_03_no_reward_farming_money_or_nonplay_actions(self):
        for kind in (A.SkipBlind, A.BuyCard, A.SellJoker, A.Discard, A.SortHandRank, A.Reroll, A.UseConsumable):
            t = sample_transition(after=999, kind=kind, dollars=100000)
            r = self.reward(t)
            self.assertAlmostEqual(r.total, -0.002, kind)
            self.assertEqual(r.score_progress, 0)

    def test_04_actual_blind_clear_old_target(self):
        game = GameBuilder(seed="CLEAR").select_blind().build()
        game.debug_set(chips=game.blind.chips-1)
        prev = game_state(game)
        game.step(PlayHand((0,)))
        curr = game_state(game)
        self.assertEqual(curr.blind_chips, 0)
        t = Transition(prev, curr, FactoredAction(A.PlayHand, card_target=(0,)), False, False)
        r = self.reward(t)
        self.assertAlmostEqual(r.score_progress, 0.2 / prev.blind_chips)
        self.assertEqual(r.blind_clear, 0.5)
        self.assertEqual(r.boss_clear, 0)

    def test_05_boss_and_true_win_awarded_once(self):
        for ante in (1, 8):
            g = GameBuilder(seed="WIN").ante(ante).boss("bl_final_bell").select_blind().build()
            g.debug_set(chips=g.blind.chips-1)
            prev = game_state(g)
            pos = next(i for i, c in enumerate(g.hand) if c.ability.get("forced_selection"))
            g.step(PlayHand((pos,)))
            curr = game_state(g)
            t = Transition(prev, curr, FactoredAction(A.PlayHand, card_target=(pos,)), ante == 8, False)
            r = self.reward(t)
            self.assertEqual(r.blind_clear, 0.5)
            self.assertEqual(r.boss_clear, 0.5)
            self.assertEqual(r.win, 5.0 if ante == 8 else 0)
            next_step = Transition(curr, curr, FactoredAction(A.CashOut), False, False)
            self.assertEqual(self.reward(next_step).win, 0)

    def test_06_actual_final_boss_loss_not_win(self):
        g = GameBuilder(seed="LOSE").ante(8).boss("bl_final_bell").select_blind().build()
        g.debug_set(hands=1)
        prev = game_state(g)
        pos = next(i for i, c in enumerate(g.hand) if c.ability.get("forced_selection"))
        g.step(PlayHand((pos,)))
        curr = game_state(g)
        self.assertTrue(curr.done)
        self.assertFalse(curr.won)
        t = Transition(prev, curr, FactoredAction(A.PlayHand), True, False)
        cfg = ProgressReward(RewardConfig(loss=1.0))
        self.assertEqual(cfg(t).win, 0)
        self.assertEqual(cfg(t).loss, -1.0)
        self.assertEqual(self.reward(t).loss, 0)

    def test_07_loss_and_truncation_distinct(self):
        cfg = ProgressReward(RewardConfig(loss=1.0))
        t = sample_transition()
        self.assertEqual(cfg(replace(t, truncated=True)).loss, 0)
        lost = replace(t, curr=replace(t.curr, done=True, phase=GamePhase.GAME_OVER), terminated=True)
        self.assertEqual(cfg(lost).loss, -1)
        self.assertEqual(cfg(replace(lost, curr=replace(lost.curr, won=True))).loss, 0)

    def test_08_invalid_and_extreme_targets(self):
        for target in (0, -1, math.inf, math.nan):
            self.assertEqual(blind_progress_delta(sample_transition(target=target)), 0)
        for chips in (math.nan, math.inf, -math.inf, 1e300):
            r = self.reward(sample_transition(after=chips))
            self.assertTrue(math.isfinite(r.total))
            self.assertGreaterEqual(r.score_progress, 0)
            self.assertLessEqual(r.score_progress, 0.2)
        for value in (-1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                RewardConfig(win=value)

    def test_09_baseline_matches_upstream_demo(self):
        baseline = JackdawDemoReward()
        original = ShapedReward(score_progress=0.1, blind_beaten=0.5, boss_beaten=0.3, loss=0)
        for t in (sample_transition(), sample_transition(after=350, phase=GamePhase.ROUND_EVAL),
                  sample_transition(kind=A.Discard, after=0), sample_transition(kind=A.BuyCard, after=0)):
            self.assertAlmostEqual(baseline(t).total, original(t))

    def test_10_environment_reward_and_reset(self):
        env = FactoredEnvironment(max_steps=2)
        s = env.reset(seed="INTEGRATION")
        r1 = env.step(s.actions.make_decision(A.SelectBlind))
        self.assertAlmostEqual(r1.reward, -0.002)
        r2 = env.step(r1.state.actions.make_decision(A.PlayHand, card_target=(0,)))
        self.assertTrue(r2.truncated)
        self.assertFalse(r2.terminated)
        self.assertEqual(r2.reward_breakdown.loss, 0)
        self.assertAlmostEqual(r2.episode_return, r1.reward + r2.reward)
        self.assertAlmostEqual(r2.reward, r2.reward_breakdown.total)
        env.reset(seed="INTEGRATION")
        self.assertEqual(env.episode_return, 0)
        self.assertEqual(env.blinds_beaten, 0)
        self.assertEqual(env.bosses_beaten, 0)

    def test_11_reward_profile_does_not_change_gameplay(self):
        a = FactoredEnvironment(reward_fn=ProgressReward())
        b = FactoredEnvironment(reward_fn=JackdawDemoReward())
        sa, sb = a.reset(seed="ABLATION"), b.reset(seed="ABLATION")
        rng = np.random.default_rng(42)
        for _ in range(2000):
            d = random_decision(sa.actions, rng)
            other = sb.actions.make_decision(d.action_type, entity_target=d.entity_target, card_target=d.card_target)
            ra, rb = a.step(d), b.step(other)
            self.assertEqual((ra.terminated, ra.truncated, ra.ante, ra.won),
                             (rb.terminated, rb.truncated, rb.ante, rb.won))
            for key, value in ra.state.observation.arrays.items():
                np.testing.assert_array_equal(value, rb.state.observation.arrays[key])
            self.assertEqual(ra.blinds_beaten, rb.blinds_beaten)
            self.assertEqual(ra.bosses_beaten, rb.bosses_beaten)
            sa, sb = ra.state, rb.state
            if ra.terminated or ra.truncated:
                break
        else:
            self.fail("Run did not end")


if __name__ == "__main__":
    unittest.main(verbosity=2)
