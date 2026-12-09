"""Held-out evaluation contract tests; no optimizer or policy mutation."""
import unittest

import torch

from actor_critic import FactoredActorCritic
from evaluate_ppo import (EvalEpisode, EvalResult, evaluate, evaluation_seeds,
                          paired_blind_difference, summarize, wilson_interval)
from visible_heuristic import basic_hand_score


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_01_seeds_stable_and_disjoint(self):
        a = evaluation_seeds("validation", 5)
        b = evaluation_seeds("test", 5)
        self.assertTrue(set(a).isdisjoint(b))
        self.assertEqual(a[2:4], evaluation_seeds("validation", 2, 2))
        self.assertFalse(any(s.startswith("TRAIN_") for s in a+b))
        with self.assertRaises(ValueError):
            evaluation_seeds("train", 3)

    def test_02_random_repeatability_and_episode_cap(self):
        seeds = evaluation_seeds("validation", 4)
        a = evaluate("random", seeds, batch_size=2, max_steps=10)
        b = evaluate("random", seeds, batch_size=2, max_steps=10)
        self.assertEqual(a.episodes, b.episodes)
        self.assertEqual(a.actions,b.actions)
        self.assertEqual([r.seed for r in a.episodes], seeds)
        self.assertTrue(all(0 < r.steps <= 10 for r in a.episodes))
        self.assertEqual(sum(a.actions.values()),sum(r.steps for r in a.episodes))

    def test_03_model_repeatability_and_rng_isolation(self):
        model = FactoredActorCritic().eval()
        weights = {k: p.clone() for k,p in model.state_dict().items()}
        rng = torch.get_rng_state().clone()
        seeds = evaluation_seeds("validation", 3)
        a = evaluate("model", seeds, model=model, max_steps=8, batch_size=2)
        b = evaluate("model", seeds, model=model, max_steps=8, batch_size=2)
        self.assertEqual(a.episodes,b.episodes)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(all(torch.equal(p,weights[k]) for k,p in model.state_dict().items()))

    def test_04_summary_and_paired_difference(self):
        a = EvalResult(tuple(EvalEpisode("a", str(i), 1, v, 0, False, False, 3, 0.)
                             for i,v in enumerate([0,1,2])), {"PlayHand":9}, 1., .5,.5)
        b = EvalResult(tuple(EvalEpisode("b", str(i), 1, v, 0, False, False, 3, 0.)
                             for i,v in enumerate([1,0,2])), {"PlayHand":9}, 1., .5,.5)
        s = summarize(a)
        self.assertAlmostEqual(s["mean_blinds"],1.)
        self.assertAlmostEqual(s["first_blind_clear_rate"],2/3)
        self.assertEqual(s["total_steps"],9)
        self.assertEqual(s["action_fractions"]["PlayHand"],1.)
        d = paired_blind_difference(a,b)
        self.assertEqual((d["better"],d["tied"],d["worse"]),(1,1,1))
        self.assertEqual(d["mean_blind_difference"],0)

    def test_05_zero_wins_is_not_zero_uncertainty(self):
        lo, hi = wilson_interval(0,32)
        self.assertAlmostEqual(lo,0.)
        self.assertGreater(hi,0.)
        lo, hi = wilson_interval(32,32)
        self.assertLess(lo,1.)
        self.assertAlmostEqual(hi,1.)

    def test_06_invalid_inputs_rejected(self):
        for seeds in ([], ["VAL_0","VAL_0"], ["TRAIN_0_0"]):
            with self.assertRaises(ValueError):
                evaluate("random",seeds)
        with self.assertRaises(ValueError):
            evaluate("model",["VAL_0"],model=FactoredActorCritic())

    def test_07_visible_heuristic_uses_legal_actions(self):
        levels = {"Pair": (10,2), "High Card":(5,1), "Straight Flush":(100,8)}
        self.assertEqual(basic_hand_score([(14,"H"),(14,"D")],levels),64)
        self.assertEqual(basic_hand_score([(r,"H") for r in (14,2,3,4,5)],levels),1000)
        result = evaluate("visible", evaluation_seeds("validation", 4), heuristic=True, max_steps=200)
        self.assertTrue(all(r.blinds>0 for r in result.episodes))
        self.assertEqual(sum(result.actions.values()),sum(r.steps for r in result.episodes))


if __name__ == "__main__":
    unittest.main(verbosity=2)
