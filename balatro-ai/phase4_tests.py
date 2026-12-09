"""Actor-critic contract tests. No PPO training, no engine internals as inputs."""
import io
import unittest
from dataclasses import replace
from itertools import combinations

import numpy as np
import torch
from jackdaw.core import Game, GameBuilder
from jackdaw.env import ActionType as A, get_action_mask

from action_interface import build_action_context
from actor_critic import FactoredActorCritic, batch_observations, masked_distribution
from factored_environment import DecisionState, FactoredEnvironment
from observation_encoder import encode_observation
from phase3_tests import shop, pack


def state_from_game(game):
    view = game.player_view(321)
    return DecisionState(encode_observation(view), build_action_context(game, view, get_action_mask(game)))


class ActorCriticTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.model = FactoredActorCritic()
        self.model.eval()

    def dealt(self):
        return GameBuilder(seed="MODEL").select_blind().build()

    def varied_states(self):
        large = self.dealt()
        for _ in range(4):
            large.debug_add("j_juggler", edition="negative")
        return [state_from_game(g) for g in (Game.new(seed="EMPTY"), self.dealt(), large, shop(), pack())]

    def test_01_dynamic_batch_and_empty_areas(self):
        states = self.varied_states()
        batch = batch_observations([s.observation for s in states])
        self.assertEqual(batch.entities["hand"].shape[:2], (5, 12))
        self.assertEqual(batch.masks["hand"].sum(dim=1).tolist()[:3], [0, 8, 12])
        self.assertEqual(batch.masks["consumables"].sum().item(), 0)
        features, values = self.model([s.observation for s in states])
        self.assertEqual(tuple(values.shape), (5,))
        self.assertEqual(tuple(features.rows("hand", 2).shape), (12, 64))
        self.assertTrue(torch.isfinite(values).all())

    def test_02_padding_does_not_change_prediction(self):
        states = self.varied_states()
        batch = self.model.predict_values([s.observation for s in states])
        solo = torch.cat([self.model.predict_values([s.observation]) for s in states])
        torch.testing.assert_close(batch, solo, atol=1e-5, rtol=1e-5)

    def test_03_masked_distribution(self):
        dist = masked_distribution(torch.tensor([0., 100., 1.]), np.array([True, False, True]))
        self.assertEqual(dist.probs[1].item(), 0)
        self.assertTrue(torch.isfinite(dist.entropy()))
        self.assertNotIn(1, dist.sample((50,)).tolist())

    def test_04_sample_and_replay_match(self):
        states = self.varied_states()
        sampled = self.model.act(states)
        replayed = self.model.evaluate_actions(states, sampled.decisions)
        self.assertEqual(sampled.decisions, replayed.decisions)
        torch.testing.assert_close(sampled.log_probs, replayed.log_probs)
        torch.testing.assert_close(sampled.values, replayed.values)
        torch.testing.assert_close(sampled.path_entropies, replayed.path_entropies)
        self.assertTrue(torch.isfinite(replayed.log_probs).all())
        self.assertTrue((replayed.log_probs <= 1e-6).all())

    def test_05_full_action_distribution_sums_to_one(self):
        s = state_from_game(self.dealt())
        actions = [s.actions.make_decision(A.PlayHand, card_target=c)
                   for n in range(1, 6) for c in combinations(range(8), n)]
        # Sum all complete PlayHand probabilities. Their sum must equal the
        # marginal type probability, including variable-length STOP paths.
        with torch.no_grad():
            f, _ = self.model([s.observation])
            marginal = masked_distribution(self.model.type_head(f.context[0]), s.actions.type_mask).probs[A.PlayHand]
            joint = self.model.evaluate_actions([s] * len(actions), actions).log_probs.exp().sum()
        torch.testing.assert_close(joint, marginal, atol=1e-5, rtol=1e-5)

    def test_06_targeted_consumable_and_entity_replay(self):
        g = self.dealt()
        g.debug_add("c_death")
        s = state_from_game(g)
        d = s.actions.make_decision(A.UseConsumable, entity_target=0, card_target=(0, 2))
        out = self.model.evaluate_actions([s], [d])
        self.assertTrue(torch.isfinite(out.log_probs).all())
        self.assertEqual(out.decisions[0], d)

    def test_07_gradients_through_actor_and_critic(self):
        g = self.dealt()
        g.debug_add("c_death")
        g.debug_add("c_mercury")
        s = state_from_game(g)
        d = s.actions.make_decision(A.UseConsumable, entity_target=0, card_target=(0, 2))
        play = s.actions.make_decision(A.PlayHand, card_target=(1, 3))
        out = self.model.evaluate_actions([s, s], [d, play])
        loss = -out.log_probs.mean() + out.values.square().mean() - 0.01 * out.path_entropies.mean()
        loss.backward()
        for name in ("type_head", "entity_pointer", "card_recurrent", "card_pointer", "stop_head", "critic", "state_encoder"):
            grads = [p.grad for p in getattr(self.model, name).parameters() if p.grad is not None]
            self.assertTrue(grads, name)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads), name)
            self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0, name)

    def test_08_greedy_and_checkpoint_roundtrip(self):
        s = state_from_game(self.dealt())
        a = self.model.act([s], deterministic=True)
        buffer = io.BytesIO()
        torch.save(self.model.state_dict(), buffer)
        buffer.seek(0)
        restored = FactoredActorCritic()
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        b = restored.act([s], deterministic=True)
        self.assertEqual(a.decisions, b.decisions)
        torch.testing.assert_close(a.log_probs, b.log_probs)
        torch.testing.assert_close(a.values, b.values)

    def test_09_forced_and_invalid_action_replay(self):
        s = state_from_game(GameBuilder(seed="FORCED").boss("bl_final_bell").select_blind().build())
        for t in (A.PlayHand, A.Discard):
            forced = s.actions.selection(t).forced
            d = s.actions.make_decision(t, card_target=(forced,))
            self.assertTrue(torch.isfinite(self.model.evaluate_actions([s], [d]).log_probs).all())
            with self.assertRaises(ValueError):
                self.model.evaluate_actions([s], [replace(d, state_token=-1)])

    def test_10_terminal_value_and_nn_rollouts(self):
        env = FactoredEnvironment(max_steps=500)
        steps = 0
        for i in range(20):
            s = env.reset(seed=f"MODEL_{i}")
            for _ in range(500):
                out = self.model.act([s])
                result = env.step(out.decisions[0])
                steps += 1
                self.assertIsNone(result.error)
                s = result.state
                if result.terminated or result.truncated:
                    self.assertFalse(result.truncated)
                    self.assertTrue(torch.isfinite(self.model.predict_values([s.observation])).all())
                    break
            else:
                self.fail("Run did not terminate")
        print(f"\nUntrained actor: 20 episodes, {steps} environment steps")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
