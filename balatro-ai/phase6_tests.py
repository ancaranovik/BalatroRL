"""Validate rollout math, factored PPO gradients, and update-boundary resume."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from actor_critic import FactoredActorCritic, ModelConfig
from factored_environment import FactoredEnvironment
from ppo_trainer import PPOConfig, PPOTrainer, RolloutCollector, compute_gae, clipped_policy_loss


class PPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_01_gae_discounted_and_boundary(self):
        rewards = np.array([[1.], [2.], [3.]], np.float32)
        values = np.array([[.5], [1.], [1.5]], np.float32)
        next_values = np.array([[1.], [1.5], [9.]], np.float32)
        term = np.array([[False], [False], [True]])
        trunc = np.zeros_like(term)
        adv, returns = compute_gae(rewards, values, next_values, term, trunc, .9, .8)
        expected = np.array([1.4 + .72*(2.35 + .72*1.5), 2.35 + .72*1.5, 1.5])
        np.testing.assert_allclose(adv[:,0], expected, rtol=1e-6)
        np.testing.assert_allclose(returns, adv + values)

    def test_02_timeout_bootstrap_but_no_cross_episode_gae(self):
        rewards = np.array([[1., 1.], [10., 20.]], np.float32)
        v = np.zeros_like(rewards)
        nv = np.array([[2., 3.], [0., 0.]], np.float32)
        terminated = np.array([[False, True], [True, True]])
        truncated = np.array([[True, False], [False, False]])
        adv, _ = compute_gae(rewards, v, nv, terminated, truncated, .9, .95)
        np.testing.assert_allclose(adv, [[2.8, 1.], [10.,20.]], rtol=1e-6)

    def test_03_ppo_clip_positive_and_negative_advantage(self):
        ratios = torch.tensor([1.5, .5, 1.5, .5])
        adv = torch.tensor([1., -1., -1., 1.])
        loss, kl, fraction = clipped_policy_loss(ratios.log(), torch.zeros(4), adv, .2)
        self.assertAlmostEqual(loss.item(), -(1.2 - .8 - 1.5 + .5)/4, places=6)
        self.assertGreater(kl.item(), 0)
        self.assertEqual(fraction.item(), 1.)
        loss, kl, fraction = clipped_policy_loss(torch.zeros(4), torch.zeros(4), adv, .2)
        self.assertEqual(kl.item(), 0.)
        self.assertEqual(fraction.item(), 0.)

    def test_04_rollout_preserves_joint_probabilities_and_bootstrap(self):
        torch.manual_seed(7)
        model = FactoredActorCritic()
        cfg = PPOConfig(num_envs=2, rollout_steps=3, max_steps=1, seed=17)
        collector = RolloutCollector(cfg)
        r = collector.collect(model)
        self.assertEqual(r.size, 6)
        self.assertTrue(r.truncated.all())
        self.assertFalse(r.terminated.any())
        self.assertEqual(len(r.episodes), 6)
        with torch.no_grad():
            replay = model.evaluate_actions(r.states, r.decisions)
        np.testing.assert_allclose(replay.log_probs.numpy(), r.old_log_probs.reshape(-1), atol=1e-5)
        # Reconstruct an individual timeout: the bootstrap must be evaluated on
        # its final state, not on the new run allocated after it.
        env = FactoredEnvironment(max_steps=1)
        s = env.reset(seed="TRAIN_17_0")
        d = r.decisions[0]
        final = env.step(s.actions.make_decision(d.action_type, entity_target=d.entity_target, card_target=d.card_target))
        with torch.no_grad():
            expected = model.predict_values([final.state.observation]).item()
        self.assertAlmostEqual(r.next_values[0, 0], expected, places=5)

    def test_05_continuing_values_shift_correctly(self):
        model = FactoredActorCritic()
        r = RolloutCollector(PPOConfig(num_envs=2, rollout_steps=4)).collect(model)
        for t in range(3):
            keep = ~(r.terminated[t] | r.truncated[t])
            np.testing.assert_allclose(r.next_values[t, keep], r.values[t+1, keep])
        self.assertTrue(np.isfinite(r.returns).all())

    def test_06_training_updates_parameters(self):
        trainer = PPOTrainer(PPOConfig(num_envs=2, rollout_steps=8, minibatch_size=8, epochs=2))
        initial = {k: v.detach().clone() for k, v in trainer.model.named_parameters()}
        stats = trainer.train_update()
        self.assertEqual(trainer.global_step, 16)
        self.assertEqual(trainer.update_count, 1)
        self.assertGreater(stats["optimizer_steps"], 0)
        self.assertTrue(any(not torch.equal(initial[k], v) for k, v in trainer.model.named_parameters()))
        self.assertTrue(all(torch.isfinite(v).all() for v in trainer.model.parameters()))

    def test_07_checkpoint_resume_and_version_guard(self):
        config = PPOConfig(num_envs=2, rollout_steps=4, minibatch_size=4, epochs=1)
        trainer = PPOTrainer(config, ModelConfig())
        trainer.train_update()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            trainer.save(path)
            resumed = PPOTrainer.load(path)
            self.assertEqual(resumed.config, config)
            self.assertEqual(resumed.global_step, trainer.global_step)
            self.assertEqual(resumed.update_count, trainer.update_count)
            self.assertGreater(resumed.collector.next_episode, trainer.collector.next_episode)
            self.assertEqual(len(resumed.optimizer.state), len(trainer.optimizer.state))
            for a,b in zip(resumed.model.parameters(), trainer.model.parameters(), strict=True):
                torch.testing.assert_close(a,b)
            resumed.train_update()
            self.assertEqual(resumed.global_step, 16)
            bad = torch.load(path, weights_only=True)
            bad["versions"]["action"] = "wrong"
            torch.save(bad, path)
            with self.assertRaises(ValueError):
                PPOTrainer.load(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
