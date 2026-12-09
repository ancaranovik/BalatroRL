"""B4.4 policy isolation, checkpoint parity and chronological bootstrapping."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from jackdaw.core import Game

from actor_critic import ACTOR_MODULES, PHASE_BRANCH, ModelConfig, public_phase
from evaluate_ppo import load_policy
from factored_environment import DecisionState
from observation_encoder import GLOBAL_SCHEMA, PHASES, encode_observation
from phase3_tests import all_subsets, dealt, pack, round_eval, shop
from ppo_trainer import PPOConfig, PPOTrainer, compute_gae
from public_action_mask import build_public_action_context
from train_b44 import make_arm
from jackdaw.env import ActionType


def with_phase(observation, phase):
    row = observation.arrays["global"].copy()
    for name in PHASES:
        row[GLOBAL_SCHEMA.index["phase=" + name]] = int(phase == name)
    return replace(observation, arrays={**observation.arrays, "global": row})


class FactorTrace:
    def record(self, phase, action, choices):
        self.probs = [used.probs for _, _, used, _, _, _ in choices]
        self.masks = [mask for _, _, _, _, mask, _ in choices]


class TwoPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        config = PPOConfig(information_mode="public-v2", num_envs=2, rollout_steps=8,
                           minibatch_size=8, epochs=1, seed=44000)
        model_config = ModelConfig(score_features=True, score_jokers=True, relation_attention=True,
                                   reorder_memory=True, investment_relations=True)
        trainer = PPOTrainer(config, model_config)
        trainer.train_update()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "shared.pt"
            trainer.save(path)
            cls.source, cls.checkpoint = load_policy(path)
        games = [Game.new(seed="B44_FIXTURE"), dealt(), round_eval(), shop(), pack()]
        cls.states = []
        for game in games:
            game.debug_add("c_hermit")
            view = game.player_view(440)
            cls.states.append(DecisionState(encode_observation(view), build_public_action_context(view)))

    def test_all_public_phases_and_hash_control(self):
        obs = self.states[0].observation
        probes = [with_phase(obs, p) for p in PHASES]
        model = make_arm(self.source, self.checkpoint, "phase", 44001).model
        capacity = make_arm(self.source, self.checkpoint, "capacity", 44001).model
        self.assertEqual([public_phase(o) for o in probes], list(PHASES))
        self.assertEqual(model.branch_ids(probes), [0, 0, 1, 1, 1, 0])
        self.assertEqual(set(PHASE_BRANCH), set(PHASES))
        self.assertEqual(len(set(capacity.branch_ids(probes))), 1)
        self.assertEqual(model.state_dict().keys(), capacity.state_dict().keys())
        with self.assertRaisesRegex(ValueError, "public phase"):
            model.branch_ids([with_phase(obs, "unknown")])

    @torch.no_grad()
    def test_clone_masked_factors_values_and_adam(self):
        states = self.states
        observations = [s.observation for s in states]
        baseline = make_arm(self.source, self.checkpoint, "shared", 44001)
        for arm in ("phase", "capacity"):
            trainer = make_arm(self.source, self.checkpoint, arm, 44001)
            model = trainer.model.eval()
            source_features, expected_values = self.source(observations)
            features, values = model(observations)
            torch.testing.assert_close(values, expected_values)
            shared_parameters = dict(baseline.model.named_parameters())
            for name, param in model.named_parameters():
                ref = shared_parameters[name.removeprefix("second_branch.")]
                torch.testing.assert_close(param, ref, rtol=0, atol=0)
                self.assertNotEqual(param.data_ptr(), ref.data_ptr())
                expected = baseline.optimizer.state.get(ref, {})
                actual = trainer.optimizer.state.get(param, {})
                self.assertEqual(actual.keys(), expected.keys())
                for key in expected:
                    torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
                    self.assertNotEqual(actual[key].data_ptr(), expected[key].data_ptr())
            for i, state in enumerate(states):
                self.assertTrue(state.actions.type_mask[int(ActionType.UseConsumable)])
                for action in ActionType:
                    if not state.actions.type_mask[int(action)]:
                        continue
                    mask = state.actions.entity_mask(action)
                    entity = int(np.flatnonzero(mask)[0]) if mask is not None else None
                    spec = state.actions.selection(action, entity)
                    cards = next(all_subsets(spec)) if spec is not None else None
                    decision = state.actions.make_decision(action, entity_target=entity, card_target=cards)
                    before, after = FactorTrace(), FactorTrace()
                    options = dict(deterministic=False, replay=decision, observation=state.observation)
                    self.source._one_path(source_features, i, state.actions, decoding_trace=before, **options)
                    model._one_path(features, i, state.actions, decoding_trace=after, **options)
                    for original, copied, legal in zip(before.probs, after.probs, after.masks, strict=True):
                        torch.testing.assert_close(original, copied, rtol=0, atol=0)
                        self.assertTrue(torch.all(copied[~torch.from_numpy(legal.copy())] == 0))

    def test_log_prob_replay_and_gradient_routing(self):
        trainer = make_arm(self.source, self.checkpoint, "phase", 44001)
        model, config = trainer.model, trainer.config
        options = {k: getattr(config, k) for k in ("type_exploration", "outside_shop_exploration",
                                                  "shop_type_temperature")}
        sampled = model.act(self.states, **options)
        replay = model.evaluate_actions(self.states, sampled.decisions, **options)
        torch.testing.assert_close(replay.log_probs, sampled.log_probs, rtol=0, atol=0)
        torch.testing.assert_close(replay.values, sampled.values, rtol=0, atol=0)
        for i, branch in ((1, 0), (3, 1)):
            state = self.states[i]
            trainer.optimizer.zero_grad(set_to_none=True)
            out = model.evaluate_actions([state], [sampled.decisions[i]], **options)
            (out.values.sum() - out.log_probs.sum()).backward()
            selected, unused = (model, model.second_branch) if branch == 0 else (model.second_branch, model)
            self.assertIsNotNone(selected.type_head.weight.grad)
            self.assertGreater(selected.critic[-1].bias.grad.abs().sum().item(), 0)
            self.assertIsNotNone(model.state_encoder[0].weight.grad)
            for name in (*ACTOR_MODULES, "critic"):
                self.assertTrue(all(p.grad is None for p in getattr(unused, name).parameters()))

    @torch.no_grad()
    def test_gae_crosses_both_branches_and_respects_episode_end(self):
        model = make_arm(self.source, self.checkpoint, "phase", 44001).model
        for head, value in ((model.critic, 2), (model.second_branch.critic, 5)):
            head[-1].weight.zero_()
            head[-1].bias.fill_(value)
        observations = [self.states[i].observation for i in (1, 2, 0)]
        values = model.predict_values(observations).numpy()[:, None]
        np.testing.assert_array_equal(values[:, 0], [2, 5, 2])
        rewards = np.array([[1], [3], [4]])
        next_values = np.array([[5], [2], [999]])
        terminated = np.array([[False], [False], [True]])
        truncated = np.zeros_like(terminated)
        advantage, returns = compute_gae(rewards, values, next_values, terminated, truncated, 0.9, 0.8)
        delta_last = 4 - 2
        delta_shop = 3 + 0.9 * 2 - 5 + 0.72 * delta_last
        expected = [1 + 0.9 * 5 - 2 + 0.72 * delta_shop, delta_shop, delta_last]
        np.testing.assert_allclose(advantage[:, 0], expected, atol=1e-6)
        np.testing.assert_allclose(returns[:, 0], values[:, 0] + expected, atol=1e-6)
        # A timeout bootstraps the observed blind state but cannot include
        # later rewards from the new episode in the shop transition.
        truncated[1, 0] = True
        advantage, _ = compute_gae(rewards, values, next_values, terminated, truncated, 0.9, 0.8)
        np.testing.assert_allclose(advantage[1, 0], 3 + 0.9 * 2 - 5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
