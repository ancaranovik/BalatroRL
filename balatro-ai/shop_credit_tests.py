"""Regression tests for variable-duration Shop credit under ordinary PPO."""
import unittest

import numpy as np

from ppo_trainer import compute_gae, compute_shop_gae


class ShopCreditTests(unittest.TestCase):
    def test_spans_blind_rewards_and_bootstraps_next_shop(self):
        rewards = np.array([1, 2, 3, 4, 5], dtype=np.float32)[:, None]
        values = np.array([10, 20, 30, 40, 50], dtype=np.float32)[:, None]
        next_values = np.array([20, 30, 40, 50, 999], dtype=np.float32)[:, None]
        terminated = np.array([False, False, False, False, True])[:, None]
        truncated = np.zeros_like(terminated)
        shop = np.array([True, False, False, True, False])[:, None]
        inputs = (rewards, values, next_values, terminated, truncated)
        old, old_returns = compute_gae(*inputs, 0.9, 0.8)
        adv, returns, counts = compute_shop_gae(*inputs, shop, 0.9, 0.8)
        shop_at_3 = 4 + .9 * 5 - 40
        shop_at_0 = 1 + .9 * 2 + .9**2 * 3 + .9**3 * 40 - 10 + (.9 * .8)**3 * shop_at_3
        np.testing.assert_allclose(adv[shop], [shop_at_0, shop_at_3], atol=1e-6)
        np.testing.assert_allclose(returns[shop], [shop_at_0 + 10, shop_at_3 + 40], atol=1e-6)
        np.testing.assert_array_equal(adv[~shop], old[~shop])
        np.testing.assert_array_equal(returns[~shop], old_returns[~shop])
        self.assertEqual(counts, dict(next_shop=1, termination=1, timeout=0,
                                      rollout_boundary=0, elapsed_steps_sum=5))
        full_returns, _ = compute_gae(*inputs, 0.9, 1.0)
        semi_returns, _, _ = compute_shop_gae(*inputs, shop, 0.9, 1.0)
        np.testing.assert_allclose(semi_returns, full_returns, atol=1e-5)

    def test_timeout_and_live_cutoff_use_actual_value(self):
        rewards = np.array([[1, 1], [2, 2], [999, 3]], dtype=np.float32)
        values = np.array([[3, 3], [5, 5], [0, 6]], dtype=np.float32)
        next_values = np.array([[5, 5], [7, 6], [123, 8]], dtype=np.float32)
        terminated = np.zeros_like(rewards, dtype=bool)
        truncated = np.array([[False, False], [True, False], [False, False]])
        shop = np.array([[True, True], [False, False], [True, False]])
        adv, _, counts = compute_shop_gae(rewards, values, next_values, terminated, truncated, shop, .8, .5)
        np.testing.assert_allclose(adv[0], [1 + .8 * 2 + .8**2 * 7 - 3,
                                           1 + .8 * 2 + .8**2 * 3 + .8**3 * 8 - 3])
        self.assertEqual(counts, dict(next_shop=0, termination=0, timeout=1,
                                      rollout_boundary=2, elapsed_steps_sum=6))

    def test_consecutive_shop_actions_match_ordinary_gae(self):
        rewards = np.array([[1, 1], [2, 2], [3, 3]], dtype=np.float32)
        values = np.array([[2, 2], [4, 4], [6, 6]], dtype=np.float32)
        next_values = np.array([[4, 4], [6, 6], [7, 7]], dtype=np.float32)
        terminated = np.array([[False, False], [False, False], [True, False]])
        truncated = np.zeros_like(terminated)
        shop = np.array([[True, False], [True, False], [True, False]])
        inputs = (rewards, values, next_values, terminated, truncated)
        ordinary, ordinary_returns = compute_gae(*inputs, .9, .95)
        adv, returns, counts = compute_shop_gae(*inputs, shop, .9, .95)
        np.testing.assert_allclose(adv, ordinary, atol=1e-6)
        np.testing.assert_allclose(returns, ordinary_returns, atol=1e-6)
        self.assertEqual(counts["next_shop"], 2)
        self.assertEqual(counts["termination"], 1)


if __name__ == "__main__":
    unittest.main()
