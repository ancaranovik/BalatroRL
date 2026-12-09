"""Phase 1 — engine contract checks, not training or evaluation of an AI."""

from collections import Counter
from importlib.metadata import version
from itertools import combinations
import secrets
import unittest

from jackdaw.core import Game, GameBuilder
from jackdaw.engine.actions import PlayHand, SelectBlind, SwapJokersLeft, UseConsumable


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.key = secrets.randbits(64)

    def view(self, game):
        return game.player_view(self.key)

    def dealt(self, seed="PHASE1"):
        game = Game.new("b_red", 1, seed)
        game.step(SelectBlind())
        return game

    def test_01_install_and_player_view(self):
        self.assertEqual(version("jackdaw"), "0.3.1")
        game = self.dealt()
        view = self.view(game)
        self.assertEqual(view["format"], "jackdaw.player_view/1")
        self.assertEqual(view["phase"], "selecting_hand")
        self.assertEqual(len(view["hand"]), 8)
        self.assertEqual(len(view["deck"]), 52)
        self.assertEqual(view["deck_size"], 44)
        self.assertEqual(sum(bool(c["remaining"]) for c in view["deck"]), 44)
        self.assertNotIn("seed", view)
        self.assertNotIn("rng", view)
        hand = [c["front"] for c in view["hand"]]
        remaining = Counter(c["front"] for c in view["deck"] if c["remaining"])
        self.assertTrue(all(remaining[card] == 0 for card in hand))
        print(f"\nHand (left to right): {hand}\nRemaining deck: {sum(remaining.values())}")

    def test_02_direct_factored_play_and_discard(self):
        from jackdaw.env import ActionType, BalatroEnvironment, DirectAdapter, FactoredAction

        env = BalatroEnvironment(DirectAdapter, on_refusal="raise")
        _, mask, _ = env.reset(seed="PHASE1")
        self.assertTrue(mask.type_mask[ActionType.SelectBlind])
        _, terminated, truncated, mask, info = env.step(FactoredAction(ActionType.SelectBlind))
        self.assertFalse(terminated or truncated)
        before = self.view(info["game"])
        self.assertTrue(mask.type_mask[ActionType.Discard])
        _, terminated, truncated, mask, info = env.step(
            FactoredAction(ActionType.Discard, card_target=(0, 1))
        )
        self.assertFalse(terminated or truncated)
        after = self.view(info["game"])
        self.assertEqual(after["current_round"]["discards_left"], before["current_round"]["discards_left"] - 1)
        self.assertEqual(after["deck_size"], before["deck_size"] - 2)
        self.assertEqual(len(after["hand"]), 8)
        self.assertTrue(mask.type_mask[ActionType.PlayHand])
        _, terminated, truncated, _, info = env.step(
            FactoredAction(ActionType.PlayHand, card_target=(0,))
        )
        self.assertFalse(truncated)
        after_play = self.view(info["game"])
        self.assertEqual(after_play["current_round"]["hands_left"], after["current_round"]["hands_left"] - 1)
        self.assertGreater(after_play["game"]["chips"], 0)

    def test_03_planet_updates_hand_level(self):
        game = self.dealt("PLANET")
        game.debug_add("c_mercury")
        before = self.view(game)["hands"]["Pair"]
        game.step(UseConsumable(card_index=0))
        after = self.view(game)["hands"]["Pair"]
        self.assertEqual(after["level"], before["level"] + 1)
        self.assertGreater(after["chips"], before["chips"])
        self.assertGreater(after["mult"], before["mult"])

    def test_04_joker_changes_resources(self):
        game = self.dealt("JOKER")
        before = self.view(game)
        game.debug_add("j_juggler")
        after = self.view(game)
        self.assertEqual(after["game"]["hand_size"], before["game"]["hand_size"] + 1)
        self.assertEqual(len(after["hand"]), 9)
        game.debug_add("j_drunkard")
        after_drunkard = self.view(game)
        self.assertEqual(after_drunkard["current_round"]["discards_left"], after["current_round"]["discards_left"] + 1)

    def test_05_red_seal_and_scoring_trace(self):
        game = self.dealt("TRACE1")
        game.record_scoring = True
        game.debug_add("H_A", enhancement="m_glass", seal="Red")
        before = self.view(game)
        position = next(i for i, c in enumerate(before["hand"]) if c["key"] == "m_glass")
        card = before["hand"][position]
        self.assertEqual(card["seal"], "Red")
        self.assertEqual(card["front"], "H_A")
        game.step(PlayHand(card_indices=(position,)))
        after = self.view(game)
        self.assertIsNotNone(after["last_play"])
        self.assertTrue(any(e.kind == "retrigger" for e in game.last_play.events))

    def test_06_hidden_cards(self):
        game = GameBuilder(seed="HIDDEN").boss("bl_house").select_blind().build()
        view = self.view(game)
        hidden = [c for c in view["hand"] if c["face_down"]]
        self.assertTrue(hidden)
        for card in hidden:
            for field in ("rank", "suit", "key", "front", "seal", "edition", "ability"):
                self.assertIsNone(card[field])

    def test_07_multiple_episodes(self):
        from jackdaw.env import ActionType, BalatroEnvironment, DirectAdapter, FactoredAction

        # Deterministic smoke policy, deliberately not a strategic agent. All actions
        # are chosen from factored masks; never inspect the hidden game state.
        env = BalatroEnvironment(DirectAdapter, on_refusal="raise", max_steps=2000)
        for seed in range(10):
            _, mask, _ = env.reset(seed=f"SMOKE_{seed}")
            for _ in range(2000):
                if mask.type_mask[ActionType.SelectBlind]:
                    action = FactoredAction(ActionType.SelectBlind)
                elif mask.type_mask[ActionType.PlayHand]:
                    pos = mask.forced_card if mask.forced_card is not None else next(i for i, ok in enumerate(mask.card_mask) if ok)
                    action = FactoredAction(ActionType.PlayHand, card_target=(int(pos),))
                elif mask.type_mask[ActionType.CashOut]:
                    action = FactoredAction(ActionType.CashOut)
                elif mask.type_mask[ActionType.NextRound]:
                    action = FactoredAction(ActionType.NextRound)
                else:
                    self.fail("Unexpected phase in smoke policy")
                _, terminated, truncated, mask, info = env.step(action)
                self.assertFalse(truncated, str(info.get("refused") or info.get("not_ported")))
                if terminated:
                    break
            else:
                self.fail("Episode did not terminate")

    def test_08_joker_order(self):
        game = self.dealt("ORDER")
        game.debug_add("j_joker")
        game.debug_add("j_jolly")
        before = [c["id"] for c in self.view(game)["jokers"]]
        game.step(SwapJokersLeft(idx=1))
        after = [c["id"] for c in self.view(game)["jokers"]]
        self.assertEqual(after, before[::-1])

    def test_09_forced_card_mask(self):
        from jackdaw.env import get_action_mask

        game = GameBuilder(seed="FORCED").boss("bl_final_bell").select_blind().build()
        mask = get_action_mask(game)
        self.assertIsNotNone(mask.forced_card)
        self.assertTrue(self.view(game)["hand"][mask.forced_card]["forced"])

    def test_10_factored_action_outside_sampled_table(self):
        from jackdaw.env import ActionType, BalatroGymnasiumEnv, DirectAdapter, FactoredAction

        env = BalatroGymnasiumEnv(DirectAdapter, on_refusal="raise")
        env.reset(seed=1)
        env.step_factored(FactoredAction(ActionType.SelectBlind))
        n = len(env.player_view()["hand"])
        self.assertEqual(n, 8)
        # Inspect the private table only for this regression test. The agent will not use it.
        listed = {a.card_target for a in env._action_table if a.action_type == ActionType.PlayHand}
        all_plays = {c for k in range(1, 6) for c in combinations(range(n), k)}
        omitted = all_plays - listed
        self.assertEqual(len(all_plays), 218)
        self.assertEqual(len(listed), 200)
        self.assertEqual(len(omitted), 18)
        self.assertTrue(all(env.offers(FactoredAction(ActionType.PlayHand, card_target=c)) for c in omitted))
        before = env.player_view()["current_round"]["hands_left"]
        _, _, _, truncated, _ = env.step_factored(FactoredAction(ActionType.PlayHand, card_target=min(omitted)))
        self.assertFalse(truncated)
        self.assertEqual(env.player_view()["current_round"]["hands_left"], before - 1)
        env.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
