"""Test the one-hot encoder against real player views from Jackdaw 0.3.1."""
from copy import deepcopy
import unittest

import numpy as np
from jackdaw.core import Game, GameBuilder
from jackdaw.engine.actions import CashOut, OpenBooster, PlayHand, SelectBlind, SwapJokersLeft, UseConsumable

from observation_encoder import (
    CARD_SCHEMA, DECK_SCHEMA, GLOBAL_SCHEMA, HANDS, HAND_LEVEL_SCHEMA, ITEM_SCHEMA,
    SCHEMAS, encode_observation, deck_rows, log_scaled,
)


class EncoderTests(unittest.TestCase):
    def view(self, game):
        return game.player_view(12345)

    def dealt(self):
        return GameBuilder(seed="ENCODER").select_blind().build()

    def encode(self, game):
        return encode_observation(self.view(game)).arrays

    def check_schema(self, arrays):
        self.assertEqual(set(arrays), set(SCHEMAS))
        for k, a in arrays.items():
            self.assertEqual(a.dtype, np.float32)
            self.assertTrue(np.isfinite(a).all(), k)
            self.assertEqual(a.shape[-1], SCHEMAS[k].width)
            rows = a.reshape(-1, SCHEMAS[k].width)
            for f in SCHEMAS[k].fields:
                if f.categories is not None:
                    indices = [SCHEMAS[k].index[f"{f.name}={v}"] for v in f.categories]
                    self.assertTrue(np.isin(rows[:, indices], [0, 1]).all())
                    self.assertTrue((rows[:, indices].sum(axis=1) == 1).all(), f"{k}.{f.name}")
                elif f.binary:
                    self.assertTrue(np.isin(rows[:, SCHEMAS[k].index[f.name]], [0, 1]).all())

    def test_01_shapes_onehot_empty_areas(self):
        a = self.encode(self.dealt())
        self.check_schema(a)
        self.assertEqual(a["hand"].shape, (8, CARD_SCHEMA.width))
        self.assertEqual(a["deck"].shape, (52, DECK_SCHEMA.width))
        self.assertEqual(a["jokers"].shape, (0, ITEM_SCHEMA.width))
        self.assertEqual(a["hands"].shape, (12, HAND_LEVEL_SCHEMA.width))

    def test_02_hand_identity_position_red_seal(self):
        game = self.dealt()
        game.debug_add("H_A", enhancement="m_glass", edition="polychrome", seal="Red")
        view = self.view(game)
        a = encode_observation(view).arrays["hand"]
        i = next(i for i, c in enumerate(view["hand"]) if c["key"] == "m_glass")
        for name in ("rank=Ace", "suit=Hearts", "seal=Red", "enhancement=m_glass", "edition=polychrome"):
            self.assertEqual(a[i, CARD_SCHEMA.index[name]], 1, name)
        self.assertAlmostEqual(a[i, CARD_SCHEMA.index["position"]], i / 10)
        ordinary = next(i for i, c in enumerate(view["hand"]) if c["seal"] is None)
        self.assertEqual(a[ordinary, CARD_SCHEMA.index["seal=<none>"]], 1)

    def test_03_variable_hand_and_joker_count(self):
        game = self.dealt()
        for key in ("j_juggler", "j_joker", "j_jolly", "j_golden", "j_runner", "j_drunkard"):
            game.debug_add(key, edition="negative")
        a = self.encode(game)
        self.assertEqual(len(a["hand"]), 9)
        self.assertEqual(len(a["jokers"]), 6)
        self.assertAlmostEqual(a["global"][GLOBAL_SCHEMA.index["hand_size"]], 9 / 8)
        self.assertTrue((a["jokers"][:, ITEM_SCHEMA.index["edition=negative"]] == 1).all())
        self.check_schema(a)

    def test_04_deck_counts_and_permutation(self):
        game = Game.new("b_red", 1, "DECK")
        game.debug_add("H_A")
        game.debug_add("H_A")
        game.step(SelectBlind())
        view = self.view(game)
        a = encode_observation(view).arrays["deck"]
        self.assertAlmostEqual(float(a[:, DECK_SCHEMA.index["total_count"]].sum()) * 52, 54, places=4)
        self.assertAlmostEqual(float(a[:, DECK_SCHEMA.index["remaining_count"]].sum()) * 52, 46, places=4)
        hearts_ace = [r for r in deck_rows(view["deck"]) if r["rank"] == "Ace" and r["suit"] == "Hearts"]
        self.assertEqual(hearts_ace[0]["total_count"], 3)
        view["deck"].reverse()
        np.testing.assert_array_equal(a, encode_observation(view).arrays["deck"])

    def test_05_planet_changes_numeric_features(self):
        game = self.dealt()
        game.debug_add("c_mercury")
        before = self.encode(game)["hands"]
        game.step(UseConsumable(card_index=0))
        after = self.encode(game)["hands"]
        i = HANDS.index("Pair")
        for feature in ("level", "chips", "mult"):
            col = HAND_LEVEL_SCHEMA.index[feature]
            self.assertGreater(after[i, col], before[i, col])

    def test_06_hidden_identity_never_encoded(self):
        game = GameBuilder(seed="HIDDEN").boss("bl_house").select_blind().build()
        view = self.view(game)
        hidden = next(i for i, c in enumerate(view["hand"]) if c["face_down"])
        original = encode_observation(view).arrays
        for name in ("rank", "suit", "seal", "edition", "enhancement"):
            self.assertEqual(original["hand"][hidden, CARD_SCHEMA.index[f"{name}=<unknown>"]], 1)
        modified = deepcopy(view)
        modified["hand"][hidden].update(rank="Ace", suit="Spades", key="m_glass", edition="foil", seal="Red", ability={"mult": 99})
        for area in ("hand", "jokers", "consumables"):
            for c in modified[area]:
                c["id"] = 42
        for name, a in original.items():
            np.testing.assert_array_equal(a, encode_observation(modified).arrays[name])

    def test_07_joker_order_and_distinct_ability_fields(self):
        game = GameBuilder(seed="ORDER").select_blind().joker("j_runner").joker("j_joker").build()
        before = self.encode(game)["jokers"]
        self.assertEqual(before[0, ITEM_SCHEMA.index["identity=j_runner"]], 1)
        self.assertGreater(before[0, ITEM_SCHEMA.index["extra.chip_mod"]], 0)
        self.assertEqual(before[0, ITEM_SCHEMA.index["extra.chips"]], 0)
        game.step(SwapJokersLeft(idx=1))
        after = self.encode(game)["jokers"]
        self.assertEqual(after[1, ITEM_SCHEMA.index["identity=j_runner"]], 1)
        self.assertEqual(after[0, ITEM_SCHEMA.index["identity=j_joker"]], 1)

    def test_08_shop_and_pack(self):
        game = self.dealt()
        game.debug_set(chips=game.blind.chips, money=100)
        game.step(PlayHand((0,)))
        game.step(CashOut())
        view = self.view(game)
        self.assertEqual(view["phase"], "shop")
        game.debug_add("p_arcana_normal_1")
        view = self.view(game)
        a = encode_observation(view).arrays
        for name in ("jokers", "vouchers", "boosters"):
            self.assertEqual(len(a[f"shop_{name}"]), len(view["shop"][name]))
        self.check_schema(a)
        idx = next(i for i, c in enumerate(view["shop"]["boosters"]) if c["key"] == "p_arcana_normal_1")
        game.step(OpenBooster(card_index=idx))
        view = self.view(game)
        a = encode_observation(view).arrays
        self.assertEqual(view["phase"], "pack_opening")
        self.assertEqual(len(a["pack"]), len(view["pack"]["cards"]))
        self.assertEqual(a["global"][GLOBAL_SCHEMA.index["pack_kind=Arcana"]], 1)
        self.check_schema(a)

    def test_09_resources_and_large_values(self):
        game = self.dealt()
        view = self.view(game)
        view["game"]["dollars"] = -10
        view["game"]["chips"] = 1e100
        a = encode_observation(view).arrays
        self.assertLess(a["global"][GLOBAL_SCHEMA.index["dollars"]], 0)
        self.assertGreater(a["global"][GLOBAL_SCHEMA.index["chips"]], log_scaled(300, 300))
        self.check_schema(a)

    def test_10_wrong_format_rejected(self):
        with self.assertRaises(ValueError):
            encode_observation(self.dealt().to_dict())


if __name__ == "__main__":
    unittest.main(verbosity=2)
