"""Regression tests for the direct action interface and pointer masks."""
from itertools import combinations
import unittest

import numpy as np
from jackdaw.core import Game, GameBuilder
from jackdaw.engine.actions import CashOut, OpenBooster, PlayHand, SelectBlind
from jackdaw.env import ActionType as A, factored_to_engine_action, get_action_mask

from action_interface import build_action_context, random_decision
from factored_environment import FactoredEnvironment
from observation_encoder import encode_observation


def context(game):
    view = game.player_view(1234)
    ctx = build_action_context(game, view, get_action_mask(game))
    obs = encode_observation(view)
    for t, mask in ctx.entity_masks.items():
        assert len(mask) == len(obs.arrays[ctx.entity_area(t)]), t
    return ctx


def dealt(seed="ACTION"):
    return GameBuilder(seed=seed).select_blind().build()


def round_eval(seed="ACTION"):
    game = dealt(seed)
    game.debug_set(chips=game.blind.chips, money=100)
    game.step(PlayHand((0,)))
    return game


def shop(seed="ACTION"):
    game = round_eval(seed)
    game.step(CashOut())
    return game


def pack(key="p_arcana_normal_1"):
    game = shop()
    game.debug_add(key)
    i = len(game.shop_boosters) - 1
    game.step(OpenBooster(i))
    return game


def all_subsets(spec, prefix=()):
    for i in np.flatnonzero(spec.next_mask(prefix)):
        if i == spec.stop_index:
            yield prefix
        else:
            yield from all_subsets(spec, (*prefix, int(i)))


def choose(game, t, entity=None, cards=None):
    ctx = context(game)
    if entity is None and ctx.entity_mask(t) is not None:
        entity = int(np.flatnonzero(ctx.entity_mask(t))[0])
    spec = ctx.selection(t, entity)
    if cards is None and spec is not None:
        cards = next(all_subsets(spec))
    d = ctx.make_decision(t, entity_target=entity, card_target=cards)
    action = factored_to_engine_action(ctx.decode(d), game)
    assert game.check(action) is None, (t, game.check(action))
    game.step(action)


class ActionTests(unittest.TestCase):
    def test_01_normal_combinatorial_space(self):
        game = dealt()
        ctx = context(game)
        expected = {c for k in range(1, 6) for c in combinations(range(8), k)}
        for t in (A.PlayHand, A.Discard):
            got = list(all_subsets(ctx.selection(t)))
            self.assertEqual(len(got), 218)
            self.assertEqual(set(got), expected)

    def test_02_large_hand_has_no_500_slot_cap(self):
        game = dealt()
        for _ in range(4):
            game.debug_add("j_juggler", edition="negative")
        ctx = context(game)
        spec = ctx.selection(A.PlayHand)
        self.assertEqual(len(spec.allowed), 12)
        got = set(all_subsets(spec))
        expected = {c for k in range(1, 6) for c in combinations(range(12), k)}
        self.assertEqual(got, expected)
        self.assertEqual(len(got), 1585)
        choose(game, A.PlayHand, cards=(7, 8, 9, 10, 11))

    def test_03_forced_card_prefix_feasibility(self):
        game = GameBuilder(seed="FORCED").boss("bl_final_bell").select_blind().build()
        ctx = context(game)
        for t in (A.PlayHand, A.Discard):
            spec = ctx.selection(t)
            self.assertIsNotNone(spec.forced)
            got = list(all_subsets(spec))
            expected = {c for k in range(1, 6) for c in combinations(range(len(spec.allowed)), k) if spec.forced in c}
            self.assertEqual(set(got), expected)
            self.assertEqual(len(got), len(expected))
            self.assertFalse(spec.next_mask(())[-1])
        choose(game, A.Discard, cards=(ctx.selection(A.Discard).forced,))

    def test_04_death_exact_two_and_explicit_targets(self):
        game = dealt()
        game.debug_add("c_death")
        ctx = context(game)
        spec = ctx.selection(A.UseConsumable, 0)
        self.assertEqual((spec.minimum, spec.maximum), (2, 2))
        self.assertFalse(spec.next_mask(())[-1])
        self.assertFalse(spec.next_mask((0,))[-1])
        self.assertTrue(spec.next_mask((0, 1))[-1])
        self.assertFalse(spec.next_mask(())[-2])  # last card cannot start a two-card prefix
        self.assertEqual(len(list(all_subsets(spec))), 28)
        for bad in (None, (), (0,), (1, 0), (0, 0), (0, 1, 2)):
            with self.assertRaises(ValueError):
                ctx.make_decision(A.UseConsumable, entity_target=0, card_target=bad)
        choose(game, A.UseConsumable, entity=0, cards=(0, 1))

    def test_05_aura_only_editionless(self):
        game = dealt()
        game.debug_add("H_A", edition="foil")
        game.debug_add("c_aura")
        ctx = context(game)
        spec = ctx.selection(A.UseConsumable, 0)
        self.assertEqual((spec.minimum, spec.maximum), (1, 1))
        view = game.player_view(1234)
        for i, card in enumerate(view["hand"]):
            self.assertEqual(bool(spec.allowed[i]), card["edition"] is None)
        target = int(np.flatnonzero(spec.allowed)[-1])
        choose(game, A.UseConsumable, entity=0, cards=(target,))

    def test_06_planet_has_no_card_target(self):
        game = dealt()
        game.debug_add("c_mercury")
        ctx = context(game)
        self.assertIsNone(ctx.selection(A.UseConsumable, 0))
        with self.assertRaises(ValueError):
            ctx.make_decision(A.UseConsumable, entity_target=0, card_target=(0,))
        choose(game, A.UseConsumable, entity=0)

    def test_07_masked_actions_and_invalid_indices(self):
        game = dealt()
        game.debug_set(discards=0)
        game.debug_add("j_joker", eternal=True)
        ctx = context(game)
        self.assertFalse(ctx.type_mask[A.Discard])
        self.assertFalse(ctx.type_mask[A.SellJoker])
        self.assertFalse(ctx.type_mask[A.BuyCard])
        for cards in ((), (0, 0), (1, 0), (8,), (-1,), (0.5,), (True,), (0, 1, 2, 3, 4, 5)):
            with self.assertRaises(ValueError):
                ctx.make_decision(A.PlayHand, card_target=cards)
        self.assertFalse(context(game).type_mask[A.SwapJokersLeft])

    def test_08_shop_targets_and_economy(self):
        game = shop()
        game.debug_set(money=0)
        ctx = context(game)
        self.assertFalse(ctx.type_mask[A.BuyCard])
        self.assertFalse(ctx.type_mask[A.RedeemVoucher])
        self.assertFalse(ctx.type_mask[A.OpenBooster])
        game.debug_set(money=100)
        ctx = context(game)
        self.assertEqual(ctx.entity_area(A.BuyCard), "shop_jokers")
        self.assertEqual(ctx.entity_area(A.RedeemVoucher), "shop_vouchers")
        self.assertEqual(ctx.entity_area(A.OpenBooster), "shop_boosters")
        self.assertTrue(ctx.type_mask[A.BuyCard])

    def test_09_all_23_action_types_execute(self):
        cases = {
            A.SelectBlind: lambda: Game.new(seed="COVER"), A.SkipBlind: lambda: Game.new(seed="COVER"),
            A.PlayHand: dealt, A.Discard: dealt, A.CashOut: round_eval,
            A.Reroll: shop, A.NextRound: shop, A.SkipPack: pack, A.BuyCard: shop,
            A.RedeemVoucher: shop, A.OpenBooster: shop, A.PickPackCard: lambda: pack("p_buffoon_normal_1"),
            A.SwapHandLeft: dealt, A.SwapHandRight: dealt, A.SortHandRank: dealt, A.SortHandSuit: dealt,
            A.SellJoker: lambda: GameBuilder(seed="COVER").joker("j_joker").build(),
            A.SellConsumable: lambda: GameBuilder(seed="COVER").consumable("c_mercury").build(),
            A.UseConsumable: lambda: GameBuilder(seed="COVER").consumable("c_mercury").build(),
            A.SwapJokersLeft: lambda: GameBuilder(seed="COVER").joker("j_joker").joker("j_jolly").build(),
            A.SwapJokersRight: lambda: GameBuilder(seed="COVER").joker("j_joker").joker("j_jolly").build(),
        }
        def reroll_boss():
            game = shop()
            game.debug_add("v_directors_cut")
            i = next(i for i, c in enumerate(game.shop_vouchers) if c.key == "v_directors_cut")
            choose(game, A.RedeemVoucher, entity=i)
            choose(game, A.NextRound)
            game.apply_setup({"op": "force_boss", "key": "bl_hook"})
            return game

        def buy_and_use():
            for i in range(200):
                game = shop(f"BUY{i}")
                if context(game).type_mask[A.BuyAndUse]:
                    return game
            self.fail("No reproducible buy-and-use fixture")

        cases[A.RerollBoss] = reroll_boss
        cases[A.BuyAndUse] = buy_and_use
        self.assertEqual(set(cases), set(A))
        for t, setup in cases.items():
            with self.subTest(action=t.name):
                choose(setup(), t)

    def test_10_invalid_and_stale_decisions_rejected(self):
        env = FactoredEnvironment()
        s = env.reset(seed="STALE")
        action = s.actions.make_decision(A.SelectBlind)
        step = env.step(action)
        with self.assertRaises(ValueError):
            env.step(action)
        self.assertEqual(len(step.state.observation.arrays["hand"]), 8)
        self.assertFalse(step.state.actions.type_mask.flags.writeable)

    def test_11_free_move_limit_and_terminal_mask(self):
        env = FactoredEnvironment(max_free_moves=2, max_steps=4)
        s = env.reset(seed="CAP")
        s = env.step(s.actions.make_decision(A.SelectBlind)).state
        for _ in range(2):
            s = env.step(s.actions.make_decision(A.SortHandRank)).state
        self.assertFalse(s.actions.type_mask[A.SortHandRank])
        r = env.step(s.actions.make_decision(A.PlayHand, card_target=(0,)))
        self.assertTrue(r.truncated)
        self.assertFalse(r.state.actions.type_mask.any())
        with self.assertRaises(RuntimeError):
            env.step(s.actions.make_decision(A.PlayHand, card_target=(0,)))

    def test_12_random_agent_runs(self):
        env = FactoredEnvironment(max_steps=1000)
        rng = np.random.default_rng(2026)
        steps = 0
        for i in range(100):
            s = env.reset(seed=f"RANDOM_{i}")
            for _ in range(1000):
                d = random_decision(s.actions, rng)
                r = env.step(d)
                steps += 1
                self.assertIsNone(r.error)
                s = r.state
                if r.terminated or r.truncated:
                    self.assertFalse(r.truncated)
                    self.assertFalse(s.actions.type_mask.any())
                    break
            else:
                self.fail("Episode did not finish")
        print(f"\nRandom factored agent: 100 episodes, {steps} steps")

    def test_13_targeted_tarot_from_arcana_pack(self):
        game = pack()
        ctx = context(game)
        entity = next(i for i, c in enumerate(game.pack_cards) if c.key == "c_strength")
        spec = ctx.selection(A.PickPackCard, entity)
        self.assertEqual((spec.minimum, spec.maximum), (1, 2))
        self.assertEqual(len(list(all_subsets(spec))), 36)
        choose(game, A.PickPackCard, entity=entity, cards=(1, 7))

    def test_14_targeted_consumable_must_include_forced_card(self):
        game = GameBuilder(seed="FORCED_TAROT").boss("bl_final_bell").select_blind().consumable("c_strength").build()
        ctx = context(game)
        spec = ctx.selection(A.UseConsumable, 0)
        self.assertIsNotNone(spec.forced)
        self.assertTrue(all(spec.forced in c for c in all_subsets(spec)))
        choose(game, A.UseConsumable, entity=0, cards=(spec.forced,))


if __name__ == "__main__":
    unittest.main(verbosity=2)
