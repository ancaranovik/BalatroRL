"""Our RL-facing wrapper around Jackdaw's direct factored environment.

The policy receives only encoded Player View and legal masks. Rewards are
computed from actual transitions. Internal engine transitions are not policy inputs.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import secrets

from jackdaw.env import ActionType, BalatroEnvironment, DirectAdapter, Transition
from jackdaw.env.action_space import FREE_ACTION_TYPES

from action_interface import ActionContext, Decision, build_action_context, terminal_context, INFORMATION_MODES
from public_action_mask import build_public_action_context
from observation_encoder import EncodedObservation, encode_observation, REORDER_CONTEXT_ZERO
from reward_function import AntiLoopReward, ProgressReward, RewardBreakdown, RewardEvaluator, ScoreReserveReward
from shop_replacement import ReplacementExploration, compound_pairs


@dataclass(frozen=True)
class DecisionState:
    observation: EncodedObservation
    actions: ActionContext
    replacement_exploration: ReplacementExploration | None = None
    shop_swap_pairs: tuple[tuple[int, int], ...] = ()
    committed_shop_buy: int | None = None


@dataclass(frozen=True)
class StepResult:
    state: DecisionState
    terminated: bool
    truncated: bool
    ante: int
    won: bool
    error: str | None
    reward: float
    reward_breakdown: RewardBreakdown
    episode_return: float
    blinds_beaten: int
    bosses_beaten: int
    repeated_reorder: bool = False
    hands_used_on_clear: int | None = None
    hands_left_on_clear: int | None = None


class ReorderHistory:
    """Track visible hand/Joker arrangements only within a free-move streak.

    A non-reorder action or episode reset clears the history. Discovering a new
    arrangement never incurs the extra penalty. No masks are changed.
    """
    def __init__(self):
        self.seen = set()
        self.visits = {}
        self.streak = self.repeats = 0
        self.last_repeat = False

    @staticmethod
    def key(observation):
        return tuple((a.shape, a.tobytes()) for a in
                     (observation.arrays["hand"], observation.arrays["jokers"]))

    def reset(self):
        self.seen.clear()
        self.visits.clear()
        self.streak = self.repeats = 0
        self.last_repeat = False

    def observe(self, action_type, before, after):
        if action_type not in FREE_ACTION_TYPES:
            self.reset()
            return False
        if not self.seen:
            initial = self.key(before)
            self.seen.add(initial)
            self.visits[initial] = 1
        key = self.key(after)
        repeated = key in self.seen
        self.seen.add(key)
        self.visits[key] = self.visits.get(key, 0) + 1
        self.streak += 1
        self.repeats += int(repeated)
        self.last_repeat = repeated
        return repeated

    def features(self, observation):
        if not self.streak:
            return REORDER_CONTEXT_ZERO
        return (self.streak / 10, len(self.seen) / 11, self.repeats / 10,
                (self.visits[self.key(observation)] - 1) / 10, float(self.last_repeat))


class FactoredEnvironment:
    def __init__(self, *, adapter_factory=DirectAdapter, back_keys=None, stakes=None,
                 max_steps=2000, max_free_moves=10, end_on_win=True,
                 reward_fn: RewardEvaluator | None = None, information_mode="legacy"):
        if information_mode not in INFORMATION_MODES:
            raise ValueError("Unknown information mode")
        if information_mode != "legacy":
            if (back_keys is not None and list(back_keys) != ["b_red"]) or (stakes is not None and list(stakes) != [1]):
                raise ValueError("Public-only modes currently cover Red Deck / White Stake only")
            back_keys, stakes = ["b_red"], [1]
        self.information_mode = information_mode
        self._max_free_moves = max_free_moves
        self._public_free_moves = 0
        self._env = BalatroEnvironment(adapter_factory, back_keys=back_keys, stakes=stakes,
                                       max_steps=max_steps, max_free_moves=max_free_moves,
                                       end_on_win=end_on_win, on_refusal="raise")
        self._state: DecisionState | None = None
        self._done = True
        self._view_key = None
        self._player_view = None
        self._game = None
        self.reward_fn = ProgressReward() if reward_fn is None else reward_fn
        self.reorder_history = ReorderHistory()
        self.episode_return = 0.0
        self.blinds_beaten = 0
        self.bosses_beaten = 0
        self.hands_played_in_blind = 0

    def _read(self, info, mask, *, done=False) -> DecisionState:
        game = info["game"]
        view = game.player_view(self._view_key)
        self._game = game
        self._player_view = view
        observation = encode_observation(view)
        if done:
            actions = terminal_context()
        elif self.information_mode == "public-v2":
            actions = build_public_action_context(view, free_moves=self._public_free_moves,
                                                  max_free_moves=self._max_free_moves)
        else:
            actions = build_action_context(game, view, mask, information_mode=self.information_mode)
        if not done and not actions.type_mask.any():
            raise RuntimeError("Nonterminal state has no legal action")
        return DecisionState(observation, actions)

    @property
    def player_view(self):
        """Latest visible snapshot for replay logging, never private game data."""
        if self._player_view is None:
            raise RuntimeError("Reset before reading the player view")
        return self._player_view

    def enable_scoring_trace(self):
        """Record scoring events for this episode; no effect on observations."""
        if self._game is None:
            raise RuntimeError("Reset before enabling scoring trace")
        self._game.record_scoring = True

    def reset(self, *, seed: str | int | None = None) -> DecisionState:
        self._public_free_moves = 0
        self._committed_shop_buy = None
        self._view_key = secrets.randbits(64)
        kwargs = {} if seed is None else {"seed": seed}
        _, mask, info = self._env.reset(**kwargs)
        self._state = self._read(info, mask)
        self._done = False
        self.reorder_history.reset()
        self.episode_return = 0.0
        self.blinds_beaten = 0
        self.bosses_beaten = 0
        self.hands_played_in_blind = 0
        return self._state

    def swap_policy_state(self, *, allow_start=True) -> DecisionState:
        if self.information_mode != "public-v2" or self._done:
            raise ValueError("Compound Joker swaps require an active public-v2 game")
        if self._committed_shop_buy is not None:
            return replace(self._state, committed_shop_buy=self._committed_shop_buy)
        if allow_start and self._env.episode_length + 2 <= self._env._max_steps:
            pairs = compound_pairs(self.player_view, self._state.actions)
            if pairs:
                return replace(self._state, shop_swap_pairs=pairs)
        return self._state

    def step(self, decision: Decision) -> StepResult:
        if self._done or self._state is None:
            raise RuntimeError("Reset before taking another action")
        action = self._state.actions.decode(decision)
        target = decision.shop_buy_target
        if self._committed_shop_buy is not None:
            if (decision.action_type != ActionType.BuyCard or decision.entity_target != self._committed_shop_buy
                    or target is not None):
                raise ValueError("Expected the committed Joker purchase")
        if target is not None:
            if (decision.action_type != ActionType.SellJoker
                    or (decision.entity_target, target) not in self.swap_policy_state().shop_swap_pairs):
                raise ValueError("Illegal compound Joker swap")
        _, terminated, truncated, mask, info = self._env.step(action)
        self._done = terminated or truncated
        error = info.get("not_ported") or info.get("vetoed") or info.get("refused")
        transition = Transition.from_step(action, terminated, truncated, info)
        # An engine/backend failure is not a legitimate game outcome. Trainers
        # must reject an errored transition, rather than learn from it.
        if error:
            breakdown = RewardBreakdown()
        elif isinstance(self.reward_fn, ScoreReserveReward):
            breakdown = self.reward_fn(transition, hands_played_before=self.hands_played_in_blind)
        else:
            breakdown = self.reward_fn(transition)
        if not error:
            self._public_free_moves = self._public_free_moves + 1 if decision.action_type in FREE_ACTION_TYPES else 0
        next_state = self._read(info, mask, done=self._done)
        repeated = False if error else self.reorder_history.observe(
            decision.action_type, self._state.observation, next_state.observation)
        if not error:
            next_state = replace(next_state, observation=replace(
                next_state.observation, reorder_context=self.reorder_history.features(next_state.observation)))
        if repeated and isinstance(self.reward_fn, AntiLoopReward):
            breakdown = replace(breakdown, repeat_reorder=-self.reward_fn.repeat_cost_for(
                self.reorder_history.repeats))
        reward = breakdown.total
        if not math.isfinite(reward):
            raise RuntimeError("Reward evaluator returned a non-finite value")
        if not error:
            self.blinds_beaten += int(transition.blind_beaten)
            self.bosses_beaten += int(transition.boss_beaten)
        hands_used = hands_left = None
        if not error:
            if decision.action_type == ActionType.SelectBlind:
                self.hands_played_in_blind = 0
            if decision.action_type == ActionType.PlayHand:
                self.hands_played_in_blind += 1
            if transition.blind_beaten:
                hands_used = self.hands_played_in_blind
                hands_left = max(0, transition.curr.hands_left)
                self.hands_played_in_blind = 0
        self.episode_return += reward
        self._state = next_state
        self._committed_shop_buy = None
        if target is not None and not error:
            if self._done or self.player_view["phase"] != "shop":
                raise RuntimeError("The planned Joker purchase lost its shop")
            next_state.actions.make_decision(ActionType.BuyCard, entity_target=target)
            self._committed_shop_buy = target
        return StepResult(state=self._state, terminated=terminated, truncated=truncated,
                          ante=self._env.episode_ante, won=self._env.episode_won, error=error,
                          reward=reward, reward_breakdown=breakdown, episode_return=self.episode_return,
                          blinds_beaten=self.blinds_beaten, bosses_beaten=self.bosses_beaten,
                          repeated_reorder=repeated, hands_used_on_clear=hands_used,
                          hands_left_on_clear=hands_left)
