"""Phase 5: configurable, auditable rewards for the direct Balatro agent.

Only real transition events determine reward. No score previews, private RNG,
hand-crafted Joker rankings, or reward for accumulating dollars.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math
from typing import Protocol

from jackdaw.engine.actions import GamePhase
from jackdaw.env import ActionType, ShapedReward, Transition


REWARD_VERSION = "bounded-blind-progress-v1"
BASELINE_VERSION = "jackdaw-demo-shaped-v1"
ANTI_LOOP_VERSION = "bounded-progress-repeat-reorder-v1"
EFFICIENCY_VERSION = "bounded-progress-repeat-reorder-efficiency-v1"
ESCALATING_REPEAT_VERSION = "bounded-progress-repeat-reorder-efficiency-escalating-v1"
ANTE_WEIGHTED_VERSION = "bounded-progress-repeat-reorder-efficiency-escalating-ante-weighted-v1"
SCORE_RESERVE_VERSION = "bounded-progress-ante-weighted-score-reserve-v1"
REWARD_VERSIONS = {"progress": REWARD_VERSION, "jackdaw-demo": BASELINE_VERSION,
                   "progress-anti-loop": ANTI_LOOP_VERSION,
                   "progress-efficient": EFFICIENCY_VERSION,
                   "progress-efficient-escalating": ESCALATING_REPEAT_VERSION,
                   "progress-ante-weighted": ANTE_WEIGHTED_VERSION,
                   "progress-score-reserve": SCORE_RESERVE_VERSION}
REWARD_FORKS = {("progress", "progress-anti-loop"),
                ("progress-anti-loop", "progress-efficient"),
                ("progress-efficient", "progress-efficient-escalating"),
                ("progress-efficient-escalating", "progress-ante-weighted"),
                ("progress-ante-weighted", "progress-score-reserve")}


@dataclass(frozen=True)
class RewardConfig:
    """Initial experimental weights, not claimed to be optimal."""

    step_cost: float = 0.002
    score_progress: float = 0.20
    blind_clear: float = 0.50
    boss_clear: float = 0.50
    win: float = 5.0
    loss: float = 0.0

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{f.name} must be finite and nonnegative")


@dataclass(frozen=True)
class RewardBreakdown:
    action_cost: float = 0.0
    score_progress: float = 0.0
    blind_clear: float = 0.0
    boss_clear: float = 0.0
    win: float = 0.0
    loss: float = 0.0
    baseline: float = 0.0
    repeat_reorder: float = 0.0
    unused_hands: float = 0.0
    score_reserve: float = 0.0

    @property
    def total(self) -> float:
        return math.fsum(getattr(self, f.name) for f in fields(self))


class RewardEvaluator(Protocol):
    version: str

    def __call__(self, transition: Transition) -> RewardBreakdown: ...


def blind_progress_delta(t: Transition) -> float:
    """Positive increase of capped blind completion, measured on the old blind.

    The scoring target is taken before the action: Jackdaw clears the target
    when a blind ends. Overshooting the target cannot earn extra progress.
    A failed hand may still receive useful partial credit.
    """
    if t.action.action_type != ActionType.PlayHand or t.prev.phase != GamePhase.SELECTING_HAND:
        return 0.0
    target = t.prev.blind_chips
    if not math.isfinite(target) or target <= 0:
        return 0.0
    before, after = t.prev.chips, t.curr.chips
    if math.isnan(before) or math.isnan(after):
        return 0.0
    return max(0.0, min(1.0, max(0.0, after / target))
               - min(1.0, max(0.0, before / target)))


@dataclass(frozen=True)
class ProgressReward:
    """Dense progress with a strong, one-time win reward and small step cost."""

    config: RewardConfig = RewardConfig()
    version: str = REWARD_VERSION

    def __call__(self, t: Transition) -> RewardBreakdown:
        c = self.config
        return RewardBreakdown(
            action_cost=-c.step_cost,
            score_progress=c.score_progress * blind_progress_delta(t),
            blind_clear=c.blind_clear if t.blind_beaten else 0.0,
            boss_clear=c.boss_clear if t.boss_beaten else 0.0,
            win=c.win if t.run_won else 0.0,
            # A time limit is not a lost run. In endless mode, a previously
            # successful run is still a success even if it later ends.
            loss=-c.loss if t.terminated and t.curr.done and not t.curr.won else 0.0,
        )


@dataclass(frozen=True)
class AntiLoopReward(ProgressReward):
    """Same game objective; only charge repeated visible reorder states."""
    version: str = ANTI_LOOP_VERSION
    repeat_cost: float = 0.02

    def repeat_cost_for(self, repeat_count: int) -> float:
        """Additional cost of the current repeat within one reorder streak."""
        return self.repeat_cost if repeat_count > 0 else 0.0


@dataclass(frozen=True)
class EfficientPlayReward(AntiLoopReward):
    """Free discards; pay for remaining hands only on an actual blind clear."""
    version: str = EFFICIENCY_VERSION
    unused_hand_bonus: float = 0.03

    def __call__(self, t: Transition) -> RewardBreakdown:
        base = super().__call__(t)
        return replace(base,
            action_cost=0.0 if t.action.action_type == ActionType.Discard else base.action_cost,
            unused_hands=self.unused_hand_bonus * max(0, t.curr.hands_left) if t.blind_beaten else 0.0)


@dataclass(frozen=True)
class EscalatingRepeatReward(EfficientPlayReward):
    """Charge .02, .04, then .06 per repeated arrangement in a streak."""
    version: str = ESCALATING_REPEAT_VERSION

    def repeat_cost_for(self, repeat_count: int) -> float:
        return self.repeat_cost * min(3, max(0, repeat_count))


@dataclass(frozen=True)
class AnteWeightedProgressReward(EscalatingRepeatReward):
    """Redistribute progress reward toward late Antes (mean weight 1 for 1–8)."""
    version: str = ANTE_WEIGHTED_VERSION

    def __call__(self, t: Transition) -> RewardBreakdown:
        base = super().__call__(t)
        # Boss clears may already have advanced curr.ante. Score the Ante
        # being played, not the next one, and keep endless values bounded.
        weight = 0.5 + min(8, max(1, t.prev.ante)) / 9
        return replace(base, score_progress=base.score_progress * weight,
                       blind_clear=base.blind_clear * weight,
                       boss_clear=base.boss_clear * weight)


@dataclass(frozen=True)
class ScoreReserveReward(AnteWeightedProgressReward):
    """Small extra signal for actual first-hand scoring reserve.

    The wrapper supplies its existing per-blind PlayHand counter. No score
    estimate, rank, future target, simulator preview or Joker identity is used.
    Only a true first-hand clear is eligible, preventing extra-hand farming.
    """
    version: str = SCORE_RESERVE_VERSION
    reserve_cap: float = 0.06

    def __call__(self, t: Transition, *, hands_played_before: int | None = None) -> RewardBreakdown:
        base = super().__call__(t)
        if hands_played_before != 0 or not t.blind_beaten or t.action.action_type != ActionType.PlayHand:
            return base
        target = t.prev.blind_chips
        points = t.curr.chips - t.prev.chips
        if not math.isfinite(target) or target <= 0 or not math.isfinite(points) or points <= target:
            return base
        # 1x target -> zero; 2x -> .03; >=4x -> .06.
        margin = math.log2(points) - math.log2(target)
        return replace(base, score_reserve=self.reserve_cap * min(1., max(0., margin / 2.)))


class JackdawDemoReward:
    """Exactly the author's published PPO-demo shaping, for controlled ablations."""

    version = BASELINE_VERSION

    def __init__(self):
        self.shaped = ShapedReward(score_progress=0.1, blind_beaten=0.5, boss_beaten=0.3, loss=0)

    def __call__(self, t: Transition) -> RewardBreakdown:
        return RewardBreakdown(baseline=self.shaped(t))


def make_reward(profile: str, config: RewardConfig):
    if profile == "progress":
        return ProgressReward(config)
    if profile == "progress-anti-loop":
        return AntiLoopReward(config)
    if profile == "progress-efficient":
        return EfficientPlayReward(config)
    if profile == "progress-efficient-escalating":
        return EscalatingRepeatReward(config)
    if profile == "progress-ante-weighted":
        return AnteWeightedProgressReward(config)
    if profile == "progress-score-reserve":
        return ScoreReserveReward(config)
    if profile == "jackdaw-demo":
        return JackdawDemoReward()
    raise ValueError(f"Unknown reward profile: {profile}")
