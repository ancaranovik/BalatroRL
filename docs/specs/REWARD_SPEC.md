# Reward contract — bounded-blind-progress-v1

## Objective

Teach the agent to clear blinds and ultimately win a run. Use the actual transition produced by Jackdaw, not a preview, hidden information, a hand-type preference, a fixed Joker ranking, or the immediate change in money. This is an initial experimental reward, not an assertion that it is optimal.

## Default reward

For a completed environment action:

| Component | Default | Condition |
|---|---:|---|
| Action cost | -0.002 | Each actual game action, not the actor's internal pointer tokens |
| Score progress | up to +0.20 per blind | Increase in capped blind completion when playing a hand |
| Blind clear | +0.50 | Clear any blind, including a boss |
| Boss clear | +0.50 extra | Clear a boss blind |
| Run win | +5.00 | First successful finish of the run |
| Run loss | 0.00 | Optional configurable loss penalty, disabled initially |

Let B be the old blind target, C the cumulative score before the play and C' the score after it. Define progress p(C) = clip(C / B, 0, 1) for a finite positive target. For PlayHand, add 0.20 × max(0, p(C') − p(C)). Other actions get no score-progress credit. Use the old target because the engine resets `blind_chips` upon clearing the blind. For overflow or invalid targets, the score-progress term is zero. Every score-progress reward is bounded. Ordinary scores accumulate monotonically during a blind, so the total is at most 0.20.

Example for target 300:

| Action | Cumulative chips | Reward |
|---|---:|---:|
| Play for 120 | 120 | +0.078 |
| Play for 100 | 220 | +0.064667 |
| Play for 500 (clear) | 720 | +0.551333 |
| Cash out | — | -0.002 |

The overkill receives no additional score-progress bonus. The agent is still free to score over the target if useful to other game effects. Under a saved round such as Mr. Bones, the blind-clear reward is awarded because the game advances; partial scoring is not falsely treated as full progress.

The step cost is small so that necessary discards, shop purchases and rearrangement remain worthwhile if they improve future returns. SkipBlind receives no blind-clear bonus. This deliberately favors earning blind clears relative to skipping, but a good skip can still pay through future rewards. No positive reward is assigned merely to owning money, buying items or preserving discards. A loss penalty is initially zero to avoid incentivizing postponement of death. A timeout is not a game loss; retain the distinction between `terminated` and `truncated` for PPO bootstrapping. A backend error must never be added to training data.

## Ablation profile

`JackdawDemoReward()` preserves the author's actual demo shaping: `ShapedReward(score_progress=0.1, blind_beaten=0.5, boss_beaten=0.3, loss=0)`. The remaining original weights are unchanged. It is an exact comparator for the reward design, while the complete original SB3 baseline can be reproduced separately. Use the identical actor, environment, seeds and training budgets to isolate reward effects. Compare blinds cleared, mean ante, and run win rate; do not compare the numerical return directly across different reward profiles.

## Optional anti-loop reward

`--reward progress-anti-loop` selects the independently versioned
`bounded-progress-repeat-reorder-v1` profile. All ordinary progress rewards,
action costs and legal masks are unchanged. Only a free reorder action
(hand/Joker swap or hand sort) that returns to an already observed arrangement
of both visible hand and Jokers within the current consecutive free-action
streak receives an extra -0.02. A new arrangement still costs only -0.002.
A non-reorder action or episode reset clears the history. This does not block
actions, force greedy scoring, reward preferred builds, or penalize exploring
new arrangements. Visually indistinguishable arrangements are treated as
equivalent; the history is environment-side, not an additional policy input.
This is experimental reward shaping, not a guarantee of optimal exploration.

All profiles report repeated-reorder counts and rates in new training logs
and evaluations. Evaluation always uses the original progress reward and
unchanged legality masks so gameplay outcomes can be compared directly.
The original 10-consecutive-free-move cap and 2,000-action episode cap remain.

## Optional efficient-play reward

`--reward progress-efficient` selects
`bounded-progress-repeat-reorder-efficiency-v1`. It inherits all of the
anti-loop profile except:

- A real Discard has zero action cost (no positive discard reward).
- A blind-clear transition adds `0.03 * max(0, t.curr.hands_left)` where the
  simulator reports Hands remaining **after** the clearing hand. The bonus
  is awarded once, not again during CashOut. A partial score, loss or
  timeout without a clear does not receive it.

The game itself still limits discards and rewards unused Hands in its economy
as normal. No bonus for unused discards, no changes to legal actions, and no
change to gamma, entropy, observations or score estimator. With four starting
Hands, a one-Hand clear receives +0.09 additional reward; a four-Hand clear
receives zero. The discount factor still favors promptly earning an otherwise
identical positive return. This is an experimental incentive, not a guarantee
of better play; early clears can be suboptimal for scaling or economy Jokers.

Training metrics now report discard/play action counts, number of clears,
one-Hand clears and mean Hands used/remaining on cleared blinds. Evaluation
reports those clear metrics alongside its action counts and repeat rate,
using the original progress reward for all models. Assess both efficient
clears and longer-term run performance.

## B3.3.1: escalating repeat-reorder reward

`--reward progress-efficient-escalating` selects
`bounded-progress-repeat-reorder-efficiency-escalating-v1`. It inherits the
entire efficient-play profile and changes only the extra repeat penalty. Let
`r` count repeat events within the current consecutive reorder streak, including
the current event. A repeated arrangement receives `-0.02 * min(r, 3)` in
addition to the ordinary action cost. The first, second and subsequent repeats
therefore cost -0.02, -0.04 and -0.06 respectively. New arrangements receive no
extra penalty and do not reset the counter; any non-reorder action or episode
reset clears it. No changes to legal masks, game rules, network inputs, scoring,
other reward weights or exploration. Existing reward profiles and checkpoint
versions remain valid.

Fork from `progress-efficient` into a new run directory. All model weights,
optimizer state, training mask, learning rate and other PPO settings are
inherited. Evaluate both repeat rate and gameplay outcomes; numerical return is
not directly comparable across the reward change.

## B3.4: Ante-weighted progress reward

`--reward progress-ante-weighted` selects
`bounded-progress-repeat-reorder-efficiency-escalating-ante-weighted-v1`.
It inherits B3.3.1 and scales only score progress, blind clear and boss clear
by `w(a) = 0.5 + a/9`, where `a` is the pre-transition Ante clamped to 1–8.
The eight weights average exactly 1, so a full 24-blind clear with identical
unweighted progress at each Ante has unchanged total progress reward. The
win bonus, loss penalty, unused-hand bonus, ordinary action cost, free discard
and escalating repeat penalty remain unchanged. Boss transitions use the Ante
being cleared, not the new Ante. No other policy inputs, actions, game rules
or strategy-specific rewards change. Fork only from `progress-efficient-escalating`.
As with other reward ablations, compare held-out win rates and real game progress,
not raw shaped return across profiles.

## Scaling experiment: first-hand score reserve

`--reward progress-score-reserve` inherits `progress-ante-weighted` and adds
only one bounded outcome bonus on a real first-PlayHand blind clear. Let
`H=curr.chips-prev.chips` be actual points of that hand and `B=prev.blind_chips`.
If the wrapper's existing per-blind PlayHand count before the action is zero,
the action clears the blind, and `H>B>0` are finite, add
`0.06 * clamp(log2(H/B)/2, 0, 1)`. At 1x target add 0; 2x add .03; 4x or
above add .06. No bonus on partial progress, later clearing hands, non-play
actions, CashOut, a saved but insufficient-score blind, or invalid transitions.
The bonus cannot be accumulated by extra hands. All original reward terms,
action masks, observation, exploration, network, and starts remain unchanged.
The rule applies to actual score, not visible estimates/preview or Joker
ranking. It deliberately favors early scoring headroom, a hypothesis rather
than proven improvement in scaling. Retain the source and matched control;
compare actual per-Ante score ratios and held-out wins, not shaped return.

## Environment interface

```python
from factored_environment import FactoredEnvironment
from reward_function import ProgressReward, RewardConfig, JackdawDemoReward
from jackdaw.env import ActionType

env = FactoredEnvironment(reward_fn=ProgressReward())
s = env.reset(seed="DEMO")
result = env.step(s.actions.make_decision(ActionType.SelectBlind))
print(result.reward, result.reward_breakdown, result.episode_return)
```

Every `StepResult` contains the scalar `reward`, immutable `reward_breakdown`, `episode_return`, `blinds_beaten`, `bosses_beaten`, `terminated`, `truncated`, and an error flag/message. On reset, episode metrics reset to zero. A refused action raises, and other engine failures are marked `error` with no reward. `DecisionState` is unchanged; neural-network input contains no reward or private transition. The evaluator receives the just-executed transition and should remain stateless; standard profiles are stateless. Optional custom coefficients are passed using `ProgressReward(RewardConfig(...))`. Save reward version and weights in all training checkpoints/configs.

Phase 6 will collect these scalar rewards in the rollout buffer, compute GAE, and optimize the actor and critic. None of the reward unit tests establishes that the chosen coefficients produce a winning policy.
