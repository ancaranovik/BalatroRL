"""On-policy PPO for our variable-length, autoregressive factored actor.

Rollouts keep exact old observations, masks and complete decisions. No SB3 or
500-slot action tables. CPU-first: several independent games, batched model
forwards, then shuffled minibatches of recorded actions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from collections import Counter
from importlib.metadata import version
import math
from pathlib import Path
import random
from typing import Sequence

import numpy as np
import torch
from torch import Tensor
from jackdaw.env import ActionType
from jackdaw.env.action_space import FREE_ACTION_TYPES

from actor_critic import ACTOR_MODULES, FactoredActorCritic, ModelConfig, MODEL_VERSION, public_phase
from action_interface import ACTION_INTERFACE_VERSION, INFORMATION_MODES, INFORMATION_CONTRACTS, Decision
from factored_environment import DecisionState, FactoredEnvironment
from observation_encoder import ENCODER_VERSION, CENTERS, EncodedObservation
from reward_function import RewardConfig, REWARD_VERSIONS, REWARD_FORKS, make_reward
from replay_recording import EpisodeReplay, CompactEpisode, TopReplayArchive
from counterfactual_learning import ShopSampler, CounterfactualBatch, preference_loss, SAMPLING_MODES
from shop_replacement import ReplacementExploration, ReplacementTracker, replacement_report


TRAINER_VERSION = "factored-ppo-v1"
VERSIONS = {"trainer": TRAINER_VERSION, "model": MODEL_VERSION, "observation": ENCODER_VERSION,
            "action": ACTION_INTERFACE_VERSION, "jackdaw": version("jackdaw")}


def model_versions(config: ModelConfig):
    versions = {**VERSIONS, "model": config.version}
    if config.joker_rules:
        if config.joker_rule_mode == "v1":
            from joker_rules import facts_fingerprint
            versions["joker_rule_facts"] = facts_fingerprint()
        else:
            from joker_rules_v2 import fingerprint
            versions["joker_rule_facts"] = fingerprint(config.joker_rule_mode)
    return versions


@dataclass(frozen=True)
class PPOConfig:
    num_envs: int = 8
    rollout_steps: int = 128  # per environment
    minibatch_size: int = 64
    epochs: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    type_exploration: float = 0.0  # uniform mixture on legal action types, training only
    outside_shop_exploration: float | None = None  # None retains historical uniform floor
    shop_type_temperature: float = 1.0  # B3.7: pre-mixture type softmax in Shop only
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    seed: int = 0
    deck: str = "b_red"
    stake: int = 1
    max_steps: int = 2000
    reward_profile: str = "progress"
    reward_config: RewardConfig = field(default_factory=RewardConfig)
    investment_only: bool = False  # restrict updates to investment, optionally critic
    unfreeze_critic: bool = False  # B3.1-R2: also train the existing critic head
    separate_grad_clip: bool = False  # B3.1-R2-C: independent investment/critic caps
    counterfactual_coef: float = 0.0  # B3.15: training-only shop preference loss
    counterfactual_sampling: str = "uniform"  # B3.16: balanced types and Ante strata
    information_mode: str = "legacy"
    track_policy_phases: bool = False
    horizon_coef: float = 0.0
    semi_markov_shop_credit: bool = False
    track_shop_replacement: bool = False
    replacement_sell_epsilon: float = 0.0
    replacement_buy_epsilon: float = 0.0

    def __post_init__(self):
        if self.information_mode not in INFORMATION_MODES:
            raise ValueError("Unknown information mode")
        if not all(0 <= rate < 1 for rate in (self.replacement_sell_epsilon, self.replacement_buy_epsilon)):
            raise ValueError("Replacement exploration probabilities must be in [0, 1)")
        if (self.replacement_sell_epsilon or self.replacement_buy_epsilon) and (
                not self.track_shop_replacement or self.information_mode != "public-v2"):
            raise ValueError("Replacement exploration requires public-v2 and replacement tracking")
        if self.information_mode != "legacy" and (self.counterfactual_coef != 0 or self.deck != "b_red" or self.stake != 1):
            raise ValueError("Public modes are restricted to Red Deck / White Stake and no private counterfactual loss")
        if self.counterfactual_sampling not in SAMPLING_MODES:
            raise ValueError("Unknown counterfactual sampling mode")
        if self.separate_grad_clip and self.investment_only and not self.unfreeze_critic:
            raise ValueError("Separate gradient clipping requires multiple trainable groups")
        if self.unfreeze_critic and not self.investment_only:
            raise ValueError("Selective critic unfreeze requires investment-only training")
        for key in ("num_envs", "rollout_steps", "minibatch_size", "epochs", "max_steps"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive")
        for key in ("gamma", "gae_lambda"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in [0, 1]")
        if not 0 <= self.type_exploration < 1:
            raise ValueError("type_exploration must be in [0, 1)")
        if self.outside_shop_exploration is not None and not 0 <= self.outside_shop_exploration <= self.type_exploration:
            raise ValueError("outside_shop_exploration must be between zero and the Shop floor")
        if not math.isfinite(self.shop_type_temperature) or self.shop_type_temperature <= 0:
            raise ValueError("shop_type_temperature must be finite and positive")
        for key in ("learning_rate", "clip_range", "max_grad_norm"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.clip_range >= 1:
            raise ValueError("clip_range must be below 1")
        for key in ("value_coef", "entropy_coef", "counterfactual_coef", "horizon_coef"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if self.target_kl is not None and (not math.isfinite(self.target_kl) or self.target_kl <= 0):
            raise ValueError("target_kl must be positive or None")
        if self.reward_profile not in REWARD_VERSIONS:
            raise ValueError("Unknown reward profile")
        if not 1 <= self.stake <= 8:
            raise ValueError("stake must be 1–8")


def compute_gae(rewards: np.ndarray, values: np.ndarray, next_values: np.ndarray,
                terminated: np.ndarray, truncated: np.ndarray, gamma: float,
                gae_lambda: float) -> tuple[np.ndarray, np.ndarray]:
    """Time-major [T,N] GAE. Bootstrap timeouts, never bridge a reset.

    True termination: zero bootstrap. Truncation: bootstrap from the final
    observation, but stop the GAE recursion before the subsequent new run.
    """
    shape = rewards.shape
    if len(shape) != 2 or not shape[0] or any(x.shape != shape for x in (values, next_values, terminated, truncated)):
        raise ValueError("GAE requires matching nonempty [time, environment] arrays")
    rewards, values, next_values = (np.asarray(a, dtype=np.float32) for a in (rewards, values, next_values))
    terminated, truncated = np.asarray(terminated, bool), np.asarray(truncated, bool)
    advantages = np.zeros(shape, dtype=np.float32)
    tail = np.zeros(shape[1], dtype=np.float32)
    for t in range(shape[0] - 1, -1, -1):
        delta = rewards[t] + gamma * np.where(terminated[t], 0, next_values[t]) - values[t]
        tail = delta + gamma * gae_lambda * np.where(terminated[t] | truncated[t], 0, tail)
        advantages[t] = tail
    returns = advantages + values
    if not np.isfinite(returns).all() or not np.isfinite(advantages).all():
        raise RuntimeError("Non-finite GAE")
    return advantages, returns


def compute_shop_gae(rewards, values, next_values, terminated, truncated, shop, gamma, gae_lambda):
    """Use elapsed-step GAE between Shop decisions, and ordinary GAE on Blind rows."""
    advantages, returns = compute_gae(rewards, values, next_values, terminated, truncated, gamma, gae_lambda)
    if shop.shape != rewards.shape:
        raise ValueError("Shop routing must match the time-major rollout")
    counts = dict(next_shop=0, termination=0, timeout=0, rollout_boundary=0, elapsed_steps_sum=0)
    for env in range(rewards.shape[1]):
        for t in range(rewards.shape[0] - 1, -1, -1):
            if terminated[t, env] or truncated[t, env] or t == rewards.shape[0] - 1:
                # Bootstrap the actual next observation at a timeout/cutoff,
                # without carrying advantages through an episode reset.
                elapsed, accumulated, next_advantage = 0, 0.0, 0.0
                if terminated[t, env]:
                    next_value, boundary = 0.0, "termination"
                else:
                    next_value = float(next_values[t, env])
                    boundary = "timeout" if truncated[t, env] else "rollout_boundary"
            accumulated = float(rewards[t, env]) + gamma * accumulated
            elapsed += 1
            if shop[t, env]:
                value = float(values[t, env])
                delta = accumulated + gamma ** elapsed * next_value - value
                advantage = delta + (gamma * gae_lambda) ** elapsed * next_advantage
                advantages[t, env], returns[t, env] = advantage, advantage + value
                counts[boundary] += 1
                counts["elapsed_steps_sum"] += elapsed
                # The preceding Shop interval ends before this action.
                elapsed, accumulated = 0, 0.0
                next_value, next_advantage, boundary = value, advantage, "next_shop"
    if not np.isfinite(advantages).all() or not np.isfinite(returns).all():
        raise RuntimeError("Non-finite Shop GAE")
    return advantages, returns, counts


@dataclass(frozen=True)
class EpisodeSummary:
    reward: float
    ante: int
    blinds: int
    bosses: int
    won: bool
    truncated: bool
    length: int


@dataclass(frozen=True)
class Rollout:
    states: tuple[DecisionState, ...]
    decisions: tuple[Decision, ...]
    old_log_probs: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    next_values: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray
    episodes: tuple[EpisodeSummary, ...]
    repeated_reorders: int = 0
    cleared_hands: tuple[int, ...] = ()
    remaining_hands: tuple[int, ...] = ()
    shop_sell_opportunities: int = 0
    shop_sell_actions: int = 0
    full_shop_sell_actions: int = 0
    full_shop_sell_base_probs: tuple[float, ...] = ()
    full_shop_sell_behavior_probs: tuple[float, ...] = ()
    economy_metrics: dict = field(default_factory=dict)
    counterfactual_batches: tuple[CounterfactualBatch, ...] = ()
    horizon_games: tuple[tuple[tuple[EncodedObservation, int], ...], ...] = ()

    @property
    def size(self) -> int:
        return len(self.decisions)


class RolloutCollector:
    def __init__(self, config: PPOConfig, *, next_episode: int = 0, model_config=ModelConfig()):
        self.config = config
        self.replay_versions = model_versions(model_config)
        self.next_episode = next_episode
        def make_env():
            reward = make_reward(config.reward_profile, config.reward_config)
            return FactoredEnvironment(back_keys=[config.deck], stakes=[config.stake], max_steps=config.max_steps, reward_fn=reward, information_mode=config.information_mode)
        self.envs = [make_env() for _ in range(config.num_envs)]
        self.lengths = [0] * config.num_envs
        self.episode_seeds = [""] * config.num_envs
        self.episode_indices = [0] * config.num_envs
        self.horizon_pending = [[] for _ in self.envs]
        self.replacement_trackers = [ReplacementTracker() for _ in self.envs] if config.track_shop_replacement else []
        self.replays = [None] * config.num_envs
        self.compact_replays = [None] * config.num_envs
        self.top_archive = None
        self.top_replay_count = 0
        self.replay_directory = None
        self.replay_every = 0
        self.replay_count = 0
        self.states = [self._reset(i) for i in range(config.num_envs)]

    def configure_replays(self, directory, every, *, agent="training", top_k=0):
        if every < 0 or top_k < 0:
            raise ValueError("Replay interval and top count must be nonnegative")
        if any(self.lengths):
            raise RuntimeError("Configure replays before collection")
        self.replay_directory = Path(directory)
        self.replay_every = every
        self.replay_agent = agent
        self.top_archive = TopReplayArchive(directory,top_k) if top_k else None
        for i,state in enumerate(self.states):
            self._start_replay(i,state)

    def _start_replay(self, i, state):
        self.replays[i] = None
        self.compact_replays[i] = None
        c = self.config
        metadata={"versions":self.replay_versions,"deck":c.deck,"stake":c.stake,"max_steps":c.max_steps,
                  "reward_profile":c.reward_profile,"reward_config":asdict(c.reward_config),"information_mode":c.information_mode,
                  "type_exploration":c.type_exploration,"outside_shop_exploration":c.outside_shop_exploration,
                  "shop_type_temperature":c.shop_type_temperature,
                  "gamma":c.gamma,"gae_lambda":c.gae_lambda,"investment_only":c.investment_only,
                  "unfreeze_critic":c.unfreeze_critic,"separate_grad_clip":c.separate_grad_clip}
        if self.top_archive is not None:
            self.compact_replays[i] = CompactEpisode(seed=self.episode_seeds[i],state=state,
                                                    metadata={**metadata,"mode":"training-top"})
        if self.replay_every and self.episode_indices[i] % self.replay_every == 0:
            self.replays[i] = EpisodeReplay(self.replay_directory,seed=self.episode_seeds[i],
                agent=self.replay_agent,env=self.envs[i],state=state,
                metadata={**metadata,"mode":"training-sampled"})

    def _reset(self, i: int) -> DecisionState:
        # Unique, reproducible seed sequence shared across all envs. Never reuse
        # the unfinished env's seed after resuming an update-boundary checkpoint.
        seed = f"TRAIN_{self.config.seed}_{self.next_episode}"
        self.episode_indices[i] = self.next_episode
        self.episode_seeds[i] = seed
        self.next_episode += 1
        self.lengths[i] = 0
        state = self.envs[i].reset(seed=seed)
        self._start_replay(i,state)
        return state

    @torch.no_grad()
    def collect(self, model: FactoredActorCritic, steps: int | None = None, *, policy_step=None) -> Rollout:
        count = self.config.rollout_steps if steps is None else steps
        if count < 1:
            raise ValueError("Rollout must contain at least one step")
        n = len(self.envs)
        shape = (count, n)
        values, rewards, logp, next_values = (np.zeros(shape, dtype=np.float32) for _ in range(4))
        terminated, truncated = (np.zeros(shape, dtype=bool) for _ in range(2))
        states, decisions, completed = [], [], []
        repeated_reorders = 0
        cleared_hands, remaining_hands = [], []
        shop_sell_opportunities = shop_sell_actions = full_shop_sell_actions = 0
        full_shop_sell_base_probs, full_shop_sell_behavior_probs = [], []
        purchase_counts, economy_counts = Counter(), Counter()
        exploration_by_phase = {}
        replacement_counts, replacement_pairs = Counter(), Counter()
        swap_by_ante = {}
        horizon_games = []
        horizon_truncated_rows = 0
        reserve_by_ante = {}
        rich_exit_probs, rich_reroll_probs, rich_buy_probs, loss_dollars = [], [], [], []
        cf_sampler = ShopSampler(self.config.seed, policy_step,self.config.counterfactual_sampling) if self.config.counterfactual_coef else None
        model.eval()
        for t in range(count):
            policy_states = self.states
            if model.config.shop_swap:
                # Reserve both primitive steps in one update so that Shop GAE
                # can skip the forced purchase as a decision boundary.
                policy_states = [env.swap_policy_state(allow_start=t + 1 < count) for env in self.envs]
            if self.replacement_trackers:
                replacement_options = [tracker.options(env.player_view, state.actions)
                                       for tracker, env, state in zip(self.replacement_trackers, self.envs, self.states, strict=True)]
                policy_states = list(policy_states)
                for i, options in enumerate(replacement_options):
                    if options is not None:
                        probability = (self.config.replacement_sell_epsilon if options.action == ActionType.SellJoker
                                       else self.config.replacement_buy_epsilon)
                        if probability:
                            policy_states[i] = replace(self.states[i], replacement_exploration=ReplacementExploration(options, probability))
            out = model.act(policy_states, type_exploration=self.config.type_exploration,
                            outside_shop_exploration=self.config.outside_shop_exploration,
                            shop_type_temperature=self.config.shop_type_temperature)
            states.extend(policy_states)
            decisions.extend(out.decisions)
            values[t] = out.values.detach().cpu().numpy()
            logp[t] = out.log_probs.detach().cpu().numpy()
            if t:
                continuing = ~(terminated[t-1] | truncated[t-1])
                next_values[t-1, continuing] = values[t, continuing]
            bootstrap_indices, bootstrap_obs = [], []
            for i, (env, decision) in enumerate(zip(self.envs, out.decisions, strict=True)):
                view = env.player_view
                policy_state = policy_states[i]
                if policy_state.shop_swap_pairs or policy_state.committed_shop_buy is not None:
                    row = swap_by_ante.setdefault(str(view["game"]["ante"]), Counter())
                    row["opportunities"] += int(bool(policy_state.shop_swap_pairs))
                    row["chosen"] += int(decision.shop_buy_target is not None)
                    row["completed"] += int(policy_state.committed_shop_buy is not None)
                if self.replacement_trackers:
                    options = replacement_options[i]
                    self.replacement_trackers[i].record(view, decision, options,
                                                        replacement_counts, replacement_pairs)
                    if options is not None:
                        prefix = "eligible_sale" if options.action == ActionType.SellJoker else "followup_buy"
                        replacement_counts[prefix + "_base_type_mass_sum"] += float(out.base_type_probs[i, int(options.action)])
                        replacement_counts[prefix + "_behavior_type_mass_sum"] += float(out.type_probs[i, int(options.action)])
                sell = ActionType.SellJoker
                action = decision.action_type
                if self.config.track_policy_phases:
                    row = exploration_by_phase.setdefault(view["phase"], Counter())
                    base, behavior = out.base_type_probs[i], out.type_probs[i]
                    row["samples"] += 1
                    row["non_base_greedy_types"] += int(int(action) != int(base.argmax()))
                    row["type_total_variation_sum"] += float(0.5 * (base - behavior).abs().sum())
                    row["behavior_path_entropy_sum"] += float(out.path_entropies[i])
                if view["phase"] == "shop":
                    if self.config.horizon_coef and action not in FREE_ACTION_TYPES:
                        self.horizon_pending[i].append((self.states[i].observation, env.blinds_beaten))
                    if cf_sampler is not None:
                        cf_sampler.observe(env, decision)
                    game = view["game"]
                    rich = game["dollars"] > game["interest_cap"]
                    mask = self.states[i].actions.type_mask
                    if rich:
                        economy_counts["rich_shop_decisions"] += 1
                        if mask[int(ActionType.NextRound)]:
                            rich_exit_probs.append(float(out.base_type_probs[i, int(ActionType.NextRound)]))
                        if mask[int(ActionType.Reroll)]:
                            rich_reroll_probs.append(float(out.base_type_probs[i, int(ActionType.Reroll)]))
                        if mask[int(ActionType.BuyCard)] or mask[int(ActionType.BuyAndUse)]:
                            rich_buy_probs.append(float(out.base_type_probs[i, int(ActionType.BuyCard)] + out.base_type_probs[i, int(ActionType.BuyAndUse)]))
                    if action == ActionType.NextRound:
                        economy_counts["shop_exits"] += 1
                        economy_counts["rich_shop_exits"] += int(rich)
                    if action in (ActionType.BuyCard, ActionType.BuyAndUse, ActionType.OpenBooster, ActionType.RedeemVoucher):
                        area = {ActionType.BuyCard:"jokers",ActionType.BuyAndUse:"jokers",ActionType.OpenBooster:"boosters",ActionType.RedeemVoucher:"vouchers"}[action]
                        key = view["shop"][area][decision.entity_target].get("key")
                        purchase_counts[CENTERS.get(key, {}).get("set", "Other")] += 1
                if view["phase"] == "shop" and self.states[i].actions.type_mask[int(sell)]:
                    chosen = int(decision.action_type == sell)
                    shop_sell_opportunities += 1
                    shop_sell_actions += chosen
                    if len(view["jokers"]) >= view["game"]["joker_slots"]:
                        full_shop_sell_actions += chosen
                        full_shop_sell_base_probs.append(float(out.base_type_probs[i, int(sell)]))
                        full_shop_sell_behavior_probs.append(float(out.type_probs[i, int(sell)]))
                result = env.step(decision)
                if result.error:
                    raise RuntimeError(f"Engine failure in rollout env {i}: {result.error}")
                if self.replacement_trackers:
                    self.replacement_trackers[i].observe_result(result, replacement_counts)
                economy_counts["score_reserve_reward_total"] += result.reward_breakdown.score_reserve
                economy_counts["score_reserve_reward_events"] += int(result.reward_breakdown.score_reserve > 0)
                if result.hands_used_on_clear == 1 and view.get("blind"):
                    target = float(view["blind"]["chips"])
                    score = float((env.player_view.get("last_score") or {}).get("total", 0))
                    if math.isfinite(target) and target > 0 and math.isfinite(score) and score >= 0:
                        key = str(view["game"]["ante"])
                        row = reserve_by_ante.setdefault(key, {"first_hand_clears":0,"overkill_clears":0,"capped_log2_margin_sum":0.0})
                        row["first_hand_clears"] += 1
                        row["overkill_clears"] += int(score > target)
                        if score > target:
                            row["capped_log2_margin_sum"] += min(2., math.log2(score)-math.log2(target))
                rewards[t, i] = result.reward
                repeated_reorders += int(result.repeated_reorder)
                if result.hands_used_on_clear is not None:
                    cleared_hands.append(result.hands_used_on_clear)
                    remaining_hands.append(result.hands_left_on_clear)
                terminated[t, i], truncated[t, i] = result.terminated, result.truncated
                self.lengths[i] += 1
                done = result.terminated or result.truncated
                recorder = self.replays[i]
                compact = self.compact_replays[i]
                sampled_path = None
                if compact is not None:
                    compact.record(env,decision,result,log_probability=float(logp[t,i]),
                                   value=float(values[t,i]),path_entropy=float(out.path_entropies[i]),
                                   policy_step=policy_step)
                if recorder is not None:
                    recorder.record(self.states[i],decision,result,log_probability=float(logp[t,i]),
                                    value=float(values[t,i]),path_entropy=float(out.path_entropies[i]),
                                    policy_step=policy_step)
                    if done:
                        sampled_path = recorder.finish()
                        self.replay_count += 1
                if done and compact is not None:
                    if self.top_archive.consider(compact.summary(result),
                            lambda: sampled_path or compact.expand(self.replay_directory,
                                                                  self.replay_agent+"-top",result)):
                        self.top_replay_count += 1
                if not result.terminated and (result.truncated or t == count - 1):
                    # On a timeout, use the terminal observation BEFORE reset.
                    bootstrap_indices.append(i)
                    bootstrap_obs.append(result.state.observation)
                if done:
                    pending = self.horizon_pending[i]
                    if pending:
                        if result.terminated:
                            horizon_games.append(tuple((obs, result.blinds_beaten - before) for obs, before in pending))
                        else:
                            horizon_truncated_rows += len(pending)
                        pending.clear()
                    if result.terminated and not result.won:
                        game = env.player_view["game"]
                        loss_dollars.append(game["dollars"])
                        economy_counts["loss_above_interest_cap"] += int(game["dollars"] > game["interest_cap"])
                        economy_counts["loss_with_50plus"] += int(game["dollars"] >= 50)
                    completed.append(EpisodeSummary(result.episode_return, result.ante, result.blinds_beaten,
                        result.bosses_beaten, result.won, result.truncated and not result.terminated, self.lengths[i]))
                    self.states[i] = self._reset(i)
                else:
                    self.states[i] = result.state
            if bootstrap_indices:
                next_values[t, bootstrap_indices] = model.predict_values(bootstrap_obs).cpu().numpy()
        gae_inputs = (rewards, values, next_values, terminated, truncated)
        shop_credit_counts = None
        if self.config.semi_markov_shop_credit:
            shop = np.asarray(model.branch_ids([state.observation for state in states]), dtype=bool).reshape(shape)
            if model.config.shop_swap:
                shop &= np.asarray([s.committed_shop_buy is None for s in states], dtype=bool).reshape(shape)
            adv, returns, shop_credit_counts = compute_shop_gae(
                *gae_inputs, shop, self.config.gamma, self.config.gae_lambda)
        else:
            adv, returns = compute_gae(*gae_inputs, self.config.gamma, self.config.gae_lambda)
        if not np.isfinite(logp).all():
            raise RuntimeError("Non-finite rollout log probabilities")
        def mean_or_none(xs):
            return float(np.mean(xs)) if xs else None
        economy_metrics = {k:economy_counts[k] for k in ("rich_shop_decisions","shop_exits","rich_shop_exits","loss_above_interest_cap","loss_with_50plus")}
        economy_metrics.update(shop_purchase_counts=dict(purchase_counts), loss_count=len(loss_dollars),
                               score_reserve_reward_total=economy_counts["score_reserve_reward_total"],
                               score_reserve_reward_events=economy_counts["score_reserve_reward_events"],
                               first_hand_reserve_by_ante=reserve_by_ante,
                               mean_loss_dollars=mean_or_none(loss_dollars),
                               rich_shop_exit_base_probability=mean_or_none(rich_exit_probs),
                               rich_shop_reroll_base_probability=mean_or_none(rich_reroll_probs),
                               rich_shop_buy_base_probability=mean_or_none(rich_buy_probs),
                               rich_shop_exit_opportunities=len(rich_exit_probs), rich_shop_reroll_opportunities=len(rich_reroll_probs),
                               rich_shop_buy_opportunities=len(rich_buy_probs))
        cf_batches = ()
        if self.replacement_trackers:
            economy_metrics["shop_replacement"] = replacement_report(replacement_counts, replacement_pairs)
        if model.config.shop_swap:
            if sum(r["chosen"] for r in swap_by_ante.values()) != sum(r["completed"] for r in swap_by_ante.values()):
                raise RuntimeError("A compound swap crossed the rollout boundary")
            economy_metrics["compound_shop_swaps_by_ante"] = swap_by_ante
        if shop_credit_counts is not None:
            economy_metrics["semi_markov_shop"] = shop_credit_counts
        if self.config.horizon_coef:
            economy_metrics["horizon_truncated_rows"] = horizon_truncated_rows
            economy_metrics["horizon_pending_rows"] = sum(map(len, self.horizon_pending))
        if self.config.track_policy_phases:
            economy_metrics["phase_exploration"] = {phase: dict(row) for phase, row in exploration_by_phase.items()}
        if cf_sampler is not None:
            cf_batches, cf_metrics = cf_sampler.evaluate(model,self.config)
            economy_metrics.update(cf_metrics)
        return Rollout(tuple(states), tuple(decisions), logp, values, rewards, next_values,
                       terminated, truncated, adv, returns, tuple(completed), repeated_reorders,
                       tuple(cleared_hands), tuple(remaining_hands), shop_sell_opportunities,
                       shop_sell_actions, full_shop_sell_actions, tuple(full_shop_sell_base_probs),
                       tuple(full_shop_sell_behavior_probs), economy_metrics, cf_batches, tuple(horizon_games))


def _clipped_policy_terms(new_logp: Tensor, old_logp: Tensor, advantages: Tensor,
                          clip_range: float) -> tuple[Tensor, Tensor, Tensor]:
    """One importance ratio per COMPLETE factored action, not per pointer token."""
    log_ratio = new_logp - old_logp
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - clip_range, 1 + clip_range)
    policy = -torch.minimum(ratio * advantages, clipped * advantages)
    approx_kl = (ratio - 1) - log_ratio
    clip_fraction = ((ratio - 1).abs() > clip_range).float()
    return policy, approx_kl, clip_fraction


def clipped_policy_loss(new_logp: Tensor, old_logp: Tensor, advantages: Tensor,
                        clip_range: float) -> tuple[Tensor, Tensor, Tensor]:
    policy, kl, clipped = _clipped_policy_terms(new_logp, old_logp, advantages, clip_range)
    return policy.mean(), kl.mean(), clipped.mean()


def _grad_norm(params):
    norms = [torch.linalg.vector_norm(p.grad.detach()) for p in params if p.grad is not None]
    return torch.linalg.vector_norm(torch.stack(norms)) if norms else torch.zeros(())


class PPOTrainer:
    def __init__(self, config: PPOConfig = PPOConfig(), model_config: ModelConfig = ModelConfig(), *,
                 next_episode: int = 0):
        if config.horizon_coef and (not model_config.horizon_aux or config.investment_only):
            raise ValueError("Horizon auxiliary loss requires an auxiliary head and full-joint PPO")
        if config.semi_markov_shop_credit and model_config.policy_routing not in ("phase", "phase-swap"):
            raise ValueError("Semi-Markov Shop credit requires the Blind/Shop routing model")
        if model_config.shop_swap and (config.information_mode != "public-v2" or not config.semi_markov_shop_credit
                                      or config.replacement_sell_epsilon or config.replacement_buy_epsilon):
            raise ValueError("Compound swaps require public-v2 Shop Credit without replacement exploration")
        self.config, self.model_config = config, model_config
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        self.rng = np.random.default_rng(config.seed)
        self.model = FactoredActorCritic(model_config).cpu()
        self._apply_training_mode()
        # Use the same rollout random stream at initialization for raw/score variants.
        torch.manual_seed(config.seed)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate, eps=1e-5)
        self.collector = RolloutCollector(config, next_episode=next_episode, model_config=model_config)
        self.global_step = 0
        self.update_count = 0

    def _apply_training_mode(self):
        """Freeze the backbone without detaching the downstream computation.

        Adam retains all parameters and their moments; parameters with no
        gradient are skipped. The residual still backpropagates through the
        frozen policy and value heads.
        """
        if self.config.investment_only and self.model_config.policy_routing != "shared":
            raise ValueError("Two-policy PPO requires full-joint training")
        if self.config.investment_only and not self.model_config.investment_relations:
            raise ValueError("Investment-only training requires the B3.1 architecture")
        if self.config.separate_grad_clip and not self.model_config.investment_relations:
            raise ValueError("Separate gradient clipping requires the B3.1 architecture")
        for name, param in self.model.named_parameters():
            param.requires_grad_(not self.config.investment_only or name.startswith("investment.")
                                 or (self.config.unfreeze_critic and name.startswith("critic.")))
            param.grad = None

    @property
    def trainable_parameter_count(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def _clip_gradients(self):
        """Preserve the old global clip unless the split ablation is enabled.

        Report the pre/post L2 norms of the trainable groups in R2 and full
        investment-model training, without changing the global clipping rule.
        `grad_norm` remains the combined *pre-clip* norm for comparison.
        """
        c = self.config
        clip = torch.nn.utils.clip_grad_norm_
        if not c.unfreeze_critic and (c.investment_only or not self.model_config.investment_relations):
            return clip(self.model.parameters(), c.max_grad_norm, error_if_nonfinite=True), {}
        groups = {"investment": list(self.model.investment.parameters()),
                  "critic": list(self.model.critic.parameters())}
        if self.model_config.policy_routing != "shared":
            groups["critic"].extend(self.model.second_branch.critic.parameters())
        if not c.investment_only:
            groups["backbone"] = [p for name,p in self.model.named_parameters()
                                  if not name.startswith(("investment.", "critic.", "second_branch.critic."))]

        if c.separate_grad_clip:
            before = {name: clip(params, c.max_grad_norm, error_if_nonfinite=True)
                      for name, params in groups.items()}
            norm = torch.linalg.vector_norm(torch.stack(list(before.values())))
        else:
            before = {name: _grad_norm(params) for name, params in groups.items()}
            norm = clip(self.model.parameters(), c.max_grad_norm, error_if_nonfinite=True)
        diagnostics = {f"{name}_grad_norm": before[name].item() for name in groups}
        diagnostics.update({f"{name}_grad_norm_after_clip": _grad_norm(params).item()
                            for name, params in groups.items()})
        return norm, diagnostics

    def update(self, rollout: Rollout) -> dict:
        c = self.config
        self.model.train()
        old = torch.from_numpy(rollout.old_log_probs.reshape(-1))
        adv = torch.from_numpy(rollout.advantages.reshape(-1))
        returns = torch.from_numpy(rollout.returns.reshape(-1))
        fit_rows = np.flatnonzero([s.committed_shop_buy is None for s in rollout.states]) if self.model_config.shop_swap else np.arange(rollout.size)
        fit_adv = adv[fit_rows]
        if len(fit_rows) > 1:
            adv = (adv - fit_adv.mean()) / (fit_adv.std(unbiased=False) + 1e-8)
        records = []
        grad_records = []
        cf_losses = []
        horizon_losses = []
        horizon_games = rollout.horizon_games
        horizon_rng = np.random.default_rng([c.seed, self.update_count, 433]) if c.horizon_coef and horizon_games else None
        branch_stats = {}
        if c.track_policy_phases:
            observations = [s.observation for s in rollout.states]
            branches = np.asarray(self.model.branch_ids(observations))
            branch_modules = {"shared": self.model}
            if self.model_config.policy_routing != "shared":
                names = ("hash0", "hash1") if self.model_config.policy_routing == "public-hash" else ("blind", "shop")
                branch_modules = dict(zip(names, (self.model, self.model.second_branch), strict=True))
            names = tuple(branch_modules)
            branch_stats = {name: Counter(samples=int(np.count_nonzero(branches == i)))
                            for i, name in enumerate(names)}
            for i, observation in zip(branches, observations, strict=True):
                branch_stats[names[i]][f"phase_{public_phase(observation)}_samples"] += 1
            branch_params = {
                name: ([p for module in ACTOR_MODULES if hasattr(actor, module)
                        for p in getattr(actor, module).parameters()], list(actor.critic.parameters()))
                for name, actor in branch_modules.items()
            }
        minibatches = math.ceil(len(fit_rows) / c.minibatch_size)
        early_stop = False
        for _ in range(c.epochs):
            order = fit_rows[self.rng.permutation(len(fit_rows))]
            for start in range(0, len(fit_rows), c.minibatch_size):
                indices = order[start:start+c.minibatch_size].tolist()
                out = self.model.evaluate_actions([rollout.states[i] for i in indices],
                                                 [rollout.decisions[i] for i in indices],
                                                 type_exploration=c.type_exploration,
                                                 outside_shop_exploration=c.outside_shop_exploration,
                                                 shop_type_temperature=c.shop_type_temperature)
                policy_terms, kl_terms, clip_terms = _clipped_policy_terms(
                    out.log_probs, old[indices], adv[indices], c.clip_range)
                value_terms = 0.5 * (out.values - returns[indices]).square()
                policy, kl, clipped = policy_terms.mean(), kl_terms.mean(), clip_terms.mean()
                value_loss = value_terms.mean()
                entropy = out.path_entropies.mean()
                loss = policy + c.value_coef * value_loss - c.entropy_coef * entropy
                cf_group = rollout.counterfactual_batches[start//c.minibatch_size::minibatches]
                cf_loss = None
                if cf_group:
                    cf_loss = torch.stack([preference_loss(self.model,b) for b in cf_group]).mean()
                    loss = loss + c.counterfactual_coef * cf_loss
                if not torch.isfinite(loss).item() or not torch.isfinite(kl).item():
                    raise RuntimeError("Non-finite PPO loss or KL")
                if c.target_kl is not None and kl.item() > 1.5 * c.target_kl:
                    early_stop = True
                    break
                if horizon_rng is not None:
                    games = [horizon_games[i] for i in horizon_rng.integers(len(horizon_games), size=16)]
                    examples = [game[horizon_rng.integers(len(game))] for game in games]
                    logits = self.model.horizon_logits([obs for obs, _ in examples])
                    targets = logits.new_tensor([(future >= 3, future >= 6) for _, future in examples])
                    horizon_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
                    if not torch.isfinite(horizon_loss):
                        raise RuntimeError("Non-finite horizon auxiliary loss")
                    loss = loss + c.horizon_coef * horizon_loss
                    horizon_losses.append(float(horizon_loss.detach()))
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if branch_stats:
                    with torch.no_grad():
                        terms = torch.stack((policy_terms, value_terms, out.path_entropies, kl_terms, clip_terms))
                        minibatch_branches = branches[indices]
                        for i, (name, row) in enumerate(branch_stats.items()):
                            mask = minibatch_branches == i
                            if not mask.any():
                                continue
                            row["optimizer_samples"] += int(mask.sum())
                            row["optimizer_minibatches"] += 1
                            for metric, total in zip(("policy_loss", "value_loss", "path_entropy", "approx_kl", "clip_fraction"),
                                                     terms[:, mask].sum(dim=1).tolist(), strict=True):
                                row[metric + "_sum"] += total
                            for group, params in zip(("actor", "critic"), branch_params[name], strict=True):
                                row[group + "_preclip_grad_norm_sum"] += float(_grad_norm(params))
                norm, grad_diagnostics = self._clip_gradients()
                self.optimizer.step()
                if cf_loss is not None:
                    cf_losses.append(float(cf_loss.detach()))
                records.append([x.detach().item() for x in (policy, value_loss, entropy, kl, clipped, norm, loss)])
                if grad_diagnostics:
                    grad_records.append(grad_diagnostics)
            if early_stop:
                break
        if not records:
            raise RuntimeError("No optimizer update; inspect rollout likelihoods and target KL")
        stats = dict(zip(("policy_loss", "value_loss", "path_entropy", "approx_kl", "clip_fraction", "grad_norm", "loss"),
                         np.mean(records, axis=0).tolist(), strict=True))
        stats.update(optimizer_steps=len(records), early_stop=early_stop)
        if c.horizon_coef:
            futures = [future for game in horizon_games for _, future in game]
            stats["horizon"] = {
                "games": len(horizon_games), "rows": len(futures),
                "h3_positive_rows": sum(future >= 3 for future in futures),
                "h6_positive_rows": sum(future >= 6 for future in futures),
                "optimizer_batches": len(horizon_losses),
                "bce": float(np.mean(horizon_losses)) if horizon_losses else None,
            }
        if branch_stats:
            stats["policy_branches"] = {name: dict(row) for name, row in branch_stats.items()}
        if c.counterfactual_coef:
            stats.update(cf_optimizer_batches=len(cf_losses),cf_loss=float(np.mean(cf_losses)) if cf_losses else None)
            stats['counterfactual_sampling'] = c.counterfactual_sampling
        if grad_records:
            stats.update({k: float(np.mean([r[k] for r in grad_records])) for k in grad_records[0]})
        fit_returns, fit_values = (x.reshape(-1)[fit_rows] for x in (rollout.returns, rollout.values))
        variance = float(np.var(fit_returns))
        stats["explained_variance"] = (1 - float(np.var(fit_returns - fit_values)) / variance) if variance > 1e-12 else None
        return stats

    def train_update(self, steps: int | None = None) -> dict:
        rollout = self.collector.collect(self.model, steps, policy_step=self.global_step)
        stats = self.update(rollout)
        self.global_step += rollout.size
        self.update_count += 1
        episodes = rollout.episodes
        stats.update(global_step=self.global_step, update=self.update_count, rollout_size=rollout.size,
                     investment_only=self.config.investment_only, unfreeze_critic=self.config.unfreeze_critic,
                     separate_grad_clip=self.config.separate_grad_clip,
                     trainable_parameters=self.trainable_parameter_count,
                     mean_step_reward=float(rollout.rewards.mean()), episodes=len(episodes),
                     repeated_reorders=rollout.repeated_reorders,
                     repeated_reorder_rate=rollout.repeated_reorders/rollout.size)
        stats["replays_saved_this_session"] = self.collector.replay_count
        stats["top_replay_admissions_this_session"] = self.collector.top_replay_count
        stats.update(discard_actions=sum(d.action_type.name == "Discard" for d in rollout.decisions),
                     play_actions=sum(d.action_type.name == "PlayHand" for d in rollout.decisions),
                     type_exploration=self.config.type_exploration,
                     outside_shop_exploration=self.config.outside_shop_exploration,
                     shop_type_temperature=self.config.shop_type_temperature,
                     gamma=self.config.gamma, gae_lambda=self.config.gae_lambda,
                     sell_joker_actions=sum(d.action_type == ActionType.SellJoker for d in rollout.decisions),
                     outside_shop_sell_actions=sum(d.action_type == ActionType.SellJoker for d in rollout.decisions)-rollout.shop_sell_actions,
                     shop_sell_opportunities=rollout.shop_sell_opportunities,
                     shop_sell_actions=rollout.shop_sell_actions,
                     full_shop_sell_opportunities=len(rollout.full_shop_sell_base_probs),
                     full_shop_sell_actions=rollout.full_shop_sell_actions,
                     full_shop_sell_base_probability=float(np.mean(rollout.full_shop_sell_base_probs)) if rollout.full_shop_sell_base_probs else None,
                     full_shop_sell_behavior_probability=float(np.mean(rollout.full_shop_sell_behavior_probs)) if rollout.full_shop_sell_behavior_probs else None,
                     blind_clears=len(rollout.cleared_hands),
                     one_hand_clears=sum(h == 1 for h in rollout.cleared_hands),
                     mean_hands_used_on_clear=float(np.mean(rollout.cleared_hands)) if rollout.cleared_hands else None,
                     mean_hands_left_on_clear=float(np.mean(rollout.remaining_hands)) if rollout.remaining_hands else None)
        stats.update(rollout.economy_metrics)
        for name, attr in (("mean_episode_return", "reward"), ("mean_ante", "ante"), ("mean_blinds", "blinds"),
                           ("mean_bosses", "bosses"), ("win_rate", "won"), ("truncated_rate", "truncated"),
                           ("mean_episode_length", "length")):
            stats[name] = float(np.mean([getattr(e, attr) for e in episodes])) if episodes else None
        return stats

    @property
    def reward_version(self) -> str:
        return REWARD_VERSIONS[self.config.reward_profile]

    def save(self, path: str | Path):
        """Atomic update-boundary checkpoint; active episodes aren't serialized."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save({"versions": {**model_versions(self.model_config), "reward": self.reward_version}, "config": asdict(self.config),
                    "information_contract": INFORMATION_CONTRACTS[self.config.information_mode],
                    "model_config": asdict(self.model_config), "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(), "global_step": self.global_step,
                    "update_count": self.update_count, "next_episode": self.collector.next_episode,
                    "torch_rng": torch.get_rng_state(), "numpy_rng": self.rng.bit_generator.state}, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path: str | Path, *, fork_reward_profile: str | None = None,
             fork_attention: bool = False, fork_type_exploration: float | None = None,
             fork_outside_shop_exploration: float | None = None,
             fork_gamma: float | None = None, fork_gae_lambda: float | None = None,
             fork_reorder_memory: bool = False, fork_investment_relations: bool = False,
             fork_investment_only: bool = False, fork_unfreeze_critic: bool = False,
             fork_separate_grad_clip: bool = False,
             fork_full_joint_lr: float | None = None,
             fork_rollout_steps: int | None = None,
             fork_shop_type_temperature: float | None = None,
             fork_counterfactual_coef: float | None = None,
             fork_counterfactual_sampling: str | None = None) -> PPOTrainer:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        raw = dict(checkpoint["config"])
        raw["reward_config"] = RewardConfig(**raw["reward_config"])
        config = PPOConfig(**raw)
        if config.information_mode != "legacy" and checkpoint.get("information_contract") != INFORMATION_CONTRACTS[config.information_mode]:
            raise ValueError("Public information contract mismatch")
        model_config = ModelConfig(**checkpoint["model_config"])
        reward_version = REWARD_VERSIONS[config.reward_profile]
        if checkpoint["versions"] != {**model_versions(model_config), "reward": reward_version}:
            raise ValueError("Checkpoint version mismatch: model, observation, action, engine or reward changed")
        if fork_shop_type_temperature is not None:
            # An explicit T=1 control is valid, with identical inherited state.
            if (config.investment_only or not model_config.investment_relations
                    or config.outside_shop_exploration is None or config.shop_type_temperature != 1.0
                    or fork_attention or fork_reorder_memory or fork_investment_relations
                    or fork_investment_only or fork_unfreeze_critic or fork_separate_grad_clip
                    or any(v is not None for v in (fork_reward_profile, fork_type_exploration,
                           fork_outside_shop_exploration, fork_gamma, fork_gae_lambda, fork_full_joint_lr, fork_rollout_steps))):
                raise ValueError("Shop-temperature fork requires full-joint phase-aware investment source at T=1; change temperature only")
            config = replace(config, shop_type_temperature=fork_shop_type_temperature)
        if fork_rollout_steps is not None:
            if (type(fork_rollout_steps) is not int or fork_rollout_steps <= config.rollout_steps
                    or fork_attention or fork_reorder_memory or fork_investment_relations
                    or fork_investment_only or fork_unfreeze_critic or fork_separate_grad_clip
                    or any(v is not None for v in (fork_reward_profile, fork_type_exploration,
                           fork_outside_shop_exploration, fork_gamma, fork_gae_lambda, fork_full_joint_lr))):
                raise ValueError("Rollout-length fork must increase rollout_steps and change no other settings")
            config = replace(config, rollout_steps=fork_rollout_steps)
        if fork_full_joint_lr is not None and (not config.investment_only or not model_config.investment_relations
                or not 0 < fork_full_joint_lr < config.learning_rate
                or fork_attention or fork_reorder_memory or fork_investment_relations or fork_investment_only
                or fork_unfreeze_critic
                or any(v is not None for v in (fork_reward_profile, fork_type_exploration,
                       fork_outside_shop_exploration, fork_gamma, fork_gae_lambda))):
            raise ValueError("Full joint fork requires a restricted B3.1 checkpoint and a lower learning rate; no other fork changes")
        if fork_separate_grad_clip and not (fork_unfreeze_critic or fork_full_joint_lr is not None):
            raise ValueError("Split clipping fork requires a critic-unfreeze or full joint fork")
        if fork_unfreeze_critic and (not config.investment_only or config.unfreeze_critic
                or not model_config.investment_relations or fork_attention or fork_reorder_memory
                or fork_investment_relations or fork_investment_only
                or any(v is not None for v in (fork_reward_profile, fork_type_exploration,
                       fork_outside_shop_exploration, fork_gamma, fork_gae_lambda))):
            raise ValueError("Critic unfreeze requires a residual-only B3.1-R checkpoint and changes only the training mask")
        if fork_investment_only and not fork_investment_relations:
            raise ValueError("Investment-only warm-up must start from an E4 investment architecture fork")
        if fork_investment_relations and (model_config.variant != "score-jokers-attention-reorder-memory"
                or config.outside_shop_exploration is None or fork_attention or fork_reorder_memory
                or any(v is not None for v in (fork_reward_profile, fork_type_exploration,
                       fork_outside_shop_exploration, fork_gamma, fork_gae_lambda))):
            raise ValueError("Investment fork changes only the phase-aware E4 architecture")
        if fork_reorder_memory and (model_config.variant != "score-jokers-attention"
                or config.outside_shop_exploration is None or fork_attention
                or any(v is not None for v in (fork_reward_profile, fork_type_exploration,
                       fork_outside_shop_exploration, fork_gamma, fork_gae_lambda))):
            raise ValueError("Reorder memory fork changes only the phase-aware B3 architecture")
        if fork_gamma is not None or fork_gae_lambda is not None:
            if (fork_attention or fork_reward_profile is not None or fork_type_exploration is not None
                    or fork_outside_shop_exploration is not None or not model_config.relation_attention
                    or config.outside_shop_exploration is None):
                raise ValueError("Credit-horizon fork requires B3.0-E2 or later with phase-aware exploration; only gamma/lambda may change")
            changes = {k:v for k,v in (("gamma",fork_gamma),("gae_lambda",fork_gae_lambda)) if v is not None}
            updated = replace(config, **changes)
            if updated == config:
                raise ValueError("Credit-horizon fork must change gamma or GAE lambda")
            config = updated
        if fork_type_exploration is not None:
            if (fork_attention or fork_reward_profile is not None or not model_config.relation_attention
                    or config.type_exploration != 0 or not 0 < fork_type_exploration < 1):
                raise ValueError("Exploration fork requires B3.0 without an existing exploration floor and changes only that floor")
            config = replace(config, type_exploration=fork_type_exploration)
        if fork_outside_shop_exploration is not None:
            if (fork_attention or fork_reward_profile is not None or fork_type_exploration is not None
                    or not model_config.relation_attention or config.type_exploration <= 0
                    or config.outside_shop_exploration is not None
                    or not 0 <= fork_outside_shop_exploration < config.type_exploration):
                raise ValueError("Phase-aware fork requires B3.0-E with a uniform floor and reduces only the outside-Shop floor")
            config = replace(config, outside_shop_exploration=fork_outside_shop_exploration)
        if fork_attention and (fork_reward_profile is not None or model_config.variant != "score-jokers"):
            raise ValueError("Attention fork changes only the B2 architecture, not the reward")
        if fork_reward_profile is not None:
            if (config.reward_profile, fork_reward_profile) not in REWARD_FORKS:
                raise ValueError("Unsupported reward fork; use an explicitly supported profile transition")
            config = replace(config, reward_profile=fork_reward_profile)
        if fork_counterfactual_sampling is not None and fork_counterfactual_coef is None:
            raise ValueError('Counterfactual sampling fork requires the loss coefficient')
        if fork_counterfactual_coef is not None:
            if (config.counterfactual_coef != 0 or fork_counterfactual_coef <= 0 or config.investment_only
                or any((fork_attention,fork_reorder_memory,fork_investment_relations,fork_investment_only,fork_unfreeze_critic,fork_separate_grad_clip))
                or any(v is not None for v in (fork_reward_profile,fork_type_exploration,fork_outside_shop_exploration,
                       fork_gamma,fork_gae_lambda,fork_full_joint_lr,fork_rollout_steps,fork_shop_type_temperature))):
                raise ValueError('Counterfactual fork changes only coefficient and optional sampling on a full-joint checkpoint')
            config = replace(config,counterfactual_coef=fork_counterfactual_coef,
                             counterfactual_sampling=fork_counterfactual_sampling or config.counterfactual_sampling)
        result = cls(config, model_config, next_episode=checkpoint["next_episode"])
        result.model.load_state_dict(checkpoint["model"])
        result.optimizer.load_state_dict(checkpoint["optimizer"])
        if fork_attention or fork_reorder_memory or fork_investment_relations:
            # Existing parameter objects and Adam moments remain intact. New
            # attention parameters append to the original optimizer group.
            old_ids = {id(p) for p in result.model.parameters()}
            if fork_attention:
                result.model.enable_relation_attention()
            elif fork_reorder_memory:
                result.model.enable_reorder_memory()
            else:
                result.model.enable_investment_relations()
            new_params = [p for p in result.model.parameters() if id(p) not in old_ids]
            if len(result.optimizer.param_groups) != 1:
                raise ValueError("Expected the original single Adam parameter group")
            result.optimizer.param_groups[0]["params"].extend(new_params)
            result.model_config = result.model.config
            result.collector.replay_versions = model_versions(result.model_config)
        if fork_investment_only:
            result.config = replace(result.config, investment_only=True)
            result.collector.config = result.config
            result._apply_training_mode()
        if fork_unfreeze_critic:
            result.config = replace(result.config, unfreeze_critic=True, separate_grad_clip=fork_separate_grad_clip)
            result.collector.config = result.config
            result._apply_training_mode()
        if fork_full_joint_lr is not None:
            # Keep the exact checkpoint tensors and Adam moments; only the
            # training mask, LR and selected clipping mode change.
            result.config = replace(result.config, investment_only=False, unfreeze_critic=False,
                                    separate_grad_clip=fork_separate_grad_clip, learning_rate=fork_full_joint_lr)
            result.collector.config = result.config
            for group in result.optimizer.param_groups:
                group["lr"] = fork_full_joint_lr
            result.optimizer.defaults["lr"] = fork_full_joint_lr
            result._apply_training_mode()
        result.global_step = checkpoint["global_step"]
        result.update_count = checkpoint["update_count"]
        torch.set_rng_state(checkpoint["torch_rng"])
        result.rng.bit_generator.state = checkpoint["numpy_rng"]
        return result
