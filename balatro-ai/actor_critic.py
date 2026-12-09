"""CPU-friendly actor-critic for the factored-pointer-v1 action contract.

No trainer here. Both inference and differentiable action replay use exactly the
same conditional distributions, including STOP. The model only sees the
encoded Player View and legality masks, never the private game engine.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from collections import OrderedDict
from copy import deepcopy
from hashlib import blake2b
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from jackdaw.env import ActionType

from action_interface import ActionContext, Decision, NUM_TYPES
from factored_environment import DecisionState
from observation_encoder import EncodedObservation, SCHEMAS, GLOBAL_SCHEMA, PHASES, NONE, REORDER_CONTEXT_DIM
from investment_relations import InvestmentRelations
from joker_rules import JokerRuleRelations
from policy_decoding import DecodingConfig, DecodingTrace, tempered_distribution
from shop_replacement import ReplacementExploration


MODEL_VERSION = "entity-mlp-pointer-ac-v1"
ATTENTION_MODEL_VERSION = "entity-mlp-pointer-residual-attention-v1"
REORDER_MODEL_VERSION = "entity-mlp-pointer-residual-attention-reorder-memory-v1"
INVESTMENT_MODEL_VERSION = "entity-mlp-pointer-residual-attention-reorder-memory-investment-v1"
JOKER_RULE_MODEL_VERSION = "entity-mlp-pointer-residual-attention-reorder-memory-investment-public-joker-facts-v1"
ENTITY_GROUPS = tuple(k for k in SCHEMAS if k != "global")
PHASE_INDEX = tuple(GLOBAL_SCHEMA.index["phase=" + phase] for phase in PHASES)
PHASE_BRANCH = {
    "blind_select": 0, "selecting_hand": 0, "round_eval": 1,
    "shop": 1, "pack_opening": 1, "game_over": 0,
}
ACTOR_MODULES = ("type_head", "action_embedding", "entity_pointer", "card_initial",
                 "card_recurrent", "card_pointer", "stop_head", "score_head")


def public_phase(observation: EncodedObservation) -> str:
    row = observation.arrays["global"]
    phases = [phase for phase, index in zip(PHASES, PHASE_INDEX, strict=True) if row[index] == 1]
    if len(phases) != 1:
        raise ValueError("Expected exactly one known public phase")
    return phases[0]


# Shared weights for the same kind of object, with separate pooling per area.
GROUP_ENCODER = {group: (
    "cards" if group in {"hand", "play"} else
    "item_encoder" if group in {"jokers", "consumables", "shop_jokers", "shop_vouchers", "shop_boosters", "pack"} else
    group
) for group in ENTITY_GROUPS}


@dataclass(frozen=True)
class ModelConfig:
    embedding_dim: int = 64
    entity_hidden: int = 128
    state_hidden: int = 256
    state_dim: int = 128
    action_embedding_dim: int = 32
    score_features: bool = False
    score_jokers: bool = False
    relation_attention: bool = False
    reorder_memory: bool = False
    investment_relations: bool = False
    joker_rules: bool = False
    joker_rule_mode: str = "v1"
    policy_routing: str = "shared"
    horizon_aux: bool = False

    def __post_init__(self):
        if self.policy_routing not in ("shared", "phase", "phase-swap", "public-hash"):
            raise ValueError("Unknown policy routing")
        if self.score_jokers and not self.score_features:
            raise ValueError("score_jokers requires score_features")
        if self.relation_attention and (not self.score_jokers or self.embedding_dim % 4):
            raise ValueError("Relation attention requires B2 and an embedding dimension divisible by four")
        if self.reorder_memory and not self.relation_attention:
            raise ValueError("Reorder memory requires B3 relation attention")
        if self.investment_relations and not self.reorder_memory:
            raise ValueError("Investment relations require B3.0-E4 reorder memory")
        if self.joker_rules and not self.investment_relations:
            raise ValueError("Joker rules require investment relations")
        if self.joker_rule_mode not in ("v1", "v2-facts", "v2-identity") or (not self.joker_rules and self.joker_rule_mode != "v1"):
            raise ValueError("Invalid Joker rule mode")

    @property
    def shop_swap(self):
        return self.policy_routing == "phase-swap"

    @property
    def variant(self):
        if self.horizon_aux:
            return replace(self, horizon_aux=False).variant + "-shop-h36"
        if self.policy_routing != "shared":
            return replace(self, policy_routing="shared").variant + "-" + self.policy_routing + "-two-policy"
        if self.joker_rules:
            return "score-jokers-attention-reorder-memory-investment-joker-rules" + ("-"+self.joker_rule_mode if self.joker_rule_mode != "v1" else "")
        if self.investment_relations:
            return "score-jokers-attention-reorder-memory-investment"
        if self.reorder_memory:
            return "score-jokers-attention-reorder-memory"
        return "score-jokers-attention" if self.relation_attention else "score-jokers" if self.score_jokers else "score" if self.score_features else "raw"

    @property
    def version(self):
        if self.horizon_aux:
            return replace(self, horizon_aux=False).version + "-shop-h36-aux-v1"
        if self.policy_routing != "shared":
            return replace(self, policy_routing="shared").version + "-two-policy-" + self.policy_routing + "-v1"
        if self.joker_rules:
            return JOKER_RULE_MODEL_VERSION if self.joker_rule_mode == "v1" else INVESTMENT_MODEL_VERSION+"-joker-rules-"+self.joker_rule_mode
        if self.investment_relations:
            return INVESTMENT_MODEL_VERSION
        if self.reorder_memory:
            return REORDER_MODEL_VERSION
        return ATTENTION_MODEL_VERSION if self.relation_attention else MODEL_VERSION


@dataclass(frozen=True)
class ObservationBatch:
    global_context: Tensor   # [batch, global_width]
    entities: dict[str, Tensor]  # [batch, max_N, width]
    masks: dict[str, Tensor]     # [batch, max_N], real rows only
    lengths: dict[str, tuple[int, ...]]


def batch_observations(observations: Sequence[EncodedObservation], device=None) -> ObservationBatch:
    """Pad only to the largest area in this batch; never truncate entities."""
    if not observations:
        raise ValueError("At least one observation is required")
    for obs in observations:
        if set(obs.arrays) != set(SCHEMAS):
            raise ValueError("Observation groups don't match the encoder contract")
        if obs.arrays["global"].shape != (SCHEMAS["global"].width,):
            raise ValueError("Invalid global observation dimension")
    glob = torch.as_tensor(np.stack([o.arrays["global"] for o in observations]), dtype=torch.float32, device=device)
    entities, masks, lengths = {}, {}, {}
    for name in ENTITY_GROUPS:
        width = SCHEMAS[name].width
        rows = [o.arrays[name] for o in observations]
        if any(a.ndim != 2 or a.shape[1] != width for a in rows):
            raise ValueError(f"Invalid shape for {name}")
        sizes = tuple(len(a) for a in rows)
        # One padding row for an all-empty group allows safe masked max pooling.
        padded = np.zeros((len(rows), max(1, max(sizes)), width), np.float32)
        valid = np.zeros(padded.shape[:2], dtype=np.bool_)
        for i, arr in enumerate(rows):
            padded[i, :len(arr)] = arr
            valid[i, :len(arr)] = True
        entities[name] = torch.as_tensor(padded, device=device)
        masks[name] = torch.as_tensor(valid, device=device)
        lengths[name] = sizes
    return ObservationBatch(glob, entities, masks, lengths)


def mlp(in_features: int, hidden: int, out_features: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_features, hidden), nn.ReLU(), nn.Linear(hidden, out_features), nn.ReLU())


def masked_pool(rows: Tensor, mask: Tensor) -> Tensor:
    """Mean, max, and a log count; padding never contributes to pooling."""
    expanded = mask.unsqueeze(-1)
    count = mask.sum(dim=1, keepdim=True)
    mean = rows.masked_fill(~expanded, 0).sum(dim=1) / count.clamp(min=1).to(rows.dtype)
    maximum = rows.masked_fill(~expanded, -torch.inf).amax(dim=1)
    maximum = torch.where(count > 0, maximum, torch.zeros_like(maximum))
    return torch.cat((mean, maximum, count.to(rows.dtype).log1p()), dim=-1)


@dataclass(frozen=True)
class StateFeatures:
    context: Tensor
    entities: dict[str, Tensor]
    lengths: dict[str, tuple[int, ...]]

    def rows(self, group: str, i: int) -> Tensor:
        return self.entities[group][i, :self.lengths[group][i]]


@dataclass(frozen=True)
class PolicyOutput:
    decisions: tuple[Decision, ...]
    log_probs: Tensor  # joint probability of each complete factored action, [B]
    values: Tensor     # critic estimates, [B]
    path_entropies: Tensor  # conditional entropy sum along the sampled/replayed path
    base_type_probs: Tensor  # learned action-type distribution, before exploration
    type_probs: Tensor  # actual action-type distribution used for the path


def masked_distribution(logits: Tensor, mask: np.ndarray) -> Categorical:
    valid = torch.tensor(mask, dtype=torch.bool, device=logits.device)
    if logits.ndim != 1 or logits.shape != valid.shape:
        raise ValueError("Logit and mask lengths disagree")
    if not valid.any().item():
        raise ValueError("Cannot sample from an empty legal action set")
    return Categorical(logits=logits.masked_fill(~valid, -torch.inf))


def explore_types(base: Categorical, mask: np.ndarray, epsilon: float) -> Categorical:
    """Mixture with uniform legal TYPE choices, not uniform complete actions."""
    if not 0 <= epsilon < 1:
        raise ValueError("type exploration must be in [0, 1)")
    if epsilon == 0:
        return base
    valid = torch.tensor(mask, dtype=torch.bool, device=base.probs.device)
    mixed = (1 - epsilon) * base.probs + epsilon * valid.to(base.probs.dtype) / valid.sum()
    # Never take log(0) in a differentiable path. Illegal choices stay -inf.
    logits = mixed.masked_fill(~valid, 1.0).log().masked_fill(~valid, -torch.inf)
    return Categorical(logits=logits)


def add_uniform_mass(logits: Tensor, targets: tuple[int, ...], probability: float) -> Tensor:
    """Add uniform mass to selected entries in a log-weight vector."""
    indices = torch.as_tensor(targets, device=logits.device)
    boosted = torch.logaddexp(logits[indices], logits.new_full((len(targets),), math.log(probability / len(targets))))
    return logits.index_copy(0, indices, boosted)


class Pointer(nn.Module):
    """Query-conditioned additive scoring of a variable list of entity rows."""

    def __init__(self, query_dim: int, entity_dim: int):
        super().__init__()
        self.query = nn.Linear(query_dim, entity_dim)
        self.key = nn.Linear(entity_dim, entity_dim, bias=False)
        self.score = nn.Linear(entity_dim, 1, bias=False)

    def forward(self, query: Tensor, rows: Tensor) -> Tensor:
        return self.score(torch.tanh(self.key(rows) + self.query(query))).squeeze(-1)


class ResidualRelationAttention(nn.Module):
    """Learn interactions within one game using only existing entity embeddings."""
    def __init__(self, dim: int):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, 4, dropout=0.0, batch_first=True)
        # Start with exactly zero residual; the output projection learns first.
        nn.init.zeros_(self.attention.out_proj.weight)
        nn.init.zeros_(self.attention.out_proj.bias)

    def forward(self, query: Tensor, qmask: Tensor, keys: Tensor, kmask: Tensor) -> Tensor:
        has_keys = kmask.any(dim=1)
        # Avoid an all-masked softmax (empty Joker area). Its residual is zero.
        safe_mask = kmask.clone()
        safe_mask[:, 0] |= ~has_keys
        delta, _ = self.attention(query, keys, keys, key_padding_mask=~safe_mask, need_weights=False)
        valid = qmask & has_keys[:, None]
        return query + delta.masked_fill(~valid.unsqueeze(-1), 0.0)


class FactoredActorCritic(nn.Module):
    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        d, h, s, a = config.embedding_dim, config.entity_hidden, config.state_dim, config.action_embedding_dim
        self.global_encoder = mlp(SCHEMAS["global"].width, h, d)
        family_widths = {GROUP_ENCODER[g]: SCHEMAS[g].width for g in ENTITY_GROUPS}
        self.entity_encoders = nn.ModuleDict({f: mlp(width, h, d) for f, width in family_widths.items()})
        self.state_encoder = mlp(d + len(ENTITY_GROUPS) * (2 * d + 1), config.state_hidden, s)
        self.type_head = nn.Linear(s, NUM_TYPES)
        self.action_embedding = nn.Embedding(NUM_TYPES, a)
        self.entity_pointer = Pointer(s + a, d)
        # State and selected action/entity condition the initial card query.
        self.card_initial = nn.Linear(s + a + d, s)
        self.card_recurrent = nn.GRUCell(d, s)
        self.card_pointer = Pointer(s, d)
        self.stop_head = nn.Linear(s, 1)
        self.critic = nn.Sequential(nn.Linear(s, d), nn.ReLU(), nn.Linear(d, 1))
        if config.score_features:
            from score_features import SCORE_FEATURE_DIM, RICH_SCORE_FEATURE_DIM
            # Initialize after the shared network; start with exactly the same
            # logits as raw PPO. Hints become useful only through PPO gradients.
            dim = RICH_SCORE_FEATURE_DIM if config.score_jokers else SCORE_FEATURE_DIM
            self.score_head = nn.Sequential(nn.Linear(s + dim, 32), nn.ReLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.score_head[-1].weight)
            nn.init.zeros_(self.score_head[-1].bias)
        if config.relation_attention:
            self._add_relation_attention()
        if config.reorder_memory:
            self._add_reorder_memory()
        if config.investment_relations:
            self._add_investment_relations()
        if config.joker_rules:
            self._add_joker_rules()
        if config.policy_routing != "shared":
            self._add_second_branch()
        if config.horizon_aux:
            self.horizon_head = nn.Sequential(nn.Linear(s + 1, 32), nn.Tanh(), nn.Linear(32, 2))
        if config.shop_swap:
            self.swap_head = nn.Sequential(nn.Linear(s + 2 * d, 32), nn.Tanh(), nn.Linear(32, 1))
            nn.init.zeros_(self.swap_head[-1].weight)
            nn.init.constant_(self.swap_head[-1].bias, math.log(1 / 9))
        self._score_cache = OrderedDict()

    def _add_second_branch(self):
        self.second_branch = nn.ModuleDict({
            name: deepcopy(getattr(self, name))
            for name in (*ACTOR_MODULES, "critic") if hasattr(self, name)
        })

    def branch_ids(self, observations: Sequence[EncodedObservation]) -> list[int]:
        if self.config.policy_routing == "shared":
            return [0] * len(observations)
        if self.config.policy_routing in ("phase", "phase-swap"):
            return [PHASE_BRANCH[public_phase(obs)] for obs in observations]
        # Capacity control: a fixed split of current public observations with
        # the explicit phase one-hot (including unknown) removed from the hash.
        result = []
        phase_start = GLOBAL_SCHEMA.index["phase=" + NONE]
        phase_end = PHASE_INDEX[-1] + 1
        for obs in observations:
            digest = blake2b(digest_size=8, person=b"B44-control")
            row = obs.arrays["global"]
            digest.update(row[:phase_start].tobytes())
            digest.update(row[phase_end:].tobytes())
            for group in ENTITY_GROUPS:
                rows = obs.arrays[group]
                digest.update(len(rows).to_bytes(4, "little"))
                digest.update(rows.tobytes())
            result.append(digest.digest()[0] & 1)
        return result

    def _add_relation_attention(self):
        self.owned_attention = ResidualRelationAttention(self.config.embedding_dim).to(self.device)
        self.shop_attention = ResidualRelationAttention(self.config.embedding_dim).to(self.device)

    def enable_relation_attention(self):
        """Upgrade an existing B2 model in place; leave old parameters intact."""
        if self.config.variant != "score-jokers":
            raise ValueError("Attention fork requires a B2 score-jokers checkpoint")
        self.config = replace(self.config, relation_attention=True)
        self._add_relation_attention()

    def _add_reorder_memory(self):
        self.reorder_encoder = nn.Sequential(nn.Linear(REORDER_CONTEXT_DIM, 32), nn.Tanh(),
                                             nn.Linear(32, self.config.state_dim)).to(self.device)
        nn.init.zeros_(self.reorder_encoder[-1].weight)
        nn.init.zeros_(self.reorder_encoder[-1].bias)

    def enable_reorder_memory(self):
        if self.config.variant != "score-jokers-attention":
            raise ValueError("Reorder memory fork requires a B3 attention checkpoint")
        self.config = replace(self.config, reorder_memory=True)
        self._add_reorder_memory()

    def _add_investment_relations(self):
        self.investment = InvestmentRelations(self.config.embedding_dim).to(self.device)

    def enable_investment_relations(self):
        if self.config.variant != "score-jokers-attention-reorder-memory":
            raise ValueError("Investment fork requires a B3.0-E4 checkpoint")
        self.config = replace(self.config, investment_relations=True)
        self._add_investment_relations()

    def _add_joker_rules(self):
        if self.config.joker_rule_mode == "v1":
            self.joker_rule_relations = JokerRuleRelations(self.config.embedding_dim).to(self.device)
        else:
            from joker_rules_v2 import JokerRuleRelationsV2
            self.joker_rule_relations = JokerRuleRelationsV2(self.config.embedding_dim,self.config.joker_rule_mode).to(self.device)

    def enable_joker_rules(self, mode="v1"):
        if not self.config.investment_relations or self.config.joker_rules:
            raise ValueError('Joker rules require an existing investment checkpoint without rules')
        self.config=replace(self.config,joker_rules=True,joker_rule_mode=mode)
        self._add_joker_rules()

    @property
    def device(self):
        return next(self.parameters()).device

    def encode(self, observations: Sequence[EncodedObservation]) -> StateFeatures:
        batch = batch_observations(observations, self.device)
        entity_vectors = {}
        pooled = [self.global_encoder(batch.global_context)]
        for group in ENTITY_GROUPS:
            entity_vectors[group] = self.entity_encoders[GROUP_ENCODER[group]](batch.entities[group])
        if self.config.joker_rules:
            entity_vectors=self.joker_rule_relations(entity_vectors,batch)
        if self.config.relation_attention:
            owned = entity_vectors["jokers"]
            om = batch.masks["jokers"]
            owned = self.owned_attention(owned, om, owned, om)
            entity_vectors["jokers"] = owned
            entity_vectors["shop_jokers"] = self.shop_attention(
                entity_vectors["shop_jokers"], batch.masks["shop_jokers"], owned, om)
        if self.config.investment_relations:
            entity_vectors = self.investment(pooled[0], entity_vectors, batch)
        for group in ENTITY_GROUPS:
            pooled.append(masked_pool(entity_vectors[group], batch.masks[group]))
        context = self.state_encoder(torch.cat(pooled, dim=-1))
        if self.config.reorder_memory:
            history = torch.as_tensor([o.reorder_context for o in observations],
                                      dtype=context.dtype, device=context.device)
            context = context + self.reorder_encoder(history) * (history[:, :1] > 0)
        return StateFeatures(context, entity_vectors, batch.lengths)

    def forward(self, observations: Sequence[EncodedObservation]) -> tuple[StateFeatures, Tensor]:
        features = self.encode(observations)
        return features, self._values(features.context, self.branch_ids(observations))

    def _values(self, context: Tensor, branches: Sequence[int]) -> Tensor:
        if not any(branches):
            return self.critic(context).squeeze(-1)
        if all(branches):
            return self.second_branch.critic(context).squeeze(-1)
        values = context.new_zeros(len(branches))
        for branch, critic in enumerate((self.critic, self.second_branch.critic)):
            indices = torch.tensor([i for i, used in enumerate(branches) if used == branch], device=context.device)
            values = values.index_copy(0, indices, critic(context.index_select(0, indices)).squeeze(-1))
        return values

    def predict_values(self, observations: Sequence[EncodedObservation]) -> Tensor:
        """Also valid on terminal observations with all action masks false."""
        _, values = self(observations)
        return values

    def horizon_logits(self, observations: Sequence[EncodedObservation]) -> Tensor:
        """Training-only H3/H6 prediction. Only the shared representation gets auxiliary gradients."""
        features, values = self(observations)
        return self.horizon_head(torch.cat((features.context, values.detach().unsqueeze(1)), dim=1))

    def _one_path(self, features: StateFeatures, i: int, context: ActionContext,
                  *, deterministic: bool, replay: Decision | None, observation: EncodedObservation, branch: int | None = None,
                  type_exploration: float = 0.0, training_type_temperature: float = 1.0,
                  decoding: DecodingConfig | None = None,
                  decoding_trace: DecodingTrace | None = None,
                  replacement_exploration: ReplacementExploration | None = None) -> tuple[Decision, Tensor, Tensor, Tensor, Tensor]:
        if decoding is not None:
            decoding = decoding.for_observation(observation)
        if replay is not None:
            context.decode(replay)  # stale / illegal action is a caller error
        state = features.context[i]
        if branch is None:
            branch = self.branch_ids([observation])[0]
        actor = self.second_branch if branch else self
        log_probs: list[Tensor] = []
        entropies: list[Tensor] = []
        traced = []

        def pick(logits: Tensor, mask: np.ndarray, supplied: int | None = None,
                 dist: Categorical | None = None, *, factor: str, stop: int | None = None) -> int:
            if dist is None:
                dist = masked_distribution(logits, mask)
            base = dist
            temperature = decoding.temperature(factor) if decoding is not None else (0 if deterministic else 1)
            if decoding is not None:
                dist = tempered_distribution(dist, temperature)
            if supplied is None:
                token = dist.logits.argmax() if temperature == 0 else dist.sample()
            else:
                if not 0 <= supplied < len(mask) or not mask[supplied]:
                    raise ValueError("Replayed choice is illegal under its stored mask")
                token = torch.tensor(supplied, dtype=torch.long, device=state.device)
            log_probs.append(dist.log_prob(token))
            entropies.append(dist.entropy())
            if decoding_trace is not None:
                traced.append((factor, base, dist, int(token), mask, stop))
            return int(token.item())

        type_logits = actor.type_head(state)
        base_types = masked_distribution(type_logits, context.type_mask)
        # Temperature BEFORE mixing with uniform exploration. Keep base_types
        # at T=1 for comparable learned-policy diagnostics.
        training_types = tempered_distribution(base_types, training_type_temperature)
        behavior_types = explore_types(training_types, context.type_mask, type_exploration)
        original_behavior_types = behavior_types
        replacement = replacement_exploration
        if replacement is not None:
            if deterministic or decoding is not None or decoding_trace is not None:
                raise ValueError("Replacement exploration is for stochastic PPO rollout and replay")
            action = replacement.options.action
            targets = replacement.options.targets
            mask = context.entity_mask(action)
            if (action not in (ActionType.SellJoker, ActionType.BuyCard) or mask is None or not targets
                    or len(set(targets)) != len(targets)
                    or not all(0 <= i < len(mask) and mask[i] for i in targets)
                    or not 0 < replacement.probability < 1):
                raise ValueError("Invalid replacement exploration for the stored action context")
            epsilon = replacement.probability
            log_keep = math.log1p(-epsilon)
            behavior_types = Categorical(logits=add_uniform_mass(behavior_types.logits + log_keep, (int(action),), epsilon))
        used_types = (tempered_distribution(behavior_types, decoding.type_temperature)
                      if decoding is not None else behavior_types)
        t = ActionType(pick(type_logits, context.type_mask,
                            None if replay is None else int(replay.action_type), dist=behavior_types, factor="type"))
        action_embedding = actor.action_embedding(torch.tensor(int(t), device=state.device))
        action_context = torch.cat((state, action_embedding), dim=-1)
        entity = None
        selected_entity = state.new_zeros(self.config.embedding_dim)
        em = context.entity_mask(t)
        if em is not None:
            group = context.entity_area(t)
            candidates = features.rows(group, i)
            entity_logits = actor.entity_pointer(action_context, candidates)
            entity_dist = None
            if replacement is not None and t == replacement.options.action:
                # Mix joint (type, entity) probabilities, then normalize within this type.
                base = masked_distribution(entity_logits, em)
                log_joint = base.logits + original_behavior_types.logits[int(t)] + log_keep
                entity_dist = Categorical(logits=add_uniform_mass(log_joint, replacement.options.targets, epsilon))
            entity = pick(entity_logits, em, None if replay is None else replay.entity_target,
                          dist=entity_dist, factor="entity")
            selected_entity = candidates[entity]

        selection = context.selection(t, entity)
        cards = None
        if selection is not None:
            hand = features.rows("hand", i)
            query = torch.tanh(actor.card_initial(torch.cat((action_context, selected_entity), dim=-1)))
            prefix = ()
            hints = None
            if self.config.score_features and t == ActionType.PlayHand:
                from score_features import ScoreHints, RichScoreHints
                if context.token not in self._score_cache:
                    cls = RichScoreHints if self.config.score_jokers else ScoreHints
                    self._score_cache[context.token] = cls(observation, selection)
                    if len(self._score_cache) > 2048:
                        self._score_cache.popitem(last=False)
                self._score_cache.move_to_end(context.token)
                hints = self._score_cache[context.token]
            replay_tokens = None if replay is None else iter((*replay.card_target, selection.stop_index))
            while True:
                logits = torch.cat((actor.card_pointer(query, hand), actor.stop_head(query)), dim=0)
                mask = selection.next_mask(prefix)
                if hints is not None:
                    extra = torch.as_tensor(hints.features(prefix, mask), device=state.device)
                    logits = logits + actor.score_head(torch.cat((query.expand(len(extra), -1), extra), dim=-1)).squeeze(-1)
                # STOP is included during both sampling and action replay.
                token = pick(logits, mask,
                             None if replay_tokens is None else next(replay_tokens), factor="card", stop=selection.stop_index)
                if token == selection.stop_index:
                    cards = prefix
                    break
                prefix = (*prefix, token)
                query = actor.card_recurrent(hand[token], query)
        d = context.make_decision(t, entity_target=entity, card_target=cards)
        if decoding_trace is not None:
            phase = next((p for p in PHASES if observation.arrays["global"][GLOBAL_SCHEMA.index["phase=" + p]] == 1), "unknown")
            decoding_trace.record(phase, t.name, traced)
        return d, torch.stack(log_probs).sum(), torch.stack(entropies).sum(), base_types.probs, used_types.probs

    def _policy_path(self, features, i, state, *, deterministic, replay, branch, **options):
        context = state.actions
        committed = state.committed_shop_buy
        pairs = state.shop_swap_pairs
        if (pairs or committed is not None) and not self.config.shop_swap:
            raise ValueError("Swap metadata requires the compound-action model")
        if committed is not None:
            action = context.make_decision(ActionType.BuyCard, entity_target=committed)
            if replay is not None and replay != action:
                raise ValueError("The recorded decision differs from the committed purchase")
            zero = features.context.new_zeros(())
            mass = features.context.new_zeros(NUM_TYPES)
            mass[int(ActionType.BuyCard)] = 1
            return action, zero, zero, mass, mass
        if not pairs:
            if replay is not None and replay.shop_buy_target is not None:
                raise ValueError("The recorded swap has no legal pair")
            return self._one_path(features, i, context, deterministic=deterministic, replay=replay,
                                  branch=branch, observation=state.observation, **options)

        pair_index = torch.as_tensor(pairs, device=features.context.device)
        sold = features.rows("jokers", i)[pair_index[:, 0]]
        bought = features.rows("shop_jokers", i)[pair_index[:, 1]]
        context_rows = features.context[i].expand(len(pairs), -1)
        scores = self.swap_head(torch.cat((context_rows, sold, bought), dim=-1)).squeeze(-1)
        # A log mean keeps the initial swap probability constant across shops.
        gate_logit = torch.logsumexp(scores, dim=0) - math.log(len(pairs))
        gate = Categorical(logits=torch.stack((torch.zeros_like(gate_logit), gate_logit)))
        decoding = options["decoding"]
        trace = options["decoding_trace"]

        def choose(base, factor, supplied=None):
            temperature = decoding.temperature(factor) if decoding is not None else (0 if deterministic else 1)
            used = tempered_distribution(base, temperature)
            token = supplied if supplied is not None else int((used.logits.argmax() if temperature == 0 else used.sample()).item())
            if trace is not None:
                trace.record("shop", "JokerSwap", [("swap_" + factor, base, used, token,
                                                      np.ones(len(used.logits), dtype=bool), None)])
            return token, used.logits[token], used.entropy(), used.probs

        replay_pair = replay is not None and replay.shop_buy_target is not None
        take_swap, gate_logp, gate_entropy, gate_mass = choose(gate, "type", int(replay_pair) if replay is not None else None)
        if take_swap:
            if replay_pair:
                context.decode(replay)
                if replay.action_type != ActionType.SellJoker or (replay.entity_target, replay.shop_buy_target) not in pairs:
                    raise ValueError("Illegal compound swap in PPO replay")
            index = pairs.index((replay.entity_target, replay.shop_buy_target)) if replay_pair else None
            chosen, logp, entropy, _ = choose(Categorical(logits=scores), "entity", index)
            seller, buyer = pairs[chosen]
            primitive = context.make_decision(ActionType.SellJoker, entity_target=seller)
            action = replace(primitive, shop_buy_target=buyer)
            logits = self.second_branch.type_head(features.context[i])
            base = masked_distribution(logits, context.type_mask)
            training = tempered_distribution(base, options["training_type_temperature"])
            behavior = explore_types(training, context.type_mask, options["type_exploration"])
            if decoding is not None:
                behavior = tempered_distribution(behavior, decoding.type_temperature)
            base_probs, used_probs = base.probs, behavior.probs
        else:
            action, logp, entropy, base_probs, used_probs = self._one_path(
                features, i, context, deterministic=deterministic, replay=replay,
                branch=branch, observation=state.observation, **options)
        swap_as_sale = torch.zeros_like(base_probs)
        swap_as_sale[int(ActionType.SellJoker)] = 1
        return (action, gate_logp + logp, gate_entropy + entropy,
                gate.probs[0] * base_probs + gate.probs[1] * swap_as_sale,
                gate_mass[0] * used_probs + gate_mass[1] * swap_as_sale)

    def _paths(self, states: Sequence[DecisionState], *, deterministic: bool = False,
               replay: Sequence[Decision] | None = None, type_exploration: float = 0.0,
               outside_shop_exploration: float | None = None, shop_type_temperature: float = 1.0,
               decoding: DecodingConfig | None = None,
               decoding_trace: DecodingTrace | None = None) -> PolicyOutput:
        if not 0 < shop_type_temperature < float("inf"):
            raise ValueError("Shop training type temperature must be finite and positive")
        if shop_type_temperature != 1 and deterministic:
            raise ValueError("Shop training temperature requires stochastic rollout or replay")
        if decoding is not None or decoding_trace is not None:
            if self.training or replay is not None or type_exploration or outside_shop_exploration not in (None, 0) or shop_type_temperature != 1:
                raise ValueError("Decoding controls/trace require frozen evaluation without training exploration")
            if decoding is not None and deterministic:
                raise ValueError("Use factor temperatures OR deterministic=True")
        if replay is not None and len(replay) != len(states):
            raise ValueError("One decision is required per state")
        observations = [s.observation for s in states]
        branches = self.branch_ids(observations)
        features = self.encode(observations)
        values = self._values(features.context, branches)
        shop_index = GLOBAL_SCHEMA.index["phase=shop"]
        # The same recorded observation determines the floor in rollout and PPO replay.
        def is_shop(state):
            return state.observation.arrays["global"][shop_index] == 1
        def epsilon(state):
            if outside_shop_exploration is None or is_shop(state):
                return type_exploration
            return outside_shop_exploration
        paths = [self._policy_path(features, i, state, deterministic=deterministic, branch=branches[i],
                                replay=None if replay is None else replay[i],
                                type_exploration=epsilon(state),
                                training_type_temperature=shop_type_temperature if is_shop(state) else 1.0,
                                decoding=decoding,
                                decoding_trace=decoding_trace, replacement_exploration=state.replacement_exploration)
                 for i, state in enumerate(states)]
        return PolicyOutput(tuple(p[0] for p in paths), torch.stack([p[1] for p in paths]), values,
                            torch.stack([p[2] for p in paths]), torch.stack([p[3] for p in paths]),
                            torch.stack([p[4] for p in paths]))

    @torch.no_grad()
    def act(self, states: Sequence[DecisionState], *, deterministic: bool = False,
            type_exploration: float = 0.0, outside_shop_exploration: float | None = None,
            shop_type_temperature: float = 1.0,
            decoding: DecodingConfig | None = None, decoding_trace: DecodingTrace | None = None) -> PolicyOutput:
        """Sample or greedily choose a complete legal action per state for rollout."""
        return self._paths(states, deterministic=deterministic, type_exploration=type_exploration,
                           outside_shop_exploration=outside_shop_exploration, shop_type_temperature=shop_type_temperature, decoding=decoding,
                           decoding_trace=decoding_trace)

    def evaluate_actions(self, states: Sequence[DecisionState], decisions: Sequence[Decision], *,
                         type_exploration: float = 0.0, outside_shop_exploration: float | None = None,
                         shop_type_temperature: float = 1.0) -> PolicyOutput:
        """Differentiable teacher-forced replay of exactly the recorded decisions."""
        return self._paths(states, replay=decisions, type_exploration=type_exploration,
                           outside_shop_exploration=outside_shop_exploration, shop_type_temperature=shop_type_temperature)
