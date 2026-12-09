# Actor-Critic network — entity-mlp-pointer-ac-v1

The network uses PyTorch CPU and our existing `player-onehot-v1` observation and `factored-pointer-v1` action contracts. No change to Jackdaw. No PPO optimizer, rewards or training in Phase 4.

## Architecture

| Part | Architecture |
|---|---|
| Global encoder | 443 → 128 ReLU → 64 ReLU |
| Card encoder (shared hand/play) | 107 → 128 ReLU → 64 ReLU per card |
| Item encoder (shared Joker/consumable/shop/pack) | 407 → 128 ReLU → 64 ReLU per entity |
| Deck encoder | 47 → 128 ReLU → 64 ReLU per deck signature |
| Hand level encoder | 20 → 128 ReLU → 64 ReLU per poker hand |
| Blind encoder | 85 → 128 ReLU → 64 ReLU per blind |
| Area pooling | Masked mean, max, log(1 + count) separately for each area |
| Shared state | Concatenated global and 11 pooled areas → 256 ReLU → 128 ReLU |
| Type head | 128 → 23 masked logits |
| Action type embedding | 32 dimensions |
| Entity pointer | Query from state + action embedding; score each valid entity row |
| Card pointer | Query conditioned on state, action, and optional target entity; GRUCell updates query after every selected card |
| STOP head | 128 → 1 logit, appended to the current hand's card logits |
| Critic | 128 → 64 ReLU → 1 unconstrained value |

Padding only occurs within a batch; there is no fixed entity count cap. No positional sorting is applied to hand or Joker rows; their existing position features and row order are retained. The actor scores actual rows, not fixed action IDs. MLP pooling is a deliberately inexpensive baseline; attention can be investigated later.

## Action probability

For a complete action with type `t`, optional entity `e`, card sequence and STOP `c_1...c_k, STOP`:

```
log pi(a|s) = log pi(t|s)
            + log pi(e|s,t)                 # only if an entity is required
            + sum log pi(c_i|s,t,e,prefix)  # only for card-targeting actions, includes STOP
```

Ascending card indices guarantee a unique sequence for every legal subset. The same prefix masks and distributions are used by both `act()` and `evaluate_actions()`. A masked choice has zero probability; a single forced choice has log probability zero. Greedy inference uses the most probable choice at each conditional head (not necessarily the MAP complete action). Critic-only forward is available on terminal observations for bootstrapping, while actor sampling is not.

The sum of conditional entropies along the sampled or recorded path is exposed as `path_entropies`. It is a path-dependent entropy estimate, not an exact enumeration of the joint policy entropy. PPO implementation must account for this distinction when selecting an entropy regularizer.

## Interfaces for later PPO

```python
import torch
from actor_critic import FactoredActorCritic
from factored_environment import FactoredEnvironment

torch.set_num_threads(1)
env = FactoredEnvironment()
model = FactoredActorCritic()
s = env.reset(seed="DEMO")
rollout = model.act([s])  # no gradients
result = env.step(rollout.decisions[0])
replay = model.evaluate_actions([s], rollout.decisions)  # differentiable
print(rollout.log_probs, replay.log_probs, replay.values)
```

Store the original decision state, complete decision, old joint log probability and value in the rollout buffer; no engine state or new masks needed for the update. Future model checkpoints should include model configuration, model/encoder/action versions, Jackdaw version, and optimizer/training state where applicable.

## Validation

The Phase 4 test suite checks dynamic batching, padding invariance, legality, joint normalization by enumerating all 218 PlayHand subsets, action replay, gradient propagation, state-dict roundtrip, forced cards and untrained neural-agent rollouts. These validate the network contract; they do not establish playing quality or PPO performance.

## B3.0 — residual relation attention (optional)

`--variant score-jokers-attention` adds two four-head, dropout-free attention
modules on the existing 64-dimensional item embeddings, before pooling:

- Owned Joker self-attention: each owned Joker queries the ordered visible
  owned Joker set (including itself).
- Shop cross-attention: each shop item in `shop_jokers` queries the updated
  owned Joker set. Empty sets contribute no residual.

The original Joker position features, ordering, action masks and all other
entity encoders are unchanged. Residual output projections initialize at zero,
so upgrading B2 gives identical initial context, actor probabilities and
critic values. New parameters learn from the same PPO objective, without
handcrafted synergy ratings, potential, auxiliary objectives or extra
observations. Attention operates within a game only, with masked padding;
there is no access to private draws, seeds or other environments.

The model version is `entity-mlp-pointer-residual-attention-v1`. Legacy
checkpoints default to `relation_attention=false`. B2-to-B3 forks preserve
the existing parameter objects, Adam state, training counters and RNG; the
new attention parameters are appended to the existing optimizer group.
This is an architecture ablation, not a reward or curriculum change. See
`attention_tests.py` for zero-residual parity, gradients, empty masks,
batching and checkpoint/fork/resume checks.
### Optional B3.0-E4 reorder context

The `score-jokers-attention-reorder-memory` variant adds five visible-history
statistics (see ABLATION_SPEC.md) through a 5 → 32 → state_dim residual MLP
with Tanh activation and zero-initialized final projection. Its contribution
is zero outside a consecutive free-move streak. Existing observations,
action masks, heads and reward contracts remain compatible; legacy variants
ignore the side input. Checkpoints use a distinct model version; replays
store the history separately from the legacy array hash.

## B3.1 - visible investment relations

`score-jokers-attention-reorder-memory-investment` retains B3.0 and E4, then
adds a shared four-head cross-attention over item queries and all visible
entity areas plus the global context token. Trainable area embeddings are
used inside this branch only. The combined residual is applied to the six
existing item areas before pooling and pointer selection. Padding is masked;
the global context guarantees at least one valid key. A Planet additionally
links to its exact target hand row (including level, Chips, Mult and usage),
plus the public per-level increments from the versioned game rules. Unknown,
concealed or unmatched items receive no direct Planet residual. No values
are inferred from private game state. Both new output projections start at
zero, preserving pre-fork policy and critic behavior. Only existing encoded
arrays and immutable public rules are used, so replay observations remain
compatible and the new architecture has a distinct model version. See
`investment_relations_tests.py` for factual links, masking, zero-residual
parity, gradients, checkpoint migration and replay likelihood consistency.

## B3.5: inference-only factor decoding

`FactoredActorCritic.act(..., decoding=DecodingConfig(t, e, c))` independently
selects local greedy (`T=0`) or temperature sampling (`T>0`) for action type,
entity pointer, and autoregressive card/STOP tokens. This changes inference
selection only: no new parameters, model versions, observations, reward,
ranking, curriculum or PPO behavior. Leave `decoding=None` for the original
API. `evaluate_actions` continues to use the original PPO distributions.
Optional `decoding_trace=DecodingTrace()` records conditional uncertainty and
decoding choices. These controls require `eval()` and no training exploration.
See EVALUATION_SPEC.md and `decoding_tests.py` for semantics and parity checks.
