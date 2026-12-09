# Observation contract — player-onehot-v1

## Scope and flow

`Game.player_view(key)` / `BalatroGymnasiumEnv.player_view()` → `encode_observation(view)` → named NumPy float32 arrays → future actor-critic. Use a stable private view key for each episode when calling `Game.player_view(key)` directly. Keep Jackdaw 0.3.1 pinned. The encoder has no access to the game engine, RNG state, action table, or snapshots. It does not calculate strategies or scores.

The feature columns and their exact order are defined by `SCHEMAS` in `observation_encoder.py`. All model weights must be associated with the encoder version and Jackdaw version. A schema change requires retraining or an explicit migration.

## Feature map

| Group | Shape | Encoded information |
|---|---|---|
| `global` | `(443,)` | Phase, deck and stake, current and previous hand types, blind ID and target, money, chips, hands/discards, capacity, economy, shop and pack status, visible Joker targets, last score, tags, vouchers, consumable usage |
| `hand`, `play` | `(N, 107)` each | Rank, suit, enhancement, edition, seal, face-down/debuff/forced/shaking, current position, separate numeric ability fields |
| `deck` | `(K, 47)` | Unique visible card signatures with rank/suit/enhancement/edition/seal/permanent chips, total count, remaining count |
| `jokers`, `consumables` | `(N, 407)` each | Item identity, item type, rarity, card attributes, position, cost, sell value, stickers and current numeric ability state |
| `shop_jokers`, `shop_vouchers`, `shop_boosters` | `(N, 407)` each | Same item representation; separate shop areas preserve action targets |
| `pack` | `(N, 407)` | Mixed cards and items in booster packs |
| `hands` | `(12, 20)` | Hand type, level, chips, mult, played count, count played this round, visibility |
| `blinds` | `(3, 85)` | Small/Big/Boss, identity, target chips, skip tag, orbital hand, current state |

`N` is the actual size of each area; `K` is the number of distinct visible card signatures in the deck. Empty areas have zero rows. No truncation to 8 hand cards, 5 jokers, 2 consumables, or a fixed deck size. Future batching will pad per batch and mask the padding, not remove cards.

## Encoding rules

1. Categorical attribute: one-hot; exactly one 1 per block. `<none>` is a known absent or inapplicable attribute; `<unknown>` means concealed or unrecognized. Example: `seal=Red` and `seal=<none>` are different columns.
2. Boolean attribute: 0 or 1. For example `debuff`, `forced`, `shaking`, `eternal`, `rental`.
3. Numeric attribute: `x / scale` for small counts/positions; `sign(x) * log1p(abs(x)) / log1p(scale)` for money, scores, mult, and large dynamic values. Reference scales are not limits; e.g. nine cards gives `hand_size = 9/8`. Very large/infinite special values are made finite. Missing numeric attributes encode zero.
4. Multihot flags: one independent boolean per owned voucher, tag, and played hand type under The Eye. Tag and consumable usage counts are also encoded numerically.
5. Joker effects: one-hot identity based on all 150 Joker catalog entries, edition, rarity, stickers, and separate numeric fields, including `ability.mult`, `ability.x_mult`, and named `extra.*` fields. These are current visible state values, not a hand-coded policy or all possible future effects. Static Joker semantics can be learned from identity and reward. Display text such as Loyalty Card's `5 remaining` is converted to a count.
6. Card order: hand/joker/shop/pack row indices preserve current left-to-right order, with position encoded separately. Display-card IDs are deliberately excluded from tensors. Later action decoding may use the row index (and IDs as bookkeeping only).
7. Deck: a multiset, not a sequence. Group identical visible signatures and preserve multiplicity; each signature carries both `total_count / 52` and `remaining_count / 52`. Cards in the hand are not counted as drawable in normal rounds. Under face-down Boss Blind mechanics, `remaining` follows the player's visible deck display and may include unknown face-down cards; do not infer the next draw or true hidden composition.

## Example

```python
from jackdaw.core import GameBuilder
from observation_encoder import encode_observation, CARD_SCHEMA

game = (GameBuilder(seed="DEMO").select_blind()
        .card("H_A", enhancement="m_glass", seal="Red").build())
view = game.player_view(12345)  # fixed demo key only; private per episode in training
obs = encode_observation(view)
print(obs.shapes)
print(obs.arrays["hand"][:, CARD_SCHEMA.index["seal=Red"]])
```

The engine updates the player view on every move. The agent must call the encoder again after every action; it should not cache stale levels, hand capacity, costs or deck counts. The optional complete `last_play` scoring trace remains for debugging rather than model input in v1.

## Limits and next step

This is an untrained observation contract, not a trained bot. The encoder intentionally does not reproduce every possible contextual Joker interaction as a derived feature. Raw view generation, dictionary encoding and one-hot width must be benchmarked under the planned rollout workload before large-scale PPO; future experiments may replace categorical blocks with embeddings. Phase 3 builds factored actions and masks that align directly with these entity rows, including target-area and card-count constraints.
