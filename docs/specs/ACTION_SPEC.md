# Action contract — factored-pointer-v1

## Objective

The main agent never uses the flat `Discrete(500)` Gym table or samples card combinations. It selects an action type and the actual target rows in the current one-hot observation. `FactoredEnvironment` holds a Jackdaw `BalatroEnvironment(DirectAdapter)` and calls its factored `step()` directly.

## Action dictionary

| ID | Action | Entity target (observation array) | Hand selection |
|---:|---|---|---|
| 0 | PlayHand | — | 1–5 |
| 1 | Discard | — | 1–5 |
| 2 | SelectBlind | — | — |
| 3 | SkipBlind | — | — |
| 4 | CashOut | — | — |
| 5 | Reroll | — | — |
| 6 | NextRound | — | — |
| 7 | SkipPack | — | — |
| 8 | BuyCard | `shop_jokers` | — |
| 9 | SellJoker | `jokers` | — |
| 10 | SellConsumable | `consumables` | — |
| 11 | UseConsumable | `consumables` | depends on item |
| 12 | RedeemVoucher | `shop_vouchers` | — |
| 13 | OpenBooster | `shop_boosters` | — |
| 14 | PickPackCard | `pack` | depends on item |
| 15 | SwapJokersLeft | `jokers` | — |
| 16 | SwapJokersRight | `jokers` | — |
| 17 | SwapHandLeft | `hand` | — |
| 18 | SwapHandRight | `hand` | — |
| 19 | SortHandRank | — | — |
| 20 | SortHandSuit | — | — |
| 21 | RerollBoss | — | — |
| 22 | BuyAndUse | `shop_jokers` | — |

All indices are zero-based and local to their target arrays. `shop_jokers` is Jackdaw's name for the ordinary shop-card area, which can include consumables. It is not concatenated with vouchers or boosters.

## Decision flow

1. Policy gets current `DecisionState`: encoded observation and `ActionContext`.
2. Masked categorical distribution over 23 action types.
3. If the action takes an entity, pointer distribution over the corresponding entity rows, with that type's `entity_mask`.
4. If it takes hand cards, repeatedly sample from `CardSelection.next_mask(prefix)`. This has length actual `N_hand + 1`: N card slots and one STOP slot at index N. STOP is an internal policy token, not a Jackdaw action.
5. `make_decision(...)` validates the complete choice and binds it to the current observation token.
6. `FactoredEnvironment.step()` decodes to `FactoredAction`, lets Jackdaw apply the move, and produces a new decision state.

## Card-selection rules

- A selected subset is represented by *strictly ascending current hand positions*. E.g. (0, 2, 5), STOP. The order comes from the visible left-to-right hand, not arbitrary slot IDs. No duplicate selection or permutation duplicates.
- Bounds depend on the chosen action/consumable: Play/Discard 1–5, Death exactly 2, Strength 1–2, Planet no target. Preserve the forced card under Cerulean Bell.
- `next_mask` removes both immediately invalid choices and prefixes with no possible legal completion. STOP is masked until minimum count is reached and the forced card, if any, is included. At maximum length, only STOP is available.
- Aura's target metadata is incomplete in Jackdaw 0.3.1. The interface explicitly restricts it to one editionless card. It uses `Game.check()` only for legality (no outcome or score returned to policy), including when Aura is in a pack. As with Jackdaw's own exact action masks, legal usability may reflect hidden fields of a face-down card. No hidden identity or RNG is passed to the network.
- The maximum of five selected hand cards is a game rule, not a five-card hand capacity. Larger hands remain fully selectable.
- To change the physical scoring order, the agent can use SwapHandLeft/Right or joker swaps first, as in the game. Selecting cards in a different pointer order is not a reorder command.

Example: for eight cards there are 218 valid PlayHand subsets and 218 Discard subsets. For twelve cards there are 1,585 of each; every legal subset has exactly one ascending pointer path. No combination list must be generated at runtime by the agent.

## PPO integration (next phase)

The full action log probability is the sum of the chosen action-type log probability, entity log probability (when applicable), and every pointer token's log probability including STOP (when applicable). The actor must recompute the same conditional masks and replay the same choices during PPO updates. Only the complete environment action counts as one environment timestep. STOP contributes log probability when sampled; a forced single choice has log probability zero. Store the masks/selection specs and the variable entity rows for each rollout transition; do not recompute from a newer game state.

## Example

```python
from jackdaw.env import ActionType
from factored_environment import FactoredEnvironment

env = FactoredEnvironment()
s = env.reset(seed="DEMO")
s = env.step(s.actions.make_decision(ActionType.SelectBlind)).state
spec = s.actions.selection(ActionType.PlayHand)
print(spec.next_mask(()))
decision = s.actions.make_decision(ActionType.PlayHand, card_target=(0, 2))
result = env.step(decision)
print(result.state.observation.shapes)
```

`Decision` tokens prevent using stale indices after actions or across environments. Decision state contains no mutable engine game, seed, snapshot, or lookahead. Masks are read-only; on a terminal/truncated state no action is offered. A refused action raises, instead of silently selecting a different action. The environment applies the existing cap on consecutive free moves to prevent sort/swap loops, currently 10 by default. Phase 5 adds reward using the private transition; see `REWARD_SPEC.md`. No training is implemented yet.

The hierarchical random policy samples legal types, targets, and pointer choices. It is a smoke-test lower baseline, not uniform over the set of complete actions and not a strategic agent. All 23 action types have executable integration fixtures. Live BalatroBot has a narrower legal action set (notably some simulator-only actions); deployment must honor its adapter's masks and be validated separately.
