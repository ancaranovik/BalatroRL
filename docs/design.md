# Design and reproduction

## Environment and policy

- [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro) is the external simulator. The recorded runs use version 0.3.1, upstream commit `fcce8972086fa7e3723d8b71f6e64f0a4898427c`. Balatro is a separate game by LocalThunk.
- `public-v2` builds the observation and action mask from Player View. Ordered hand and Joker rows preserve position. The visible deck representation groups equivalent cards by multiplicity. The actor selects an action type and, where needed, an entity or a bounded card subset. [Observation spec](specs/OBSERVATION_SPEC.md) · [Action spec](specs/ACTION_SPEC.md)
- The selected Shop Credit checkpoint has 956,756 parameters. It shares the state and entity encoders and routes actor and critic decisions by public phase. PPO uses a joint action log probability, clipped policy loss, value loss, conditional entropy, gradient clipping, and termination-aware GAE. Shop Credit accumulates the intervening discounted rewards and bootstraps across the gap between shop decisions. [Model spec](specs/MODEL_SPEC.md) · [Training spec](specs/TRAINING_SPEC.md) · [Reward spec](specs/REWARD_SPEC.md)
- The offline midgame critic scores legal sell-one/buy-one pairs from public shop features. The surrounding PPO checkpoint is frozen in the full-game shop A/B. The existing PPO controls ordinary shop actions and gameplay. [Critic implementation](../balatro-ai/shop_swap_critic.py) · [Shop evaluator](../balatro-ai/evaluate_shop_swap_critic.py)

## Paired evaluation and search

```mermaid
flowchart TD
    seed["Fixed seed and frozen weights"] --> prefix["Play the common prefix"]
    prefix --> control["Control continues with PPO"]
    prefix --> search["Candidate applies lookahead in the selected blinds"]
    view["Public Player View at the decision"] --> worlds["Sample 16 independent synthetic worlds"]
    worlds --> search
    control --> result["Pair outcomes by seed"]
    search --> result
    result --> endpoints["Ante reach, engine-confirmed wins, and uncertainty"]
```

The lookahead policy proposes up to eight legal play or discard actions using PPO. It evaluates each candidate under the same 16 synthetic worlds and chooses by blind clear rate, with score progress used to break close results. The worlds are built from public inputs with independent randomness. When a state cannot be reconstructed reliably, the policy uses the greedy PPO action. Engine state and the actual draw order are used to execute and score the selected action in the real branch. The planner receives Player View, the encoded state, and public action history. [World construction](../balatro-ai/public_blind_world.py) · [Planner](../balatro-ai/blind_lookahead_public.py)

The full-game A/B enables lookahead only at Boss Ante 4 and Boss Ante 5 in the candidate arm. The two arms start the first eligible boss from the same state, then play their own continuations. The primary result is the engine's `won` flag across all matched seeds. The Ante 6 pilot instead compares adding search to Small, Big, and Boss Ante 6 against the earlier Boss 4–5 configuration. [Full-game runner](../balatro-ai/run_boss_lookahead_full_ab.py) · [Ante 6 runner](../balatro-ai/run_ante6_lookahead_pilot.py)

## Information boundaries

Early development experiments included a simulator oracle and counterfactual variants with access to private state. Their results are marked as historical diagnostics in the results ledger. The later `public-v2` track builds action masks from player-observable data. Lookahead v1 used a true game seed in the world-generation tag. That version was retired. V2/v3 generate worlds independently and test that changing the actual seed and hidden order leaves a decision invariant when its public inputs match. The synthetic world builder is approximate, particularly when card identities are obscured. [Observation spec](specs/OBSERVATION_SPEC.md) · [Replay spec](specs/REPLAY_SPEC.md)

## Reproducing the studies

The [quick start](../README.md#run-it-locally) trains a new checkpoint from scratch. For the frozen historical comparisons, the runners expect the original artifacts under `balatro-ai/runs/`, including the checkpoint, critic, and manifests they check by hash. The main artifacts are listed below. Raw game records, checkpoints, and workstation logs are kept outside this source checkout.

| Artifact | Expected path under `balatro-ai/runs/` |
| --- | --- |
| Frozen Shop Credit PPO | `b44_shop_credit_1m/shop_credit/step_001000000.pt` |
| Midgame Joker-swap critic | `shop_swap_critic_v1/critics.pt` |
| Public lookahead v3 protocol | `blind_lookahead_public_v3/protocol.json` |
| Positive Boss 4–5 pilot inputs | `blind_lookahead_boss_pilot_v1/protocol.json` and `report.json`, plus its archived runner under `source/` |
| Full-game reference for the Ante 6 pilot | `blind_lookahead_boss_full_ab_v1/protocol.json` and `report.json`, plus the Ante 6 replay audit report |

Frozen PPO SHA-256 `7914297ea859444284b28b8bcf2477d74087509914de35534d7efffae1412248`

Frozen critic SHA-256 `1de82a26b270f1009c04bb4488187f0106f19fd6aeca636ced1bd2b0c8ed9bd7`

The [report index](../results/index.json) lists the original artifact paths and hashes. The checked-in [aggregate reports](../results/reports/) retain metrics and uncertainty while excluding raw per-game arrays and machine-specific paths. Each resumable runner saves completed pairs independently and checks its frozen manifest on resume.
