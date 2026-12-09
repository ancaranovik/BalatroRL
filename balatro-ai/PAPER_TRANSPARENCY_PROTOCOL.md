# Balatro AI — research integrity gate (2026-11-25)

> Historical protocol written before the public-world planner and its paired evaluations. Current boundaries and results are described in the [design notes](../docs/design.md) and [results](../docs/results.md).

Original audit status: **proposed strict public-information protocol; audit found a mask
counterexample.** Subsequent B4.0-P implementation and fresh smoke are recorded
in `B40P_ANALYSIS.md`, with the preregistered B4.1 diagnostic gate in
`B40P_B41_PROTOCOL.md`. The original observations below refer to the legacy
interface and remain historical evidence, not current public-v1 failures.
This document records findings, not a claim of competitive performance or a
completed independent test. Preserve all past runs, logs and checkpoints.

## 1. Research question and information contract

Can a neural policy trained through ordinary interaction with a
single-player Balatro simulator win full Ante-8 games on unseen Red Deck /
White Stake seeds with a rate above 33%, without access to concealed game
information or manually prescribed investment choices?

Use the pinned Jackdaw 0.3.1 simulator. Define the public interaction interface
explicitly: visible current state, publicly inspectable deck composition,
public action/observation history, game rules, and the policy's independent RNG.
An ordinary trajectory's realized rewards, next observations and final result
are valid training signals. Knowing a target episode's future RNG at a decision
point is not. No hidden seed, ordered draw pile, face-down identities, seed-linked
future shops or private engine snapshot may reach the policy or its teacher.
Publish the feature and reward specifications, including hand-scoring estimates,
reward shaping, action legality and approximations. Do not claim zero human
knowledge: existing features include public rule knowledge.

Formal test: for two hidden states consistent with the same public history,
the policy input and action distribution (for a fixed policy RNG) must be
identical. An action mask is part of the input, not exempt from this test.
An engine-provided legality oracle is a different information contract; it can
be reported with that qualification but cannot silently count as strictly
public-only. Successful finite probes are necessary checks, not proof of all
possible states or all training data paths.

## 2. Checkpoint and experiment provenance

| Lineage | Known information access | Proposed role |
| --- | --- | --- |
| B3.7 +500k, step 1534240 | Ordinary PPO, CF coefficient zero in lineage; public feature encoding plus existing simulator-derived legality masks | Non-CF baseline candidate, NOT yet certified strict public-only |
| B3.16 +235k, step 1769760 | Auxiliary counterfactual preference labels from exact simulator snapshots and terminal suffix returns | Privileged-training comparison |
| B3.19 Identity, step 1872160 | Inherits B3.16 weights and optimizer; CF coefficient zero in own continuation, does not erase prior privileged labels | Privileged-training/public-observation-plus-mask comparison |
| B4.0 offline teacher | Retains best full suffix using actual hidden RNG; no student update | Explicitly privileged hindsight reference only |

References: `CONSOLIDATED_500K.md`, `B315_TRAINING.md`, `B316_TRAINING.md`,
`B316_LONG_ANALYSIS.md`, `B319_ANALYSIS.md`, `B400_PROTOCOL.md`,
`B400_ANALYSIS.md`, `EXPERT_ITERATION_REVIEW.md`. The B4.0 pilot gave 13.083
vs 17.708 mean blinds, 0/24 wins for each arm, with 135,979 additional simulation
actions. This is evidence of possible improvement under privileged search, not
a fair policy win rate or a certified upper bound on optimal play.

Checkpoint SHA256 values read on 2026-11-25 (match previous recorded values):

- `runs/consolidated_b37_500k/step_001534240.pt`:
  `8ba3141d4bb79d51a7ec1396a7025a240587ea2c946e2936eb0fa2a1eb0bb387`
- `runs/compare_b319_identity/step_001872160.pt`:
  `9536c9641f235a14b7d34c8fe6de0252cc49af7c8d4fb71b589867672b8ef265`

For a paper claiming strict public-only **training and inference**, a final
model should be trained from scratch after fixing/auditing the interface, or
use a fully audited ancestor. Changing the mask only at evaluation does not
certify historical training. Reusing B3.7 for development is acceptable if
labeled as such. Never include privileged teacher tapes as strict training data.

## 3. Reproducible information-boundary probe

From `the repository root`:

```powershell
.\.venv\Scripts\python.exe balatro-ai\audit_public_information.py
```

Seven synthetic paired fixtures, no training. For each pair, private snapshots
differed and raw `player_view(321)` and every encoded array were identical.
The result compares all type/entity/card selection masks (ignores ephemeral
context token). Results at current implementation:

| Perturbation | Public view identical | Encoded observations identical | Masks identical |
| --- | --- | --- | --- |
| Hand RNG stream | Yes | Yes | Yes |
| Hand draw-pile order | Yes | Yes | Yes |
| Shop RNG stream | Yes | Yes | Yes |
| Shop draw-pile order | Yes | Yes | Yes |
| Pack RNG stream | Yes | Yes | Yes |
| Pack draw-pile order | Yes | Yes | Yes |
| Swap two concealed hand cards, one Foil, with Aura in inventory | Yes | Yes | **No** |

The Aura synthetic fixture swaps full concealed card contents, preserving
public deck multiset, face-down positions and opaque IDs. Its card-target mask
changes from `[1,1,1,1,1,1,1,1,0]` to `[0,1,1,1,1,1,1,1,1]`.
`action_interface.py` probes `game.check()` per Aura candidate; the actual
edition is private when a card is face down. This is a counterexample to the
strict raw-player-view contract. The program exits nonzero intentionally.
It does NOT establish that a trained policy ever exploited this channel, that
it changes empirical win rate, or that the original game's UI cannot itself
expose related affordances. A separate natural-state and game-UI investigation
is needed. Avoid extrapolating six successful finite probes to a global guarantee.

Before a strict run: define observable legality; remove private-state-based
target distinctions (e.g. conservatively exclude ambiguous face-down targets,
or implement public action attempts/refusals with an explicitly defined
interface). The former changes available actions, the latter may open a new
observation channel; document the choice and verify legality. Audit generic
engine masks, Joker restrictions, forced selections, boss effects, packs,
derived features, reorder caches and teacher data paths, including reachable
face-down states. Test identical conditional action distributions, and replay
normal actions to catch new invalid decisions. Do not simply remove all masks.

## 4. Teacher design decision

`jackdaw.player_view/1` omits hidden state by design (see Jackdaw snapshot schema
and `crates/jackdaw-core/src/player_view.rs`). `Game.from_dict()` recreates a
complete engine snapshot, including actual RNG, hidden identities/order and
other private state. `Game.new()` samples a new run; it does not reconstruct a
visited state from public observations. No verified public-only reconstruction
API was found in the pinned version. Resampling policy sampling RNG or changing
only the engine RNG in a clone is insufficient.

Two legitimate candidates:

1. **Independent complete-game self-generated demonstrations** (recommended
   next feasibility experiment after mask gate): run a frozen policy or policy
   portfolio from Ante 1 on independent training-only seeds, with exploration.
   No resets to choose alternative actions on the same hidden future. After each
   ordinary trajectory completes, retain successful trajectories and record all
   attempted episodes and budget. Compare a small imitation update against
   equal-budget ordinary PPO and then fresh games, if sufficient success examples
   exist. Report failure to collect data as a valid negative result. Exact B4.0
   tapes are excluded. This is self-generated imitation, not pure PPO.
2. **Public-belief planning** (research direction): construct a distribution
   over plausible hidden states using only public history and game rules, with
   independent randomness; alternatively learn a public transition model from
   ordinary trajectories. Compare actions by expected rollout outcomes across
   independently sampled plausible futures, choose one action and re-observe the
   real environment. Never initialize the teacher from the target's true private
   snapshot. Need explicit posterior/reconstruction validation, not just an RNG
   replacement. No such implementation has been validated today.

The existing B4.0 oracle stays diagnostic; do not advance its exact-RNG variant
to the main experiment. Do not label privileged-training models pure self-play.

## 5. Proposed evaluation and publication protocol

- Declare the principal endpoint before experiments: engine-confirmed full
  game `won` (Boss Ante 8 defeated), Red Deck / White Stake, all start at Ante 1.
  Count timeouts/truncations as nonwins. Mean blinds, conditional Ante survival,
  money, action loops and synergy measures are secondary diagnostics.
- Separate training, development/validation (including all past evaluation
  panels), diagnostic/oracle and untouched final test game seeds. Freeze seed
  generation/split manifest, checkpoint-selection rule, decoder, budgets,
  time limit and test analysis before opening final results. No test-seed reuse
  for hyperparameter selection, teacher data or restarting bad games.
- Use independent game seeds as sampling units; repeated decoder RNGs on a
  seed are clustered, not independent games. Report wins/attempts, Wilson 95%
  interval for one attempt per independent seed, paired differences and
  seed-cluster bootstrap for paired/multiple-RNG results. Distinguish observed
  win fraction >33% from a lower confidence bound above 33%. Choose final
  sample size and report all independent training seeds (prefer at least 3
  feasible replicates); no best-run-only result. 1,000 independent test games
  is an illustrative planning target, not an executed or locked sample size.
- Match comparison game seeds and action/search budgets, report total ordinary
  and simulated auxiliary interactions, compute, wall time and parameters.
  Separate PPO-only, public teacher + PPO, and privileged comparisons. No
  oracle action selection during main evaluation. Document all exclusions.
- Preserve provenance (code version, package lock, source checkpoints and
  hashes, RNG protocol, configs, logs, negative results, replays). Publish
  enough to reproduce the setup, subject to software licenses. Verify simulator
  mechanics against the actual game on representative cases; without that
  validation, describe results as **Jackdaw-simulated Balatro**, not official
  game performance. Training data and teacher information access must be stated.

## 6. Next gate (no new training yet)

Choose and implement strict public legality semantics, extend paired audits to
reachable boss/consumable/pack cases, and run regression tests. Establish a
clean ancestry plan. Only then evaluate whether independent full-game
demonstration collection is viable, using training-only seeds and a
predeclared attempt budget. Do not begin a large training run before this gate.
