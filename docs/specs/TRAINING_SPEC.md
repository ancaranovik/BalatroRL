# Phase 6 — factored PPO v1

## Overview

The trainer uses our Player View encoder, `FactoredEnvironment`, configurable reward, and PyTorch actor-critic. It does not use SB3, the 500-slot table or private game state. A rollout transition is one complete game action, not one pointer token.

1. Run independent environments in a synchronous batch. Sample the actor once for all current states, then step each environment.
2. Save each original decision state (including masks), complete factored decision, old joint log probability, critic value, reward and termination flags. Never reconstruct an old mask from a later engine state.
3. Compute GAE, normalize advantages over the rollout, and shuffle transitions into minibatches.
4. Recompute the entire recorded action's probability with the same conditional selection paths, update actor and critic, then collect a fresh rollout. No replay of stale policy data across updates.

## GAE and bootstrap

For step t, delta = r + gamma * (1 - terminated) * V(next) - V(current).

Advantage = delta + gamma * lambda * (1 - done) * next_advantage, where done = terminated OR truncated. A true game termination gets zero bootstrap; a time-limit truncation uses the critic at the final observation BEFORE reset, but does not receive advantages from the new episode. Continuing transitions use the next step's critic output, reusing batched inference rather than performing a second full model forward on every step. The last transition of a rollout gets its correct boundary bootstrap. Return target = advantage + old value.

## PPO objective

`ratio = exp(new_joint_log_prob - old_joint_log_prob)`. Use one ratio for the complete action, summing type, optional entity, conditional cards, and STOP log probabilities. Minimize negative mean of `min(ratio * advantage, clip(ratio, 1-eps, 1+eps) * advantage)`. This handles positive and negative advantages. The total loss adds `value_coef * 0.5 * MSE` and subtracts `entropy_coef * mean(path_entropies)`.

The entropy term is a conditional-entropy regularizer evaluated along recorded paths (an approximation to the full hierarchical policy entropy gradient). It is not the exact joint entropy, and may favor longer paths. Keep it a tunable coefficient for ablations. Log approximate KL and clip fraction, stop remaining minibatches when approximate KL exceeds 1.5 times the target, and clip the total gradient norm. Fail fast on engine errors or non-finite learning signals; do not silently train from invalid transitions.

## Initial CPU configuration

| Setting | Default |
|---|---:|
| Deck / stake | Red / White |
| Environments | 8 |
| Steps per environment / rollout | 128 |
| Transitions per full update | 1,024 |
| Minibatch | 64 |
| Epochs | 4 |
| Learning rate (Adam) | 0.0003 |
| Gamma | 0.995 |
| GAE lambda | 0.95 |
| Clip range | 0.2 |
| Value coefficient | 0.5 |
| Entropy coefficient | 0.01 |
| Gradient norm cap | 0.5 |
| Target KL | 0.03 |
| Maximum episode length | 2,000 actions |
| Reward | bounded-blind-progress-v1 |

This is a starting configuration, not a tuned policy. Environments are independent but stepped sequentially inside each synchronous batch; model encoding is batched. This is not Jackdaw's Rust integer-action vector wrapper. Throughput must be measured on the actual CPU before choosing a large training budget.

## Train from the workspace root

```powershell
.\.venv\Scripts\python.exe balatro-ai\train_ppo.py --steps 8192 --run-dir balatro-ai\runs\ppo_initial
```

Switch to the upstream reward ablation with `--reward jackdaw-demo`; use a separate run directory. `--steps` is the number of **additional complete actions across all environments**, must be divisible by `--num-envs`. A final partial rollout is supported. `--threads` controls PyTorch CPU threads; the default is 1. Start small and measure throughput. Long runs may be stopped gracefully at the end of an update by creating a file named `STOP` inside the run directory, then removing it before resume.

Each completed update writes training metrics to `metrics.jsonl` and atomically replaces `latest.pt`. `step_XXXXXXXXX.pt` checkpoints are also saved every `--checkpoint-every` updates and at the final requested step. The metrics include complete episodes per rollout, mean ante, blinds, win rate, returns, episode length, losses, KL, entropy, clip fraction, gradient norm, and measured samples per second. Metrics are from on-policy training runs, not a held-out evaluation. Compare gameplay outcomes rather than numerical returns across reward profiles.

Resume at an update boundary:

```powershell
.\.venv\Scripts\python.exe balatro-ai\train_ppo.py --steps 8192 --resume balatro-ai\runs\ppo_initial\latest.pt --run-dir balatro-ai\runs\ppo_initial
```

Checkpoint includes versioned model, optimizer, config, seed counter, Torch RNG and minibatch RNG. Resume intentionally starts fresh episodes (does not serialize live game states); interrupted partial episodes are not counted as completed, and their seeds are not reused. Therefore resume is not an exact reproduction of an uninterrupted run. Checkpoint settings and versions must match; use a fresh output directory if restarting from an older checkpoint or if the same run's log has advanced beyond it. No external checkpoints are downloaded or automatically loaded.

## B3.3.3: rollout-length fork

Use `--fork-from CHECKPOINT --rollout-steps 256` with a new run directory to
increase the number of consecutive environment transitions in each PPO rollout.
The fork must increase the inherited rollout length and cannot be combined with
any other configuration or architecture change. The model, optimizer moments,
training mask, seed counter, gamma, lambda, reward and minibatch settings are
inherited. As with other checkpoint forks, active games start fresh.

With eight environments this changes a normal update from 1,024 to 2,048 game
actions. A 102,400-action budget yields 50 full updates rather than 100, with
the same minibatch size and epochs. GAE still stops at the rollout boundary
and bootstraps the critic there; a longer rollout lets more delayed residuals
contribute directly without mixing data across policy updates. It is not a
guarantee of improved win rate. Checkpoint cadence for this fork is relative
to the source update and is preserved on resume.

## B3.7: paired shop-type training temperature fork

The shop policy uses `q=(1-epsilon)*softmax(z/T)+epsilon/K` over legal
action types. `--shop-type-temperature` controls T before the uniform mixture,
only in the shop. Outside-shop type, entity and card–STOP remain at T=1.
Rollout sampling, stored joint likelihood, PPO replay and entropy use the
same temperature. The reported base type probabilities remain at T=1.
Inference decoding is independent of this training setting. Older checkpoints
and run metadata default to T=1; resumed runs inherit their stored setting.

Compare matched branches from the B3.4 checkpoint, **from the workspace root**:

```powershell
.\.venv\Scripts\python.exe balatro-ai\train_ppo.py --fork-from balatro-ai\runs\compare_b34_ante_weighted\step_000931840.pt --shop-type-temperature 1 --steps 102400 --run-dir balatro-ai\runs\compare_b37_control --checkpoint-every 10 --replay-every 20 --threads 1
.\.venv\Scripts\python.exe balatro-ai\train_ppo.py --fork-from balatro-ai\runs\compare_b34_ante_weighted\step_000931840.pt --shop-type-temperature 1.5 --steps 102400 --run-dir balatro-ai\runs\compare_b37_shop_t15 --checkpoint-every 10 --replay-every 20 --threads 1
```

The explicit T=1 fork is a control; both inherit the model, optimizer, reward,
training mask, clipping, seed counter and RNG state, and start new Ante 1 games.
Each branch completes 50 updates (2,048 actions per update), ending at
`step_001034240.pt`. The seed sequence starts identically, but subsequent action
and episode trajectories may diverge. Checkpoint cadence is relative to the
fork. The temperature fork rejects other config/architecture changes and an
existing nonempty output directory. No manually ranked actions or Jokers.

Correctness: 31 targeted regression tests passed, including explicit control
parity, exact tempered probabilities, legal masks, joint likelihood and entropy
replay, analytic gradient, optimizer state inheritance and checkpoint reload.
Frozen smoke rollout on the real 931840 checkpoint at T=1.5: 512 transitions,
88 shop states, max absolute joint log-prob replay error 3.82e-6. No learning
updates were applied to the original checkpoint. These checks do not establish
improved gameplay; compare both branches on identical held-out seeds, including
win and late-Ante survival, and use base T=1 probabilities for learning diagnosis.

## Verification

`phase6_tests.py` checks analytic GAE, terminal and truncation boundaries, clipped policy loss for both advantage signs, collected joint likelihood replay, timeout bootstrapping on the actual final observation, parameter updates and checkpoint roundtrip/version guards. All seven tests and the 55 earlier project tests passed. An actual 512-step smoke run (4 environments, 64 steps each, 2 epochs, minibatch size 32) completed at about 61 steps/sec including optimization, then resumed for 128 steps. The saved `runs/phase6_smoke/latest.pt` has 640 steps; the agent did not clear a blind in these short trials. These are correctness tests, not evidence of learned strategy. Phase 7 will evaluate frozen policies on held-out seeds.
