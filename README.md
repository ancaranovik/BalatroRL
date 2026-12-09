# BalatroRL

An experimental PPO agent for Balatro. The training and evaluation target is Red Deck at White Stake, from Ante 1 through the Ante 8 boss. The project uses the [Jackdaw simulator](https://github.com/TylerFlar/jackdaw-balatro) and implements its own observation encoder, factored actions, PPO trainer, replay tools, and paired evaluation.

## Results at a glance

| Paired experiment | Seeds | Reached Ante 6 | Won the run |
| --- | ---: | ---: | ---: |
| Shop Credit PPO → add a midgame Joker-swap critic | 12,288 | 1,139 → **1,977** | 25 → 31 |
| Selected baseline → train PPO for another 500k steps | 12,288 | 2,087 → 1,736 | 24 → 16 |
| Selected baseline → add lookahead at the Ante 4–5 bosses | 12,288 | 2,076 → **2,878** | 23 → 22 |

The selected baseline is Shop Credit PPO with the midgame Joker-swap critic. Lookahead improved midgame progression by **6.53 percentage points** on the final paired panel. The win difference was **−0.008 percentage points**, with a 95% paired bootstrap interval of **−0.065 to +0.041**. Each row uses its own paired seed panel. See the [experiment results](docs/results.md) for denominators, intermediate milestones, unsuccessful variants, and aggregate reports.

## Training pipeline

```mermaid
flowchart LR
    sim["Jackdaw environment"] --> view["Player View"]
    view --> encoder["Encode cards, Jokers, and game state"]
    view --> masks["Build public legal-action masks"]
    encoder --> policy["Shared encoder and phase-routed actor-critic"]
    masks --> policy
    policy --> action["Action type, target, and card subset"]
    action --> sim
    sim --> rollout["Rollouts and rewards"]
    policy --> rollout
    rollout --> ppo["Clipped PPO and phase credit assignment"]
    ppo --> policy
    ppo --> checkpoint["Versioned checkpoint"]
```

Cards, Jokers, and shop items are variable-length entities. The policy predicts an action type and then selects its targets. The public action mask constrains the next step, including when to stop selecting cards. Shop Credit aggregates reward between consecutive shop decisions, while blind decisions use chronological GAE. See the [implementation notes](docs/design.md) and [action specification](docs/specs/ACTION_SPEC.md).

## Run it locally

The commands below use Python 3.13 on Windows x64. Jackdaw 0.3.1 publishes Python 3.12+ wheels for Windows, Linux, and macOS. Choose the appropriate wheel for your machine. [Jackdaw downloads](https://github.com/TylerFlar/jackdaw-balatro/releases/tag/v0.3.1)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install https://github.com/TylerFlar/jackdaw-balatro/releases/download/v0.3.1/jackdaw-0.3.1-cp312-abi3-win_amd64.whl
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe balatro-ai/phase1_smoke.py
```

Train a small checkpoint locally and run the validation evaluator. Use a new run directory for a fresh training run.

```powershell
.\.venv\Scripts\python.exe balatro-ai/train_ppo.py --information-mode public-v2 --steps 128 --num-envs 4 --rollout-steps 32 --minibatch-size 64 --epochs 1 --run-dir balatro-ai/runs/portfolio-smoke
.\.venv\Scripts\python.exe balatro-ai/evaluate_ppo.py --checkpoint balatro-ai/runs/portfolio-smoke/latest.pt --split validation --episodes 8 --batch-size 4 --max-steps 200 --modes greedy --out-dir balatro-ai/runs/portfolio-eval
```

This short run exercises training, checkpoint loading, and evaluation. The tables use saved results from longer runs. See the [reproduction notes](docs/design.md#reproducing-the-studies) for the archived checkpoints and manifests used in those studies.

## Where to read the code

| Component | Entry points |
| --- | --- |
| Environment, encoding, and action legality | [Environment wrapper](balatro-ai/factored_environment.py), [observation encoder](balatro-ai/observation_encoder.py), [public action mask](balatro-ai/public_action_mask.py) |
| PPO and action selection | [Actor-critic](balatro-ai/actor_critic.py), [trainer](balatro-ai/ppo_trainer.py), [training CLI](balatro-ai/train_ppo.py) |
| Shop evaluation and lookahead | [Joker-swap critic](balatro-ai/shop_swap_critic.py), [public rollouts](balatro-ai/public_blind_world.py), [lookahead selection](balatro-ai/blind_lookahead_public.py) |
| Evaluation and replay | [Evaluator](balatro-ai/evaluate_ppo.py), [paired full-game test](balatro-ai/run_boss_lookahead_full_ab.py), [replay inspector](balatro-ai/inspect_replay.py) |

[Design and information boundaries](docs/design.md) · [Results and evidence](docs/results.md)
