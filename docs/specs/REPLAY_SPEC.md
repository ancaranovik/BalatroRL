# Visible replay and analysis

Record completed runs without changing action masks, rewards, RNG or the
network. Only the existing Player View is stored, plus action and outcome
metadata and Jackdaw scoring traces. No private deck order, snapshots or
engine RNG state. Seed is replay metadata, not a policy input.

## Recording

Training CLI now defaults to recording one episode per 100 allocated
training seeds. Change it with `--replay-every 20`, use 1 to record every
run or 0 to turn sampled recording off. It works with new runs, forks and resumes; sampling
does not change checkpoint configuration or policy RNG. Each captured
episode may span multiple PPO rollout updates; the policy step is recorded
on each action. Only completed episodes are written; a partial episode at
a process stop is not a complete replay. An already running Python
process will need a normal checkpoint resume to pick up this code.

## Best-run leaderboards

Training also maintains two independent top-10 boards by default:

- `top_progress`: won run first, then Blind clears, ante, bosses, actual
  total score, peak single-Hand score, fewer actions.
- `top_score`: sum of actual scores of all played Hands in the episode,
  then peak single-Hand score, progress and fewer actions. Only actual
  PlayHand results count, including points scored in ultimately lost
  blinds. Scores are not PPO rewards and are capped at 1e300 for storage.

Every completed episode is considered, including unsampled episodes.
Only small action/probability/reward records are kept in memory for
candidates. An admitted run is expanded into a full visible replay by
re-executing its original actions using Jackdaw; original policy statistics
are retained and the replay's rewards, per-hand scores and final encoded
state are checked. If it was already sampled, its existing replay is reused.
No model inference or additional PPO optimization is done for expansion.

`--top-replays 10` sets the number of entries per board (0 disables
leaderboards independently of sampled recording). Up to 20 distinct
episodes are listed, with overlap sharing a single replay. The
`replays/top_replays.json` index is atomically updated and loaded on resume.
`replays/top_replay_history.jsonl` records each admission and its policy
steps. Former leaders remain on disk for trend analysis; the current index
contains only the best N. Increasing N on resume does not retroactively
consider earlier unsaved episodes. Evaluation saves all episodes and creates
separate top-10 indexes in each agent's replay directory.

Example training and inspection (from the workspace root):

```powershell
.\.venv\Scripts\python.exe balatro-ai\train_ppo.py --fork-from balatro-ai\runs\compare_b2_anti_loop\step_000131072.pt --reward progress-efficient --steps 65536 --replay-every 20 --top-replays 10 --run-dir balatro-ai\runs\compare_b2_efficient
.\.venv\Scripts\python.exe balatro-ai\inspect_replay.py balatro-ai\runs\compare_b2_efficient\replays\top_replays.json
```

Use the listed relative replay path under the index's directory to view an
individual game. The best episodes illustrate successful strategies but
are selection-biased; keep the independent sampled replays and matched-seed
validation to understand typical behavior and failure modes.

Evaluation CLI automatically saves all evaluated episodes, including
baseline agents, unless `--no-replays` is supplied. Example from workspace
root:

```powershell
.\.venv\Scripts\python.exe balatro-ai\evaluate_ppo.py --checkpoint balatro-ai\runs\compare_b2_anti_loop\step_000131072.pt --episodes 8 --modes greedy --out-dir balatro-ai\runs\replay_demo_131072
```

This evaluates a frozen checkpoint again; it cannot recreate the historical
sampled trajectories of an earlier unrecorded training run.

## Format and inspection

Each run is a gzip-compressed JSON file:

`<run-dir>/replays/<agent>/<seed>.json.gz`

- Header: seed, agent, deck, stake, versions, step cap, reward profile/config,
  and evaluation checkpoint step (training policy steps are per action).
- Initial visible state, then an ordered list of actions and post-action
  visible states. Each includes the encoded observation's SHA-256 digest.
- Exact factored action (type, entity position and card positions) along with
  the visible selected objects, and available action types before the step.
- Real reward, breakdown, clear/one-Hand events, repeated reorders,
  episode return, termination and outcome.
- Chosen joint action probability/log probability, critic value, and
  conditional path entropy, when a network supplies them. For heuristic and
  random baselines these fields are null. This is not a record of every
  alternative action's probability.
- Full player-visible hand, Joker order, consumables, deck multiset, shop,
  hand levels and other current state. `last_play` in the view contains the
  Jackdaw scoring event trace after playing a hand.

Read a concise timeline with:

```powershell
.\.venv\Scripts\python.exe balatro-ai\inspect_replay.py balatro-ai\runs\replay_demo_131072\replays\ppo_131072_score-jokers-anti-loop_0_greedy\VAL_00000002.json.gz
```

Add `--step 5` for the complete before/after visible state for one action.
Add `--verify` to re-execute the stored factored actions with the matching
Jackdaw version without loading the neural network, comparing observation
digests, rewards and outcomes. Visible IDs use an episode-secret key and
may differ on re-execution, so verification compares the actual encoded
policy input, which excludes IDs. No policy weights are needed to replay.

The recording tests verify matching behavior with/without recording,
scoring traces, deterministic re-execution, and training episode sampling
across update boundaries. The gzip format saves storage and replay files
are independently readable in Python via `gzip.open(..., "rt")` and
`json.load()`.
