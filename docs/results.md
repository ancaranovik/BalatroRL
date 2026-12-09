# Experiment results

The evaluation target is a full Ante 8 win on Red Deck at White Stake. An arrow compares matched arms within one experiment unless the row says otherwise. Sample sizes are game seeds, shop states, blind starts, or simulated continuations as labeled. Ante reach uses all started games in the panel. An Ante transition uses only games that reached that Ante. Reported confidence intervals are 95%, and `pp` means percentage points.

## Engineering checks

| Component | Check | Result |
| --- | --- | --- |
| Simulator integration | 10 contract tests, including hidden cards, forced cards and direct factored actions | Passed |
| Observation encoder | 10 tests for variable entity counts, ordering, deck multiplicity, resources and hidden identities | Passed |
| Action interface | 14 tests, including all 23 action types and 1,585 legal plays for a 12-card hand | Passed |
| Environment stress test | 100 random factored episodes | 2,319 actions without an engine refusal |
| Actor-critic | 10 tests, including joint probability, padding, gradients, action replay and checkpoint parity | Passed |
| Reward and PPO | 11 reward tests and 7 PPO tests, including truncation, resume and return calculation | Passed |
| Evaluation and replays | 7 evaluator tests and 6 replay tests | Passed |
| Public action checks | 5 information tests and 5 action mask tests | 36,462 consumable-fixture actions checked |
| Phase routing and shop credit | 4 routing tests and 3 shop credit tests | Passed |

On the original 64-seed validation panel, the visible heuristic averaged 4.094 blinds and cleared at least one blind on 55 games. Random, untrained, and 640-step PPO configurations averaged zero blinds. This was an early sanity check. [Validation report](../results/reports/phase7-validation.json)

## Training and representation

| Study | Budget and panel | Measured outcome |
| --- | --- | --- |
| Historical B3.7 continuation | +500k PPO actions, 192 independent evaluation seeds | Greedy mean blinds 10.615 → 11.276, paired CI on the difference [−0.068, +1.432]. Both checkpoints won 0 games on this panel. [Report](../results/reports/legacy-ppo-continuation.json) |
| Historical exact-future oracle | 24 matched diagnostic seeds | Mean blinds 13.083 → 17.708. Both arms won 0 games. The oracle had private-state access. [Report](../results/reports/legacy-oracle-diagnostic.json) |
| Public demonstration collection | 192 naturally played diagnostic games | 0 wins and no qualifying demonstration corpus. [Report](../results/reports/public-demo-feasibility.json) |
| Clean PPO vs. Identity | 2M steps per arm, 192 confirmation seeds | Mean blinds 8.635 → 9.193, paired CI on the difference [−0.250, +1.370]. Both won 0. [Report](../results/reports/clean-ppo-vs-identity-2m.json) |
| Clean PPO vs. Identity continuation | 3M total steps per arm, 192 confirmation seeds | Mean blinds 9.536 → 10.089, Ante 6 reach 11 → 13, 0 wins in both arms. [Report](../results/reports/clean-ppo-vs-identity-3m.json) |
| Phase routing vs. shared and capacity controls | +102,400 steps per arm, 96 final seeds | Shared / phase / capacity mean blinds 8.552 / 8.573 / 8.740, Ante 6 reach 5 / 6 / 8, all 0 wins. Parameters 809,882 / 956,756 / 956,756. [Report](../results/reports/two-policy-capacity-control.json) |
| Shop Credit vs. ordinary GAE, both phase-routed | +1M steps per arm, 192 final seeds | Ante 6 reach 6 → 15, **+4.69 pp** [0.52, 8.85]. Mean blinds 9.276 → 9.922, 0 wins in both arms. One training replicate per arm. [Report](../results/reports/shop-credit-1m.json) |
| Joker replacement exploration | +500k steps per arm, 192 final seeds | Plain continuation 17 reach Ante 6 and 1 win. Exploration 7 reach Ante 6 and 0 wins. Greedy evaluation chose 0 sales after 1,206 swaps were observed in training. [Report](../results/reports/shop-replacement-exploration.json) |
| Factored sell–buy action | +102,400 steps per arm, 192 final seeds | Ante 6 reach 26 → 15, wins 1 → 0. Learned compound action chosen in 489/6,318 training opportunities and 0/3,092 greedy evaluation opportunities. [Report](../results/reports/compound-shop-policy.json) |

## Multi-horizon prediction

| Study | Sample | Result |
| --- | --- | --- |
| State-only vs. state plus action | 512 games, 9,462 shop rows | Holdout mean H3/H6 Brier score 0.16834 for public features, 0.17619 for calibrated PPO critic, 0.15149 for state-only, and 0.14973 for state plus action. Adding the action had a 1.16% relative improvement over state-only, below the 2% criterion. [Report](../results/reports/horizon-probe.json) |
| Independent state-only confirmation | 512 new games, 457 with shops, 9,725 shop rows | Relative Brier improvement **11.93%** [7.42, 16.23] against simple public features and **10.43%** [7.56, 13.22] against the calibrated PPO critic. [Report](../results/reports/horizon-confirmation.json) |
| Add horizon loss to PPO | +102,400 steps per arm, 96 final seeds | Mean blinds 9.167 → 8.281, Ante 6 reach 8 → 4, 0 wins in both arms. Prediction accuracy and downstream performance moved differently in this experiment. [Report](../results/reports/horizon-auxiliary-ppo.json) |

## Shop decisions and build changes

| Study | Sample | Result |
| --- | --- | --- |
| Replay audit of Joker swaps | 8 selected replays, 36 alternatives in six Ante 4–5 shops | 9 better, 15 tied, 12 worse on blind count. All 9 improvements belonged to one game. [Report](../results/reports/shop-swap-audit.json) |
| Uniform swaps on fresh shops | 64 development and 64 confirmation seeds, 643 alternatives | Ante 4–5 confirmation H3 rate 41.67% holding → 37.04% swapping, change −4.63 pp [−15.28, +6.25]. [Report](../results/reports/shop-swap-confirmation.json) |
| Offline midgame critic | 480 games, 71 confirmation shops | At the original RNG, H3 passes 49 → 54, exact paired p = 0.0625. Synthetic H6 success 31.25% → 35.56%. [Report](../results/reports/shop-critic-offline.json) |
| Shop Credit → add midgame critic | 12,288 paired full games | Ante 6 reach **1,139 → 1,977**, +6.82 pp [6.23, 7.41]. Ante 8 reach 64 → 116. Wins 25 → 31, +0.049 pp [−0.024, +0.122]. This progressed farther and became the selected baseline. [Report](../results/reports/shop-critic-full-game.json) |
| Selected baseline → +500k PPO continuation | 12,288 paired full games | Ante 6 reach **2,087 → 1,736**, −2.86 pp [−3.61, −2.08]. Wins 24 → 16, −0.065 pp [−0.155, +0.024]. [Report](../results/reports/shop-credit-continuation.json) |
| Shop before the Ante 4 boss | 384 seeds, 254 shops | Original-RNG Ante 6 reach 68 → 77/254. Paired exact p = 0.078. Synthetic reach 1,107 → 1,230/4,064. [Report](../results/reports/ante4-boss-shop.json) |
| First Ante 5 shop | 384 seeds, 184 shops | Original-RNG Ante 6 reach 62 → 69/184. Paired exact p = 0.167. Synthetic reach 890 → 1,051/2,944. [Report](../results/reports/ante5-entry-shop.json) |
| Ante 5 swap critic, frozen A/B | 8,192 paired full games | Ante 6 reach 1,357 → 1,289, −0.83 pp [−1.26, −0.39]. Wins 29 → 27. [Report](../results/reports/ante5-swap-critic.json) |
| Ante 5 label budget | 8 vs. 32 rollouts per shop, 89 eligible confirmation shops | Held-out MSE 0.08045 vs. 0.08067. Original-RNG Ante 6 reach 32/89 holding, 31/89 with 8 rollouts, 30/89 with 32. [Report](../results/reports/ante5-swap-labels.json) |
| Ante 5 training diversity | 121 vs. 420 training shops, 206 eligible confirmation shops | MSE improved from 0.08019 to 0.06528. Original-RNG reach declined from 73/206 holding to 63/206 using the larger critic. [Report](../results/reports/ante5-swap-diversity.json) |
| Change a build in Ante 3 or 4 | 256 paired seeds | Original-RNG Ante 6 reach 25 holding, 34 with an Ante 3 change, 27 with an Ante 4 change. [Report](../results/reports/ante3-vs-ante4-build.json) |
| Independent Ante 3 confirmation | 512 paired seeds | Original-RNG Ante 6 reach 90 → 87, −0.59 pp [−2.93, +1.76]. Synthetic reach 1,299 → 1,406/6,656. [Report](../results/reports/ante3-build-confirmation.json) |
| Late game failure audit | 180 replays from 140 seeds | None of 106 inspectable final hands from lost blinds could clear by changing that hand alone. [Report](../results/reports/late-game-replay-audit.json) |
| Shop before Violet Vessel | 30 selected encounters | 0/3,744 synthetic wins across 78 candidate changes. The hold comparison won 2/1,440 simulations. [Report](../results/reports/violet-vessel-shop.json) |
| Late shop upgrades in Ante 6–7 | 768 seeds, 61 reached shops | Original-RNG Ante 8 reach 8 → 9/61, wins 1 → 0. Synthetic Ante 7 shop reach improved from 129 → 164/456. [Report](../results/reports/late-shop-upgrades.json) |
| Ante 7 upgrade critic v1/v2 | V1 confirmed on 72 shops, v2 found 83 shops from 2,048 seeds | Original-RNG wins 4 → 3 (v1) and 4 → 3 (v2). V2 simulated Ante 8 reach 375 → 390/1,728, concentrated in a small number of shop states. [V1](../results/reports/ante7-critic-v1.json) · [V2](../results/reports/ante7-critic-v2.json) |

## Public-information lookahead

| Study | Matched sample | Result |
| --- | --- | --- |
| V2, same-build blind probe | 640 seeds, 771 Ante 5 blind starts | Clear 579 → 655, +9.86 pp [7.46, 12.37]. Round-state mismatch triggered 114 Ante 5 fallbacks. [Report](../results/reports/blind-lookahead-v2.json) |
| V3, independent same-build blind probe | 640 new seeds, 861 Ante 5 blind starts | Clear 650 → 729, +9.18 pp [7.04, 11.42]. Boss Ante 4 +13.94 pp and Boss Ante 5 +13.39 pp. The v2 round-state fallback disappeared. [Report](../results/reports/blind-lookahead-v3.json) |
| Boss Ante 4–5 pilot, continuous play | 512 pairs, stop at Ante 6 | Ante 6 reach 94 → 134, **+7.81 pp** [5.08, 10.74]. 50 seeds only reached with search, 10 only reached with the control. [Report](../results/reports/boss-lookahead-pilot.json) |
| Boss Ante 4–5 full-game A/B | 12,288 pairs, full wins as primary endpoint | Ante 6 reach **2,076 → 2,878**, +6.53 pp [6.01, 7.04]. Full wins **23 → 22** (0.187% → 0.179%), −0.008 pp [−0.065, +0.041]. Exact paired p = 1.00. 17 seeds won in both arms, 5 with search only, and 6 with the control only. [Report](../results/reports/boss-lookahead-full-game.json) |
| Ante 6 replay audit | 32 archived games, including 24 that only reached Ante 6 with Boss 4–5 lookahead | In those 24 games, fixed-state probes saved 3 and harmed 1 Small Blind, saved 4 and harmed 0 Big Blinds, and changed no Boss result. This was diagnostic sampling. [Report](../results/reports/ante6-replay-audit.json) |
| Add lookahead at every Ante 6 blind | 512 fresh pairs, 109 shared Ante 6 arrivals | Ante 7 reach **26 → 32**, +1.17 pp [−0.20, +2.54], below the +2 pp pilot criterion. Small Blind clears increased from 96 to 107 on the same 109 starts. [Report](../results/reports/ante6-lookahead-pilot.json) |

### Where the full-game advantage disappeared

| Milestone | Selected baseline | Boss 4–5 lookahead | Difference |
| --- | ---: | ---: | ---: |
| Reached Ante 4 | 8,968 | 8,968 | 0 |
| Reached Ante 5 | 5,920 | 6,821 | +901 |
| Reached Ante 6 | 2,076 | 2,878 | +802 |
| Reached Ante 7 | 555 | 645 | +90 |
| Reached Ante 8 | 136 | 145 | +9 |
| Won | 23 | 22 | −1 |

Of the 954 seeds that reached Ante 6 only with lookahead, 107 progressed to Ante 7 and 3 won the game. On the 1,924 seeds that reached Ante 6 in both arms, 536 control games and 538 lookahead games reached Ante 7. The midgame win objective helped more builds reach Ante 6. The full-game result provides no established win gain from the intervention, so the greedy Shop Credit + critic configuration remains the reference. [Full-game report](../results/reports/boss-lookahead-full-game.json)

The [evidence index](../results/index.json) records the original report path and SHA-256 for each retained export. The early legacy reports and the later `public-v2` studies represent different information contracts. Fixed-state probes, synthetic-world success, and whole-game results answer different questions, and are reported with their own denominators.
