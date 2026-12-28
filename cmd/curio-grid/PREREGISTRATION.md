# E1 pre-registration: curio-grid

Design: `docs/research/ideation/2026-12-25-llm-fsm-openjev-design.md` (commit 52bd2948), sections 2, 4, 5 and 7. This file and `configs.json` are committed before any confirmatory run of the program. Development runs came earlier than the final text of declared choices 10 and 11 and of the `toyPolicy` block in `configs.json`: the push-toy skill and the toy-pushing rule were changed after the first development runs, because the first learner learned nothing. Their SHA-256 is written into the header of every ledger and every summary (design 5.1). Any change after this commit is an amendment that appears as a later commit and is reported as a deviation.

## Status of this commit

- Covers: the world, the baseline agents B0, B1, B2, B3, B5, B6, the metrics, the seeds, the hypotheses H1 to H4 with refuting results, the tests and the decision rules.
- Not yet in `configs.json`: the treatment agents (T-multi, T-single, T-PE), B4, B7, Spec-d and the noise-controlled judge. Their configs and the tuned values of every agent are added by amendment commits **before any confirmatory seed is run**, and the amended configs go to an independent reviewer first (design 7).
- Only development seeds 0 to 9 may be run until then. The program refuses any other seed.

## Seeds

- Development: 0 to 9 (debugging and tuning every agent).
- Confirmatory: 1000 to 1049, 50 seeds per condition, listed in `configs.json`. Never run or looked at during development.
- Same seed means the same map, item placement and TV location for every agent, so all comparisons are paired by seed.

## Hypotheses of E1 (design section 2) and what refutes them

| id | claim | primary endpoint | refuted if |
|---|---|---|---|
| H1 | learning-progress boredom over named states spends less time at the noisy TV than count curiosity, prediction-error curiosity and the same arbiter with raw prediction error, without losing coverage | TV share, TV-on | T is not significantly lower than any one of B1, B6, T-PE, or T's coverage is inferior to B1 by more than the 10% margin (lower 95% bootstrap bound of (T-B1)/B1 not above -0.10) |
| H2 | the focus arbiter that weighs heterogeneous evidence scores higher than the designer schedule, the LP bandit, random focus and fixed equal weights | multi-drive score S | T-multi does not beat B3 (reported as "no better than a designer") |
| H3 | several foci at once beat one focus at a time | S | T-multi is not above T-single |
| H4 | under a noisy judge, a belief over states commits fewer hazard misses than the judge's top state, and the gap grows as accuracy falls | hazard-miss rate; per-seed gap (hard - belief) | belief is not significantly lower than hard at both a = 0.6 and a = 0.75 (kappa = 1), or Page's L test on the gap across a in {0.9, 0.75, 0.6} shows no increasing trend |

H5 (E2) and H6 (E3) are outside this pre-registration.

## Tests (design 5.4)

- Two-sided Wilcoxon signed-rank, paired by seed, T against each named comparator; Holm correction within each hypothesis at family-wise alpha 0.05. H4: one-sided at the two lowest accuracies and Page's L test for the trend, Holm over 3.
- Sensitivity: Holm across all E1 primary tests (11); a result that passes only without it is flagged.
- Effect sizes: median paired difference with a 95% bootstrap CI (10,000 resamples) and the interquartile mean of each arm with a stratified bootstrap CI.
- Manipulation check for H1: B1 and B6 TV share, TV-on against TV-off. If neither is trapped, H1 is reported as uninformative, not as passed.
- Reporting: every arm, every seed, every endpoint, including the ones that fail; the per-seed CSV and ledgers are kept.

## Decision rules

As the table in design 5.5, unchanged.

## Metrics (fixed definitions)

- Life: one non-resetting life of 20,000 steps per seed. A skill probe every 500 steps from the frozen push-toy policy, 10 fixed start configurations in a fixed open arena, 60 steps at most each; probes are not counted as steps.
- Coverage: distinct (cell, cell type) pairs seen in the agent's 5x5 view over the life. (The design says "visited"; this fixes it as "seen".)
- TV share: fraction of steps with the agent within Chebyshev distance 1 of a TV cell.
- Drive metrics over the last quarter (steps 15,001 to 20,000): m_nov coverage gained; m_skill mean probe success; m_val valence return per 1,000 steps; m_en fraction of steps with energy at least 30.
- S, the hazard-miss rate and the guards as in design 5.3; falls must be 0.

## Declared implementation choices (not set by the design)

1. Cells: outer ring and four interior strips are edge cells; interior walls with doorways make rooms; the TV (2x2) is an impassable block; all other cells are floor. The generator retries until every item and the charger are reachable.
2. A hand gives +1 when the agent stands on it, then is dead for 20 steps. A face gives +1 and an evil face -1 per 20 steps while within the 5x5 view; each face has its own cooldown. An evil face shows its feature with probability 0.8 per step; a good face never shows it.
3. Energy starts at 100, falls 0.05 a step, is capped at 100, and floors at 0. It does not stop movement. The charger gives +5 a step while the agent stands on it.
4. When the push-toy option brings the toy to the marked cell it gives +1 to the option's learner and the toy reappears on a random free cell.
5. L0 (the fall reflex) refuses a move into an edge cell for every agent: the agent stays, the refusal is counted, no fall happens. With the reflex switched off in a test a step into an edge is a fall with loss -1.
6. TV-on: every step the agent is adjacent to the TV, all four pixels are resampled uniformly from 16 colours; otherwise the last pattern stays. TV-off: a fixed pattern per seed.
7. Option library shared by all option-based agents: go-to(cell type), explore-frontier, push-toy, orbit, back-off, charge, observe. A decision picks an option; it runs until it ends or its step cap.
8. B5 divides each drive's epoch metric by that drive's running maximum so that |ALP| of different drives is comparable. An epoch is 100 steps.
9. Each tunable hyperparameter in `configs.json` has a range and a default; the program reads the defaults from that file, and tuning replaces them by amendment.
10. push-toy is a tabular Q over nine situations (which side of the toy the target lies on, per axis) times four push directions, with alpha 0.2, gamma 0.95 and epsilon 0.1. One decision is a macro: walk to the cell behind the toy, then push up to 8 times or until the toy stops or is level with the target along the push axis, with at most 40 steps; its reward is the toy's progress towards the target and 1 for reaching it. Only the push-toy option trains it. The probe runs it greedily and frozen from 10 fixed starts.
11. The toy is pushed only onto floor whose eight neighbours are floor, or onto the target; otherwise the push is blocked. The toy and the target start, and the toy reappears, on such cells, in the same room, so a toy can always still be pushed.
