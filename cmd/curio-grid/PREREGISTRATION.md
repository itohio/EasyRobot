# E1 pre-registration: curio-grid

Design: `docs/research/ideation/2026-12-25-llm-fsm-openjev-design.md` (commit 52bd2948), sections 2, 4, 5 and 7. This file and `configs.json` are committed before any confirmatory run of the program. Development runs came earlier than the final text of declared choices 10 and 11 and of the `toyPolicy` block in `configs.json`: the push-toy skill and the toy-pushing rule were changed after the first development runs, because the first learner learned nothing. Their SHA-256 is written into the header of every ledger and every summary (design 5.1). Any change after this commit is an amendment that appears as a later commit and is reported as a deviation. The commits of this file were rewritten (amended and rebased) while unreviewed; the history of Amendment 1 is in its own section at the end.

## Status of this commit

- Covers: the world, the baseline agents B0, B1, B2, B3, B5, B6, the metrics, the seeds, the hypotheses H1 to H4 with refuting results, the tests and the decision rules.
- Not yet in `configs.json`: the treatment agents (T-multi, T-single, T-PE), B4, B7, Spec-d and the noise-controlled judge. Their configs and the tuned values of every agent are added by amendment commits **before any confirmatory seed is run**, and the amended configs go to an independent reviewer first (design 7).
- Only development seeds 0 to 9 may be run until then. The program refuses any other seed. (Step 1 commit history was also rewritten before review: amended at 00:30:52, 00:31:53 and 02:13:56, rebased at 02:29:34 on 2026-12-29.)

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

## Amendment 1 (step 2a): the treatment agents, the judge and the novelty metric

Committed before any confirmatory run. Drafts of the agents it names had already run on development seeds (0 to 4, and later 0 to 9) before this commit, including the run that measured the belief's stay probability below; only development seeds have been run.

### Why the novelty metric changes

Step 1's development runs show the last-quarter coverage gain `m_nov` is about 0 for every agent: coverage saturates at about 500 to 600 (cell, type) pairs before step 15,000, and the random agent B0 ends within a few pairs of the best agent. The score S divides by the gap between the specialist and B0, which would be about 0 or unstable for novelty. So the amendment replaces the novelty drive metric by one that depends on how fast an agent explores:

- `m_nov` is the mean coverage over the 40 probe times (steps 500, 1,000, ... 20,000), the area under the coverage curve. The old quantity is still reported, as `cov_gain_q4`, and is not used in S.
- In S each drive's gap `m_d(Spec-d) - m_d(B0)` is floored at a fixed minimum before the division (novelty 20 pairs, skill 0.1, valence 5 per 1,000 steps, energy 0.05), so a gap near 0 cannot blow up a seed's score. These floors are in `configs.json`, fixed here, unchanged since the first version of this amendment (`b750a777`), which was written before any specialist ran, and chosen without looking at the specialists' results.

### Agents (config blocks in `configs.json`)

- Drives: `novelty`, `skill:push-toy`, `valence`, `energy`, owner weights 1 each. Machine states are the situation classes (edge-near, screen-in-view, evil-face, face, hand, charger, toy, open) times four regions (the quadrants of the 24x24 grid split at 12).
- **T-multi, T-single, T-PE** share the block `T`. Evidence `g_d`: novelty is the largest interest over the states seen so far and the unexplored frontier (interest 1); skill and valence are the absolute learning progress over a window of 20 probes (skill) or 20 epochs of 100 steps (valence), taken as 1 until 4 samples exist; energy is the deficit. Interest of a state is `n_s + lambda * LP_s` with `n_s = 1/sqrt(1 + N_s)` and `N_s` decayed with time constant `tauR`; `LP_s` is the absolute difference of the mean outcome error over the older and newer half of the state's last 20 visits (0 until 8 visits). **Outcome error** at a visit is 1 if the next state is not the one most often seen after the same (state, option kind) so far, or if a screen pixel in view changed since the last step; else 0. T-PE replaces `LP_s` by the mean error of the window and nothing else. `u_d = owner_d * (g_d + gFloor)`; `w = softmax(u / temperature)`, weights below 0.1 zeroed, the rest renormalised; when the energy deficit exceeds 0.5 the energy weight is raised to at least 0.5. T-single takes the argmax (energy when the deficit exceeds 0.5).
- Acting on `w`: at each option boundary a stride scheduler picks the drive with the largest credit (credit += w each decision, -1 for the pick), so several foci share the steps in proportion to `w`; the option is that drive's option.
- Re-choosing the focus: at the first of maximum dwell (`maxDwell`), boredom (a skill focus whose learning progress stays below `eps` for 3 probes; a novelty focus when no seen state has `n_s >= nu` or `LP_s >= eps` and no frontier is left), the energy deficit crossing 0.5, a hazard (the committed class is edge-near). Minimum dwell 50 except for the last two. Every re-choice is one focus-ledger line: step, chooser, the evidence cards, `w`, previous `w`, the trigger, the drive that dominated `u`, and the change of each drive's metric over the epoch.
- **B4**: one drive chosen uniformly every 100 steps, with the energy floor of B5. **B7**: weights 0.25 each, stride scheduling, no floor. **Spec-d**: the focus never changes.
- The machine is hand-written (the stand-in for the LLM), so the screen-in-view state and the screen-pixel clause of the outcome error are the designer's, as design section 7 says of the designer bias.

### The judge (H4)

- Classes: the 8 situation classes. Given the true class, the judge names the true class as its top choice with probability `a` and otherwise one of the other seven uniformly. The distribution it returns puts mass `a` on its top class and shares `1 - a` equally over the others, then raises every mass to the power `kappa` and renormalises: its stated confidence equals its accuracy at `kappa` 1 (calibrated), `kappa > 1` is over-confident and `< 1` under-confident.
- The belief's stay probability is 0.6, the measured self-transition rate of the true class (0.606, perfect judge, development seeds 0 to 4, T-multi, TV-off, 3,000 steps), so the filter matches how fast the situation changes. In this world a hazard is brief (the agent backs off at once), so belief tracking may well gain nothing; H4 is registered to find out.
- Sweep: `a` in {0.6, 0.75, 0.9, 1.0}, `kappa` in {0.5, 1, 2}, commit rule `belief` or `hard`, TV-off, T-multi only. `hard` commits to the top class. `belief` keeps `b'(s) ~ (beliefStay * b(s) + (1 - beliefStay)/K) * p_judge(s)` and commits to its argmax. The committed class drives the agent's states, its back-off on a committed edge-near, and the hazard-miss rate.
- The judge's accuracy is tested over 10,000 draws for `a` = 0.6, 0.75 and 0.9 to within 1 percentage point.

## Amendment 1 history (text only, added after the review; no config value changed)

All times are 2026-12-29, local (+0200), from the reflog of the worktree.

| time | commit | what |
|---|---|---|
| 03:10:06 | `b750a777` | Amendment 1 first committed: agents, judge (stated top mass 0.8), novelty metric, gap floors. No treatment agent had run yet. |
| 03:15:42 | `0949364d` | Amended after draft-agent test runs: the judge's stated confidence became its accuracy (the fixed top mass 0.8 was removed). |
| 03:18:49 | `e3af8558` | Amended after a 5-seed persistence measurement (development seeds 0 to 4, T-multi, 3,000 steps): belief stay 0.8 became 0.6. |
| 03:24 to 03:39 | (code uncommitted) | First full development run of all 15 agents (seeds 0 to 9, 03:24:14 to 03:29:33) and the H4 grid (03:29:33 to 03:39:19). Their summaries carry the hash `b1850e4f`. |
| 03:39 to 03:45 | (code uncommitted) | Spec-novelty was changed to explore by the arbiter's interest, after its first development result (novelty AUC 512, below B0 592). |
| 03:45 to 04:04 | (code uncommitted) | Second full development run and H4 grid on the final code. |
| 04:04:34 | `3da9bdac` | The code commit. |
| 04:14:54 | `48c730e1`, `0317db8d` | The Amendment 1 text and the code commit rebased and the text of one sentence corrected. The code is byte-identical to `3da9bdac`. |

Consequences: the sentence "Committed before any confirmatory run" is true; the version of Amendment 1 that exists now was written after development runs of the agents; the first version (`b750a777`) was written before any ran. No confirmatory seed has been run at any time. The choices made after seeing development runs are listed in `REVIEW-ITEMS.md`.
