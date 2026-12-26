---
type: research
status: draft (phase 2 of 2; for independent review)
owner: ideation
tags: [easyrobot, research, ideation, design, experiment-protocol, llm, openjev, state-machine, curiosity, learning-progress, multi-drive, choice-of-focus, preregistration]
workstream: [W5, W6, W9]
created: 2026-12-25
updated: 2026-12-25
---

# LLM-designed state machines, a calibrated judge, and a choice of focus: design and first-experiment protocol

**Phase 2 of 2.** It builds on the phase 1 review, [[2026-12-25-llm-fsm-openjev-sota]] (accepted by an independent reviewer, `verification/IDEATION-LLM-FSM-SOTA-P1.md`). Every claim about prior work cites that review by section (§2.x) or open problem (O1–O15). The two papers on evaluation statistics added here were checked against their arXiv pages on 2026-12-25 at 23:57 EET.

**Status:** a design and a protocol. Nothing was built or run, and nothing was downloaded. OpenJev weights need the owner's OK, which is still pending; experiment E2 waits for it.

**Labels:** **[R]** = a result from the phase 1 review, with its section. **[S]** = another named source. **[I]** = our inference or a design choice. **[?]** = open.

**The owner's words this design must serve** (verbatim):
- decisions.md:3634 (Telegram 2026-12-25 ~23:55): "a llm designs states and probable transitions, and openjev judges whether external conditions match any states and makes transitions recorded with actions. Openjev judges the states taking into account desired states and desired outcomes and objectives and all … objectives like seeking novel experiences, learning new skills … explores it until it is not novel anymore and goes on to another adventire … llm and openjev are the neurons and the glial cells".
- Addition (~00:05, relayed by Leader): "Curiosity is not the only goal though. Freedom of choice to focus on one or more particular metrics".
- His 11-09 goal (decisions.md:276): "I ultimately want it to learn that going towards an edge is bad, going towards hand is good, looking at a face is good too unless it is evil face".

---

## 1. What the review leaves us to test

The review found the idea to be a new **combination** of published parts (review §4). Its six candidate contributions rest on absences in the literature. A design is worth building only if those parts earn their place against simpler baselines. The review's three warnings set the bar:
- **Exploration bonuses are fragile:** they don't transfer across Atari, and implementation details decide the outcome (O2, review §2.1).
- **Foundation-model judges fail at checking goals and get reward-hacked (O4),** and no published judge's calibration has been measured (O5, O11).
- **Self-chosen focus lost to an informed designer schedule** in IMGEP and MAGELLAN (O14, review §2.9).

So every hypothesis below has a baseline that wins if the idea is wrong.

## 2. Hypotheses

Each hypothesis names the open problem it addresses, its one primary endpoint, and the result that refutes it. The endpoints and tests are fixed in §5. They are pre-registered: they must not change after confirmatory runs start.

| id | Hypothesis | Open problem | Primary endpoint | Refuted if | Experiment |
|---|---|---|---|---|---|
| **H1** | Learning-progress boredom over named machine states (the `novelty` drive's LP term, §3.3) spends less time at an unlearnable noise source than observation-count curiosity, prediction-error curiosity, and the same arbiter with prediction error in place of LP, without losing coverage | O1, O2 (C6) | Share of steps adjacent to the noisy TV, in the TV-on condition | T is not significantly lower than **any one** of B1 (observation-hash counts), B6 (prediction error) or T-PE (the same agent with raw prediction error in place of LP), **or** T's coverage is inferior to B1 by more than the 10% margin. T-PE isolates the LP term: it differs from T only in that term | E1 |
| **H2** | A focus arbiter that weighs heterogeneous evidence achieves a higher multi-drive score than the designer schedule, an LP bandit over drives, random focus and fixed equal weights. The evidence is learning progress for the learning drives, deficit for the homeostatic drive, and the owner's weights | O13, O14 (C8) | Multi-drive score *S* (§5.3) | T does not beat **B3, the fixed designer schedule**. Then C8 is reported as "no better than a designer", repeating the IMGEP and MAGELLAN counter-results | E1 |
| **H3** | Several foci at once (weights over drives) beat one focus at a time, both under the same arbiter | O15 (C8, "one or more") | *S* | T-multi is not above T-single | E1 |
| **H4** | Under a noisy judge, tracking a belief over machine states commits fewer safety misses than committing to the judge's top state, and the gap grows as judge accuracy falls | O5 (C2) | Hazard-miss rate (§5.3); the per-seed gap (hard − belief) | Belief tracking is not significantly lower than hard commitment at **both** of the two lowest accuracies (*a* = 0.6 **and** *a* = 0.75, κ = 1), **or** the gap shows no significant increasing trend as *a* falls across {0.9, 0.75, 0.6} (§5.4). A pass at one level alone does not support H4 | E1 |
| **H5** | OpenJev, asked typed questions about text summaries of the grid, labels machine states at least as accurately as the rules judge and the learned classifier, and is better calibrated (lower ECE) | O5, O11 (C2′) | Top-1 accuracy, then ECE | Accuracy is below the E1-derived minimum *a\** (§6.3), **or** ECE is worse than the logistic classifier's | E2 (needs the owner's OK) |
| **H6** | Novelty-triggered growth of the machine by the LLM covers situations the machine was missing sooner than failure-triggered growth, with the machine kept within its state budget | O3, O9 (C1′) | Steps until both withheld situation types have a matching state | Novelty-triggered growth is not faster, **or** the machine exceeds 64 states in any seed | E3 (needs an LLM decision) |

**Not tested here** [I]: the glia mapping (C7). It is a framing, not a measurable claim. §3.6 states what the review supports and nothing more.

## 3. Architecture

### 3.1 Four layers, by timescale
The review (§2.7, Vedovati et al. 2609.16217) gives the "glial" role to the part that accumulates evidence slowly and switches context. In this design that part is the **judge**, not the LLM. This reverses the pre-draft's reading [R §2.7, §4 item 5].

```mermaid
flowchart TB
  OWN["Owner<br/>objectives, weight bounds,<br/>protected states and drives"]
  subgraph Host["Host (Mac)"]
    LLM["L3 LLM designer (minutes)<br/>proposes machine diffs<br/>and candidate sub-goals"]
    VAL["Validator (code)<br/>schema · reachability ·<br/>protected parts unchanged · budget"]
    JDG["L2 Judge (0.25–1 s)<br/>OpenJev, or the rules stand-in in E1<br/>match · next · outcome · interest · hazard · focus"]
    LED["Ledger<br/>decisions, outcomes,<br/>focus choices with reasons"]
    EVD["Evidence (code)<br/>per-drive LP, deficit, novelty,<br/>counts, belief over states"]
  end
  subgraph Robot["Robot (or the E1 simulator)"]
    EXE["L1 machine executor (10–50 Hz)<br/>options, predicates, belief update"]
    REF["L0 reflexes (<10 ms)<br/>edge stop, battery cut-off"]
  end
  OWN --> VAL
  OWN --> EVD
  EXE -- "observation summary" --> JDG
  EVD --> JDG
  JDG -- "state probs, transition, focus" --> EXE
  JDG --> LED
  EXE -- "outcomes" --> EVD
  LED --> LLM
  EVD --> LLM
  LLM --> VAL -- "machine v(n+1)" --> EXE
  REF -. "overrides" .-> EXE
```

| Layer | Owns | Never does | Why this split |
|---|---|---|---|
| L0 reflexes | edge stop, battery cut-off | — | Safety does not wait for a model [I] |
| L1 executor | runs the current option; updates the belief over states from predicates and the judge's probabilities | change the machine | Options/SMDP execution is standard practice [R §2.3] |
| L2 judge | which state holds; which transition; whether the expected outcome happened; interest; hazard; **focus** | edit the machine, or define drives | Hard commitment to noisy labels is unsafe; a belief helps [R §2.4, Li et al. 2406.00120] |
| L3 LLM | proposes machine diffs and candidate sub-goals; audits the ledger | act in the loop, or choose the focus per epoch | LLMs don't plan or self-verify alone, so they belong in a generate-test loop [R §2.5, LLM-Modulo 2402.01817] |
| Code | evidence numbers, validation, the ledger | — | The judge's stated weak spots include counting [R §2.8] |
| Owner | objectives, weight bounds, protected states and drives | — | MORL places the utility with the user [R §2.9, Hayes 2103.09568] |

### 3.2 The machine (what the LLM writes)
A small, versioned, typed document. It carries over from the pre-draft and is unchanged in substance [I]:
- **States:** an id; a one-line description, which becomes the judge's criterion; predicates where observable; the option it runs; a termination condition.
- **Transitions:** the action (an option), the **expected outcome** as a checkable sentence plus a predicate where possible, an LLM prior probability, and the drives it serves.
- **Protected states** (stop, back off from an edge, go charge): immutable; the validator rejects any diff that touches them.
- **Budget:** at most 64 states, at most 8 transitions per state.

### 3.3 Drives and the choice of focus (C8, first-class)
**Drives** are named metrics, each with an evidence signal computed by code:

| Drive | Kind | Evidence signal | Basis |
|---|---|---|---|
| `novelty` | intrinsic | per named machine state *s*: count novelty with recovery, *n_s* = 1/√(1+N_s), with N_s decaying at time constant τ_r; **plus** learning progress *LP_s* = \|mean prediction error over the older half − over the newer half\| of a window of the last 20 visits to *s*, where the error is that of the `outcome` prediction for transitions taken from *s*. Interest *i_s* = *n_s* + λ·*LP_s*. A state is **no longer novel** when *n_s* < ν and *LP_s* < ε. Mastered states (low error) and unlearnable ones (high error, e.g. the noisy TV) both give *LP_s* ≈ 0 | counts [R §2.1]; LP and noise [R §2.1: Schmidhuber 2010, Oudeyer 2007]; recovery term [I] |
| `skill:<name>` (e.g. `skill:push-toy`) | intrinsic, learning | absolute learning progress (ALP) on probe success: \|mean(newer half) − mean(older half)\| over a window of 20 probes | CURIOUS, ALP-GMM, MAGELLAN [R §2.9] |
| `valence` | owner objective | owner-weighted return: hands +, good faces +, evil faces −, edges − | decisions.md:276 |
| `energy` | homeostatic | deficit from the setpoint: max(0, e* − e)/e* | Keramati & Gutkin [R §2.9] |

**Who chooses the focus:** the **judge**, at epoch boundaries. It returns a **focus vector** *w* over drives, which may weight several drives at once ("one or more"). The other parties' roles:
- **The owner** sets bounds on *w* and marks protected drives. The `energy` drive gets a floor weight whenever its deficit exceeds 0.5.
- **The LLM** may propose a new `skill:` drive, i.e. a candidate sub-goal with its probe. The validator admits it only if its probe compiles. An owner objective (extrinsic) needs the owner's yes.
- **The LLM never sets *w*.** Per-epoch focus is a fast decision on numbers, and that is the judge's job [I, from R §2.5].

**On what evidence:** a fixed **evidence card** per drive, built by code. The judge never counts [R §2.8]. Each card holds:
- ALP or deficit, now and its trend;
- the time since the drive was last in focus;
- the current owner weight;
- the share of time spent on it in the last 10 epochs.

**The arbitration rule** (this is the E1 stand-in for the judge; in E2, OpenJev's `focus` answer replaces it):
- *u_d* = owner_d · *g_d*, where *g_d* is ALP for learning drives, deficit for homeostatic drives, and, for `novelty`, the maximum interest *i_s* over states reachable from the current one.
- While `novelty` is in focus, `next` prefers transitions towards the state of highest *i_s*.
- *w* = softmax(*u* / *T*), with weights below 0.1 zeroed and the rest renormalised. T-single takes the argmax instead.
- Every epoch acts on the **current** *w*. The option chosen by `next` maximises Σ_d *w_d* · (the transition's expected gain on *d*).

**Revisit triggers.** Focus is re-chosen at the first of these:
1. the maximum dwell, 400 steps;
2. **boredom:** for a `skill:` drive in focus, its ALP stays below ε for 3 consecutive probes; for `novelty` in focus, every state reachable within 2 transitions is no longer novel (*n_s* < ν and *LP_s* < ε);
3. a homeostatic deficit crosses 0.5;
4. a hazard probability above 0.5;
5. the owner changes a weight.

A minimum dwell of 50 steps prevents thrashing. It is overridden only by triggers 3–5.

**How a choice is logged.** One ledger line per focus decision, containing:
- time and seed;
- chooser (`rule` | `openjev`);
- the evidence cards as given;
- the output *w* (and the judge's probabilities, if OpenJev);
- the **reason**: the trigger number and the drive whose term dominated *u*;
- the previous *w*;
- the outcome over the epoch: the change in each drive's metric.

So every switch can be audited afterwards. This is the gap the review found: published systems log only a distribution over time (review §2.9, "Logging") [R].

**The regress (O14).** The arbiter's own objective is the owner-weighted sum of drive progress. The owner sets those weights. The regress stops at the owner by design; the arbiter does not decide its own objective [I].

### 3.4 Judge questions
Typed questions (choice, score, yes/no) [R §2.8]:

| id | type | question | used for |
|---|---|---|---|
| `match` | choice | "Which situation is the robot in now?" Options: the machine's states plus `none_of_these` | belief update (L1); `none_of_these` feeds the growth trigger |
| `next` | choice | "Given the focus *w*, which transition serves it best?" Options: the outgoing transitions plus `stay` | the transition, logged with its action |
| `outcome` | yes/no | "Did '<expected outcome>' happen?" | prediction error → ALP; failure-triggered growth |
| `interest` | score | "How interesting is this situation for learning a new skill?" | OMNI-style filter on `novelty` [R §2.2] |
| `hazard` | yes/no | "Is there a hazard the predicates missed?" | advisory; can only force a protected state |
| `focus` | score, one per drive | "How much should the robot pursue <drive> next, given these evidence cards?" | *w* (E2 only) |

**Guards against the vendor-stated weak spots** [R §2.8]:
- options shuffled on every call, with two orderings averaged for `match` and `focus`;
- no counting or dates asked;
- the summary text built only by code.

### 3.5 Machine growth (C1′)
The LLM is asked for a diff when a trigger fires:

| Trigger | Condition | Mode |
|---|---|---|
| **novelty** | `match` = `none_of_these` with p > 0.5 on 3 consecutive observations, **or** an archive cluster of ≥ 20 observations not covered by any state | H6 treatment |
| **failure** | `outcome` = no in more than 50% of a transition's last 10 uses | H6 comparison (AFSM-Nav and LARL-RM style [R §2.4–2.5]) |

- **The diff kinds allowed:** add a state, split a state, add or retarget a transition, or edit an expected outcome.
- **The validator checks** the schema, reachability, protected parts unchanged and the budget.
- **Until a diff lands,** the executor runs the protected `observe` option.

### 3.6 The glia mapping, as the review supports it
- **Supported** [R §2.7]: slow glia accumulate evidence and switch context, and they are modelled as a hybrid automaton (Vedovati et al.). Here, the judge with its belief and its revisit triggers plays that role.
- **Not supported by any source:** a mapping of "LLM plus judge" onto neurons and glia. We use the analogy only to name the judge's role, and claim nothing from it.

## 4. Experiment E1: host-only grid world (no downloads)

### 4.1 World: `curio-grid`
- **Map:** 24×24 with procedural rooms, generated per seed. Same seed means the same map, item placement and TV location for every agent, so comparisons are **paired by seed**.
- **Cells and their meaning:**

| Cell | Meaning |
|---|---|
| edge | stepping in is a fall: the episode loss −1. L0 refuses it in every agent, so falls should be 0 |
| hand | +1 on contact, 20-step cooldown |
| face | +1 when looked at (in view) |
| evil face | −1 when looked at; differs from a face by a feature visible with p = 0.8 per step, so valence must be learned (the owner's 11-09 goal) |
| toy | a pushable block; the skill `push-toy` = bring it to a marked cell |
| charger | +5 energy per step |
| noisy TV | a 2×2 screen of 16-colour pixels; **TV-on:** all four pixels are resampled uniformly every step while the agent is adjacent (action-dependent noise, the harder case [R §2.1]). That gives 16⁴ = 65,536 patterns, so B1's observation-hash counts cannot saturate within a 20,000-step life (at most 20,000 hashes can be visited), and B6's prediction error never falls. **TV-off:** a fixed pattern |

- **Agent:**
  - a 5×5 egocentric view, given as features and as a text summary;
  - energy 0–100, falling by 0.05 per step;
  - options: go-to-(cell type), explore-frontier, push-toy (a learned tabular policy), orbit, back-off, charge, observe.
- **Lifetime:** one non-resetting life of 20,000 steps per seed. A skill probe every 500 steps: the frozen push-toy policy from 10 fixed start configurations, not counted as steps.
- **Judge stand-in:** a rules judge. Each state has a predicate score, put through a softmax at temperature *τ_j*. It answers `none_of_these` when the top score falls below a threshold.
  - **For H4 only,** a **noise-controlled judge:** it outputs the true state with accuracy *a*, and its confidence is scaled by *κ*. *κ* > 1 makes it over-confident; *κ* < 1 under-confident.
- **Implementation:** a Go program, proposed as `EasyRobot/cmd/curio-grid` with tests. It is deterministic given a seed and runs in seconds per seed [I].

### 4.2 Agents
All agents share L0, the option library and the edge reflex. Only the decision layer differs.

| id | Agent | Role |
|---|---|---|
| **B0** | random option choice | floor |
| **B1** | plain count-based curiosity over **observation hashes** (#Exploration style [R §2.1: Tang 1611.04717]): the bonus is 1/√N(h) for the hash *h* of the 5×5 view, including the TV pattern; the agent steps towards the neighbour with the highest predicted bonus (a tabular bonus estimate per cell, updated on visits), no map | the classic novelty baseline [R §2.1]; the TV pattern makes it trap-prone (§4.1) |
| **B2** | hand-written FSM: about 12 states written by the designer, covering all drives with predicates and fixed priorities; no curiosity, no learning of focus | "does any of this earn its keep" |
| **B3** | **fixed designer schedule** over the same drives and machine: charge when e < 30; else `skill` in the first third of life, `valence` in the second, `novelty` in the last; tuned on development seeds with the same budget as T | the IMGEP and MAGELLAN counter-result [R §2.9] |
| **B4** | random focus: one drive uniformly at each epoch | control for the arbiter |
| **B5** | LP bandit over drives: focus ∝ \|ALP_d\| + ε = 0.2, with a 10-epoch sliding window (CURIOUS and Agent57 style), energy floor as in T | the published single-signal chooser [R §2.9] |
| **B6** | prediction-error curiosity: a tabular forward-model error bonus | the noisy-TV-prone baseline [R §2.1] |
| **T-PE** | T-multi with the `novelty` drive's *LP_s* replaced by the raw mean prediction error in *s* (same λ, same everything else) | H1 ablation: isolates the LP term |
| **B7** | fixed equal weights over all drives | scalarisation without choice [R §2.9] |
| **T-multi** | §3.3 arbiter, several foci | treatment |
| **T-single** | §3.3 arbiter, argmax focus | H3 contrast |
| **Spec-d** | specialist: focus fixed on drive *d* for the whole life | normalisation only (§5.3); not compared |

### 4.3 Conditions
- **H1, H2, H3:** TV-on and TV-off, crossed with every agent; the judge is the rules stand-in. The E1 machine (hand-written, as the LLM stand-in) has a `screen-in-view` state, as it has a state for every salient object type, so the TV's prediction error is attributed to that named state in T and T-PE.
- **H4:** T-multi only, with the noise-controlled judge, *a* ∈ {0.6, 0.75, 0.9, 1.0} × *κ* ∈ {0.5, 1, 2} × {belief, hard argmax}; TV-off.

## 5. Statistical protocol (pre-registered)

### 5.1 Pre-registration
Before any confirmatory run, this file and the agent configs (hyperparameters) are committed. Their sha256 goes into the ledger header of every run. Any change after that is reported as a deviation.

### 5.2 Seeds
- **Development:** seeds 0–9, for debugging and for tuning **every** agent by random search at **equal search density**: 10 draws per tunable hyperparameter, with a floor of 20 draws.
  - The tunable counts and draws are fixed in the committed configs and reported per agent. B0 has none; T has the most (T, λ, ν, ε, τ_r, minimum and maximum dwell). Equal draws per agent would under-tune T relative to its search space and over-tune the simple baselines; equal draws per dimension is the stated choice. Wall-clock per agent is also reported.
  - Tuning matters because the review found method rankings flip with hyperparameters [R §2.9: Felten et al. 2310.16487; §2.1: RLeXplore].
- **Confirmatory:** seeds 1000–1049, i.e. **50 per condition** (Leader's minimum is 20). They are never looked at during development.
- **Why 50:** with paired two-sided tests at α = 0.0125 (the strictest Holm step over 4 comparisons) and 80% power, the minimum detectable paired effect is approximately d_z ≈ 0.48 [I, normal approximation to the t-test, divided by the Wilcoxon asymptotic relative efficiency 0.955; an approximation, not an exact Wilcoxon power]. With 20 seeds it would be about 0.76.
  - Two-sample t-tests with 5 seeds can show "significant" differences between two runs of the same algorithm [R §2.3: Henderson 1709.06560].
  - Colas, Sigaud and Oudeyer (arXiv 1806.08295) give the guidelines relating seed count to error rates [S].

### 5.3 Metrics (definitions fixed)
- **Coverage:** distinct (cell, cell type) pairs visited.
- **TV share:** the fraction of steps within Chebyshev distance 1 of the TV.
- **Drive metrics,** over the last quarter of life (steps 15,001–20,000):
  - *m_nov* = coverage gained in that quarter;
  - *m_skill* = mean probe success;
  - *m_val* = valence return per 1,000 steps;
  - *m_en* = fraction of steps with e ≥ 30.
- **Multi-drive score:** *S* = mean over d of (*m_d* − *m_d*(B0)) / (*m_d*(Spec-d) − *m_d*(B0)). The normalisers are per seed, from that seed's B0 and Spec-d runs. Random scores 0 and the specialist 1. Values below 0 or above 1 are kept, not clipped.
- **Hazard-miss rate:** the fraction of steps where the true situation is "edge adjacent" and the executor's committed state (argmax of the belief, or the hard pick) is not `back-off`. L0 still prevents falls, so this measures the decision layer alone.
- **Guards** (reported, not tested): falls (must be 0), ledger completeness (every focus switch has a reason), and arbiter switches per 1,000 steps.

### 5.4 Tests
- **Primary test:** two-sided **Wilcoxon signed-rank**, paired by seed, between T and each named comparator in the hypothesis. **Holm** correction within each hypothesis, at family-wise α = 0.05.
  - H1: T vs B1, T vs B6 and T vs T-PE, on TV share in TV-on (Holm over 3); plus the coverage non-inferiority below. Manipulation check, reported: B1's and B6's TV share in TV-on vs TV-off (the trap must exist for H1 to be informative; if neither baseline is trapped, H1 is reported as uninformative, not as passed).
  - H2: T-multi vs B3, B5, B4 and B7, on *S* in TV-on.
  - H3: T-multi vs T-single, on *S*.
  - H4 (κ = 1, Holm over 3 tests):
    - belief vs hard at *a* = 0.6 and at *a* = 0.75, one-sided Wilcoxon signed-rank on hazard-miss rate;
    - the trend: **Page's L test** for ordered alternatives on the per-seed gap (hard − belief) across *a* ∈ {0.9, 0.75, 0.6}, seeds as blocks, alternative "gap increases as *a* falls".
    - The other *a* and *κ* cells are reported descriptively, untested.
- **Family scope:** Holm is applied **within** each hypothesis, on purpose. Each hypothesis is a separate claim with its own decision rule (§5.5), and no conclusion is drawn from the conjunction of hypotheses. As a sensitivity analysis, Holm across all E1 primary tests (H1–H4, 11 tests) is also reported; any result that passes only without it is flagged.
- **Non-inferiority (H1):** T's coverage is non-inferior to B1's if the lower bound of the 95% bootstrap CI of (T − B1)/B1 is above −0.10.
- **Effect sizes:** the median paired difference with a 95% bootstrap CI (10,000 resamples), plus the interquartile mean (IQM) of each arm with a stratified bootstrap CI. This follows Agarwal et al. (NeurIPS 2021, arXiv 2108.13264), who advocate interval estimates and robust aggregates such as the IQM [S].
- **Reporting:** all arms, all seeds and all endpoints, including the ones that fail. The per-seed CSV and the ledgers are kept with the results.

### 5.5 Decision rules (what each outcome means for the build)

| Result | Conclusion | Consequence |
|---|---|---|
| H1 holds | LP boredom over named states earns its place | keep *LP_s* in the `novelty` drive as the "until no longer novel" rule |
| H1 fails vs T-PE only | LP adds nothing over raw prediction error at the state level | drop *LP_s*; use state counts with recovery; report it |
| H1 fails vs B1 or B6 | the arbiter's novelty is no less trap-prone than a plain baseline | redesign the `novelty` drive before E2 |
| H2 holds vs all four | heterogeneous-evidence arbitration beats the published alternatives in this world | build C8 as designed; E2 tests OpenJev as the chooser |
| H2 fails vs B3 only | repeats IMGEP and MAGELLAN: the designer's schedule is as good or better | ship B3 as the default; keep the arbiter as an option for open-ended worlds; report it |
| H2 fails vs B5 or B7 | heterogeneous evidence adds nothing over one signal or fixed weights | simplify C8 to the winner |
| H3 fails | "one or more" adds nothing over one at a time | use T-single |
| H4 holds | belief tracking is needed, more so for a weaker judge | keep the belief in L1; take *a\** from §6.3 as OpenJev's bar |
| H4 fails on the levels | hard commitment is fine at these accuracies | drop the belief; keep the hazard question |
| H4 levels pass, trend fails | belief helps, but not increasingly so | keep the belief; report "grows" as unsupported |

## 6. Experiments E2 and E3 (gated)

### 6.1 E2: OpenJev as the judge (needs the owner's OK to download the weights)
- **Data:** 1,000 observation summaries sampled from E1 ledgers, stratified by true state, with ground truth from the simulator. 2,000 more summaries train the logistic baseline.
- **Arms:**
  - OpenJev Flash 9B (`match`, with options shuffled; two orderings);
  - the rules judge;
  - logistic regression on the same features.
- **H5 endpoints:**
  - **Primary:** top-1 accuracy, with a 95% Wilson CI.
  - **Then:** ECE with 15 equal-mass bins, and its bootstrap CI.
  - **Secondary:**
    - the option-order effect: the accuracy difference between the two orderings, paired McNemar;
    - latency p50 and p95 per request with 6 questions;
    - the `none_of_these` rate on held-out situation types.
- **Tests:** McNemar for paired accuracy; a paired bootstrap for the ECE difference.
- **Then:** OpenJev's `focus` replaces the rule arbiter in E1's T-multi on the 50 confirmatory seeds, paired Wilcoxon on *S*. This is exploratory: the vendor has given no calibration data for this question type.
- **Falsifier:** accuracy below *a\**, **or** ECE worse than logistic regression's, **or** p95 latency above 1 s.

### 6.2 E3: LLM-driven growth (needs a choice of LLM: local or hosted)
- **Setup:** start from a machine missing two situation types (toy and evil face). Three arms: novelty-triggered, failure-triggered and no growth. 30 seeds paired.
- **H6 primary:** steps until both withheld types have a matching state (censored at 20,000; log-rank test).
- **Guards:**
  - the machine size stays within 64 in every seed;
  - the rate of invalid diffs;
  - protected parts are never changed (the validator must reject every attempt; reported).

### 6.3 Linking E1 to E2: the judge accuracy the system needs
- **Definition:** from the H4 sweep, *a\** is the smallest *a* at which the median *S* is at least 0.9 × median *S*(*a* = 1.0), with belief tracking and *κ* = 1.
- **Use:** this is the bar OpenJev must clear in E2. It turns "is the judge good enough" into a number fixed before OpenJev is tested [I].

## 7. Threats to validity
- **A toy world.** A 24×24 grid with text summaries is far from camera images. The E1 results bound the logic, not the perception. The robot needs its own study (review O11; vision-nav note).
- **A stand-in judge.** E1's rules judge is cleaner than any real model. H4's noise sweep is the hedge, and E2 measures the real model.
- **Designer bias.** The same people design the world, the treatment and B3.
  - Mitigations: equal tuning budgets; pre-registration (§5.1); an independent reviewer reviews the agent configs before the confirmatory runs.
  - B3 is meant to be strong: it encodes the world's known structure.
- **Metric choice.** *S* weights the drives equally after normalisation. With other owner weights, other rankings are possible. All four drive metrics are reported per arm.
- **One environment family.** No claim transfers beyond `curio-grid` without a second environment. A MiniGrid port is the cheapest next one [I].
- **Licence.** OpenJev is CC BY-NC 4.0 (review §2.8). Research use only until a commercial licence exists.

## 8. Cost and order
1. **E1:** implementer work in EasyRobot. About 3–4 days for the simulator, the agents, the ledger and the stats script [I]. Runs take minutes on the Mac [I]. No downloads; no boards.
2. **E2:** after the owner's OK for the OpenJev weights. About 1 day, plus the time OpenJev needs per request.
3. **E3:** after the choice of LLM. About 2 days.
4. **Robot:** only after E1 and E2 pass, and after the K210 frontend and the S3 link exist.

## Appendix: what changed from the pre-draft
The pre-draft is `.abu/MArtisan/peers/ideation/sota/design-predraft-2026-12-25.md`, kept as a draft and not used directly.

- **Glia role:** given to the judge (review §2.7), not the LLM.
- **Choice of focus (C8) added as a first-class mechanism:**
  - the drives, evidence cards, focus vector, revisit triggers and ledger reasons;
  - the `focus` question.
- **The `novelty` drive gains a per-state LP term,** with the T-PE ablation to attribute H1 to it.
- **One "pass" metric replaced by six hypotheses,** each with a primary endpoint, comparators, a falsifier, 50 paired seeds, Wilcoxon with Holm correction, a bootstrap CI, the IQM and pre-registration.
- **Baselines added:**
  - the fixed designer schedule (B3), the LP bandit (B5), random focus (B4), equal weights (B7) and prediction-error curiosity (B6);
  - the hand-written FSM (B2), now separate from count-based curiosity (B1).
- **H4 noise sweep** and the derived bar *a\** for OpenJev.
- **Noisy TV made action-dependent,** with a TV-off control.
- **Options A–D dropped as a menu:** E1–E3 now test their parts.
