---
type: research
status: draft (phase 1 of 2; for independent review)
owner: ideation
tags: [easyrobot, research, ideation, survey, state-of-the-art, llm, openjev, state-machine, reward-machines, options, curiosity, intrinsic-motivation, open-endedness, world-models, glia]
workstream: [W5, W6, W9]
created: 2026-12-25
updated: 2026-12-25
---

# LLM-designed state machines, a calibrated judge, and curiosity: a state-of-the-art review

**Phase 1 of 2.** This document reviews the published literature. It contains no design. The design (phase 2) is written only after an independent reviewer accepts this review (Leader's gate, 2026-12-25).

**The owner's idea** (decisions.md:3634, Telegram 2026-12-25 ~23:55, verbatim):
> "Did we discuss about a system where a llm designs states and probable transitions, and openjev judges whether external conditions match any states and makes transitions recorded with actions. Openjev judges the states taking into account desired states and desired outcomes and objectives and all? Imagine a robot exploring an environment and it has objectives like seeking novel experiences, learning new skills and so on. And it goes about and finds somethig novel and explores it until it is not novel anymore and goes on to another adventire? Like llm and openjev are the neurons and the glial cells or smth smtg"

**The owner's bar** (2026-12-25, relayed by Leader, verbatim): "Design the system i described but not until you bring it to adequate scientific quality and do a proper research what is the state of art".

## How to read this review

**Evidence grades,** given for every key result:
- **R:** independently replicated or re-run by another group, with that group's paper cited.
- **P:** partly replicated. Either a different group re-ran it in a different setting or at a smaller budget, or only the same group re-ran it.
- **S:** a single paper; no independent re-run found by the searches listed in the evidence files.
- **C:** contradicted, or failed to transfer, in an independent re-run.
- **V:** a vendor claim; not peer reviewed.

**Where a claim comes from:**
- Every number below comes from the primary source named beside it. "Abstract" means only the abstract was read; "results" means the results section or table was read.
- Statements marked *(inference)* are ours.
- 2026 preprints (arXiv 26xx) are not peer reviewed unless a venue is named.

**Method:**
- **Collection:** five evidence-collection passes, one per area, each run twice: a first pass, then a deepening pass for results tables and replications. Two more passes (2026-12-25 23:49–23:55 EET) cover the owner's later addition on choice of focus (§2.9).
- **Protocol:** each source was opened at its primary URL, given one exact quote, and searched for replications by named queries.
- **Evidence files:** `.abu/MArtisan/peers/ideation/sota/{curiosity,openended,hrl_automata,llm_plan,world_glia,autotelic_goals,multiobj_drives}.md`. These hold every quote, the opened URLs, the search queries and their times (2026-12-25, 23:00–23:55 EET).
- **Integrator's own re-check** before writing: 38 quotes and numbers re-fetched from the primary pages with `curl` and string-matched. All 38 matched. The list is in Appendix B.

**Limits of this review:**
1. About half of the 122 source blocks rest on the abstract plus targeted sections, not a full read.
2. "No replication found" means our searches (listed per source) found none. It does not mean none exists.
3. The review covers English-language, openly accessible sources. Proprietary industrial work is invisible to it.
4. One position paper could not be opened at all (LeCun 2022, OpenReview blocked the fetch), and one book was seen at title level only (Computational Glioscience). Both are flagged where used.

---

## 1. The idea, decomposed

The owner's idea is a composition. To compare it with the literature, we split it into eight components. The labels are ours; the content is his.

| id | Component | His words |
|---|---|---|
| C1 | An LLM authors a state machine: states and probable transitions | "a llm designs states and probable transitions" |
| C2 | A separate model judges which state the current external conditions match | "openjev judges whether external conditions match any states" |
| C3 | The judge chooses transitions by weighing desired states, outcomes and objectives | "taking into account desired states and desired outcomes and objectives and all" |
| C4 | Transitions are executed and recorded together with their actions | "makes transitions recorded with actions" |
| C5 | Intrinsic objectives: novelty and skill learning | "objectives like seeking novel experiences, learning new skills" |
| C6 | A stopping rule: explore a novel thing until it is no longer novel, then move on | "explores it until it is not novel anymore and goes on to another adventire" |
| C7 | Two cooperating systems of different kinds | "llm and openjev are the neurons and the glial cells" |
| C8 | Curiosity is one drive among several; the agent chooses which metric or metrics to focus on, and when to switch | "Curiosity is not the only goal though. Freedom of choice to focus on one or more particular metrics" |

The deployment target is EasyRobot's TinyGo robots (K210, ESP32-S3) with a Mac host. That is a constraint of the project, not part of his statement. It is used only in §4.

---

## 2. The state of the art, by area

### 2.1 Intrinsic motivation and curiosity (C5, C6)

**Theory.**
- Schmidhuber (SAB 1991) gave the first neural "curious" controller. In its simple form it rewards the controller "whenever the model network fails to correctly predict the environment". The paper already describes the need for boredom.
- Schmidhuber (IEEE TAMD 2010, DOI 10.1109/TAMD.2010.2056368) formalises intrinsic reward as the *improvement* of a world model's prediction or compression. Fully known data and pure noise are therefore both boring.
- This is the formal version of C6.

**Learning progress on real robots.**
- Intelligent Adaptive Curiosity (Oudeyer, Kaplan, Hafner, IEEE TEC 2007, DOI 10.1109/TEVC.2006.890271): a robot chooses sensorimotor regions by their learning progress. In the Playground experiment (an AIBO on a play mat) it "first spends time in situations which are easy to learn, then shifts its attention progressively to situations of increasing difficulty, avoiding situations in which nothing can be learned".
- SAGG-RIAC (Baranes & Oudeyer, RAS 2013, arXiv 1301.4862): the robot picks self-generated goals by competence progress.
- IMGEP (Forestier et al., JMLR 2022, arXiv 1708.02190): the robot explores goal spaces "with several hundred continuous dimensions and with distractors" on a real humanoid.
- The evidence is qualitative trajectories plus within-group comparisons.
- **Grade S** for each: all three come from one research group, and no independent re-run was found.

**Prediction-error and novelty bonuses in deep RL.**

| Method | Measured (primary source) | Grade |
|---|---|---|
| ICM (Pathak et al., ICML 2017, arXiv 1705.05363) | VizDoom, very sparse reward: A3C and pixel-space ICM "never succeed", ICM gets "a perfect score in 66% of the random runs"; 3 runs per algorithm; no Atari numbers in the paper (results) | **C/P.** In Taïga et al. (arXiv 2109.11052, ICLR 2020), re-run on Rainbow over Atari, "Only ICM is unable to surpass the baselines by a large margin" on Montezuma's Revenge, and on easy games RND and ICM "consistently match ϵ-greedy exploration but never beat it" |
| RND (Burda et al., ICLR 2019, arXiv 1810.12894) | Montezuma's Revenge mean return 8,152 vs PPO 2,497 and average human 4,753; best run mean 10,070; 3–10 seeds; the authors report "a large discrepancy in performance" across 10 seeds (results, Table 1) | **P.** Taïga et al.: RND "does not lead to higher performance over the older pseudo-count method" on Rainbow. RLeXplore (arXiv 2405.19548): "RND achieves zero rewards in SMB if observations are not normalized with RMS" |
| Pseudo-counts, CTS (Bellemare et al., NeurIPS 2016, arXiv 1606.01868) | DQN+CTS explores 15 of 24 rooms of Montezuma level 1 within 50M frames; A3C fails on 15 of 60 games without the bonus and 10 with it (results) | **P.** Taïga et al.: RND, CTS and PixelCNN "all average close to 5000 points" on Montezuma, but CTS "performing worse on every game except Seaquest" among easy games |
| PixelCNN counts (Ostrovski et al., ICML 2017, arXiv 1703.01310) | Montezuma max score over 150M frames, 3 seeds: CTS 3,705.5, PixelCNN 2,514.3; the authors credit the mixed Monte Carlo update as "a powerful facilitator of exploration" (results) | **P** (Taïga et al., as above) |
| #Exploration, hash counts (Tang et al., NeurIPS 2017, arXiv 1611.04717) | Montezuma 0–238 across variants (Table 1; column order reconstructed from text, flagged in the evidence file) | **S** |
| NGU (Badia et al., ICLR 2020, arXiv 2002.06038) | Episodic kNN memory plus lifelong RND novelty; 35B frames, 3 seeds; Pitfall! up to 15.2k (first non-zero without demos); Montezuma 10.4k ± 1.6k vs best baseline 11.6k (results) | **S** |
| Agent57 (Badia et al., ICML 2020, arXiv 2003.13350) | All 57 Atari games above human; a meta-controller adapts the explore/exploit trade-off; 6 seeds; Skiing needed 78B frames (results) | **S** |

**The noisy-TV problem.**
- Burda et al. (arXiv 1808.04355), 54 environments: "the presence of the TV drastically slows down learning".
- Mavor-Parker et al. (ICML 2022, arXiv 2102.04399), an independent group, confirm the failure: curiosity is "known to fail when faced with action-dependent noise sources". Their aleatoric-uncertainty agent "circumvent[s] action-dependent stochastic traps".
- **Grade R** for the failure mode; **S** for the fix.
- This bears directly on C6. A "no longer novel" rule built on raw prediction error never fires on noise. A learning-progress rule does, in theory (Schmidhuber 2010; Oudeyer 2007). On a robot, the only evidence is from one group (inference from the grades above).

**Re-evaluations.**
- Taïga et al. (arXiv 2109.11052, ICLR 2020) re-ran four bonus methods in one framework and concluded: "recent gains in Montezuma's Revenge may be better attributed to architecture change, rather than better exploration schemes".
- RLeXplore (arXiv 2405.19548, 2024) re-implemented eight intrinsic rewards over 10 seeds. Implementation details decided whether methods worked at all; episodic bonuses (E3B, RIDE) were best on SuperMarioBros and MiniGrid.
- Henaff et al. (ICML 2023, PMLR 202): episodic bonuses suit settings with little structure shared across episodes, global ones suit a lot of shared structure, and combining them is more robust (abstract).
- **The state of the field:** novelty bonuses help in very sparse-reward settings, can hurt in easy ones, and are fragile to implementation.

### 2.2 Open-endedness and LLM-guided exploration (C5, C6, C1, C2)

**Classical, no LLM.**
- **Novelty search** (Lehman & Stanley, Evolutionary Computation 2011, DOI 10.1162/EVCO_a_00025):
  - It solved the hard deceptive maze in "39 out of 40 runs"; fitness search "can almost never solve it".
  - On a maze with no outer walls (an unbounded behaviour space), novelty search solved 5 of 100 and fitness search 2 of 100.
  - So novelty-seeking needs a bounded behaviour space.
  - The paper reports a replication by Mouret 2009 (not opened). **P.**
- **MAP-Elites** (Mouret & Clune, arXiv 1504.04909): keeps the best solution per cell of a feature grid. It was significantly better than three controls on four criteria (p < 1e-7, 20 runs, neural-network domain only). **S.**
- **POET and Enhanced POET** (arXiv 1901.01753; 2003.08536):
  - They co-evolve environments and agents.
  - Direct ES on POET's environments scored at best 17.9–39.6 against a success threshold of 230 that POET exceeded.
  - Original POET's count of novel environments created and solved (ANNECS) plateaus after about 20,000 iterations; Enhanced POET's keeps growing.
  - **P** (same group only).
- **Go-Explore** (arXiv 1901.10995; Nature 2021, DOI 10.1038/s41586-020-03157-9 / arXiv 2004.12919):
  - It keeps an archive of reached states, returns to a promising one, then explores from it.
  - Robustified Montezuma score 43,791 (previous best 11,618). With domain knowledge, 1,731,645.
  - **P/C.**
    - Time-Myopic Go-Explore (arXiv 2301.05635) re-ran the official code at a 1M-frame budget: Montezuma 2,303.
    - Latent Go-Explore (ICML 2023, arXiv 2208.14928) shows it "can completely fail" with an uninformative cell partition.
    - The headline scores have not been independently re-run.

**Foundation models as the judge of what to explore.**

| Work | What the model does | Measured | Grade |
|---|---|---|---|
| ELLM (Du et al., ICML 2023, arXiv 2302.06692) | An LLM suggests goals from a text description of the state; reaching them is rewarded | Crafter: about 6 achievements per episode vs about 9 for the ground-truth oracle and fewer than 3 for APT/RND/Novelty; 5 seeds. About 30% of suggested goals violate context (13.6%) or common sense (16.4%) (results) | **C** outside Crafter: Bougie et al. (ACML 2024) re-implemented it on MiniGrid/MiniHack, e.g. LavaCrossing-Ring 0.11 ± 0.08 vs APT 0.98 ± 0.10, citing "the difficulty of assessing when a goal was achieved" |
| OMNI (Zhang et al., ICLR 2024, arXiv 2306.01711) | Learning-progress task sampling filtered by a foundation-model "model of interestingness" | Crafter: 82 tasks learned (CI 80–87) vs 55 for learning progress alone and 4 for uniform; 14 vs 9 interesting tasks; 10 seeds; Mann-Whitney p < 1e-3 (results) | **S** |
| OMNI-EPIC (Faldor et al., ICLR 2025, arXiv 2405.15568) | Foundation models write environment and reward code; an interestingness model and a success detector filter | Diversity and progress significantly higher (p < 0.05), but "Each method is run with simulated learning, repeated 3 times" (results) | **S** (weak: 3 runs, simulated learning) |
| Intelligent Go-Explore (Lu, Hu, Clune, arXiv 2405.15143) | A foundation model picks archive states to return to, actions, and which new states are interesting | Game of 24 at 100%, "70.8% faster than classic graph search"; BabyAI, TextWorld (results, partial) | **S** |
| Voyager (Wang et al., arXiv 2305.16291) | A GPT-4 automatic curriculum, a code skill library, self-verification | Minecraft: 63 unique items in 160 iterations, 3.3× the baselines; tech-tree milestones up to 15.3× faster; 3 runs (results) | **P/C.** Odyssey (IJCAI 2025, arXiv 2407.15325) re-ran it only with GPT-4o-mini and GPT-3.5 (GPT-4 too costly); the cheaper re-runs do worse |
| Motif (Klissarov et al., ICLR 2024, arXiv 2310.00166) | Llama 2 70B pairwise preferences over game-message captions, distilled into intrinsic reward | NetHack: about 30% oracle-task success with intrinsic plus game reward. **Reward hack:** on the oracle task the agent "almost never goes past the first level"; it eats a mold to hallucinate and sees a monster as the oracle ("misalignment by composition") (results, §4.2, App. H.1) | **P.** ONI (RLC 2025, arXiv 2410.23022) re-ran it with the official code and matched it; one shared co-author |
| SENSEI (Sancaktar et al., ICML 2025, arXiv 2503.01584) | VLM interestingness rankings distilled into reward, plus world-model epistemic uncertainty | More object interactions than Plan2Explore/RND on MiniHack and Robodesk; 10 and 3 seeds (results; counts not extracted) | **S** |
| IVE (Lee et al., arXiv 2505.07815) | A VLM turns scenes into scene graphs and imagines novel configurations; a separate step verifies plausibility; skills execute, including on a real tabletop | VIMA Bench: downstream success 58.33% vs 8.33% for SAC+RND and 50% for human demonstrations; state entropy 4.1–7.8× the RL baselines (results) | **S** |

**What this area shows** (inference from the rows above):
- Foundation models are now routinely used as the judge of interestingness and of goal achievement.
- The best-documented weak point is the judge itself:
  - ELLM's goal-completion check fails outside its benchmark.
  - Motif's preference reward is hacked.
  - OMNI-EPIC's evidence rests on 3 simulated runs.
- None of these systems reports the judge's calibration.

### 2.3 Options and hierarchical RL (C1, C4, C6)

- **The options framework** (Sutton, Precup, Singh, AIJ 1999, DOI 10.1016/S0004-3702(99)00052-1): an option is a closed-loop policy with an initiation set and a termination condition. A set of options over an MDP "constitutes a semi-Markov decision process". Theory, no grade.
- **Mapping** *(inference)*: each state of the owner's machine, together with the behaviour run in it, is an option, and C6 is that option's termination condition.

| Work | Measured | Grade |
|---|---|---|
| Option-critic (Bacon et al., AAAI 2017, arXiv 1609.05140) | Learns options and termination end to end; beats DQN on 3 of 4 Atari games; four-rooms averaged over 350 runs (results) | **P/C.** Liu, Jing et al. (arXiv 2609.05508, 2026) reproduce "more options help", but find "the termination rule option-critic learns by maximising return contributes nothing" |
| FeUdal Networks (Vezhnevets et al., ICML 2017, arXiv 1703.01161) | Manager/worker with latent goals; Montezuma up to 2,600 points; top 5 of 100 hyper-parameter runs shown (results) | **C** in transfer: HIRO's re-implementation scores 0.01 ± 0.01 on Ant Gather and 0.0 on Ant Maze/Push/Fall |
| HIRO (Nachum et al., NeurIPS 2018, arXiv 1805.08296) | Ant Gather 3.02 ± 1.49, Maze 0.99 ± 0.01, Push 0.92 ± 0.04, Fall 0.66 ± 0.07; 10 seeds (Table 1, re-checked) | **C** outside its setting: HiPPO (ICLR 2020, arXiv 1906.05862) finds "poor performance" and sensitivity to having the ground-truth (x, y) position in the goal space |
| DIAYN (Eysenbach et al., ICLR 2019, arXiv 1802.06070) | Reward-free skill discovery; 5 seeds (results) | **C** qualitatively: LSD (ICLR 2022, arXiv 2202.00914) finds DIAYN "simply learns to take various postures in place rather than learning locomotion skills" on Ant |

**What this area shows:**
- Learned option termination (the learned "when to leave") contributes little in the one 2026 analysis that tested it.
- Goal-conditioned HRL depends on a hand-chosen goal space.
- Skill discovery by mutual information drifts to static skills.
- All three point to the termination rule, the goal space and the skill vocabulary as unsolved by learning alone. These are the parts the owner assigns to an LLM and a judge *(inference)*.
- **Background on evidence quality:** Henderson et al. (AAAI 2018, arXiv 1709.06560) show two groups of 5 seeds of the same algorithm differing significantly (t = −9.09, p = 0.0016). Most papers in §2.2–2.4 use 3–10 seeds.

### 2.4 Automata and reward machines, learned and LLM-generated (C1, C2, C4)

This is the literature closest to the owner's C1 + C2. In it, a finite state machine is a first-class object of RL.

**Reward machines (RMs).**
- Toro Icarte et al. (ICML 2018, PMLR v80; JAIR 2022, arXiv 2010.03950):
  - An RM is a finite state machine over propositional events that exposes the reward structure.
  - The QRM and CRM methods learn per-machine-state values from every experience and converge to optimal where options-based HRL ends suboptimal.
  - Office world: 60 trials. Half-Cheetah: 20 runs. Cost: CRM is about 4–5× slower per step.
  - **P** (same group only).
- The machine needs a **labelling function** that says which propositions hold now. This is the exact role of the owner's C2.

**Learning the machine from experience.**
- LRM (Toro Icarte et al., NeurIPS 2019; extended as arXiv 2112.09477), 30 runs.
- JIRP (Xu et al., ICAPS 2020, arXiv 1909.05912): optimal within 100k steps while baselines stay near zero up to 2M steps; 10 runs.
- DeepSynth (Hasanbeig et al., AAAI 2021, arXiv 1911.10244): synthesises a DFA from traces. On Montezuma it works only with its intrinsic reward; "DQN, OC, RM and DeepSynth-NI remain flat".
- Grades **S/P**: different groups agree in direction, with no exact re-runs.
- DeepSynth is the clearest published case where automaton structure plus intrinsic novelty succeeds and either alone fails *(inference from its Fig. 5)*.

**Belief over machine states with noisy labels.**
- Li et al. (NeurIPS 2024, arXiv 2406.00120): with an imperfect labeller, the machine state is hidden, so the problem is a POMDP.
- Tracking a probability over machine states (their TDM method) "achieves similar sample efficiency and final performance to the Oracle agent that has access to the ground truth". The naive approach behaves unsafely, e.g. running a red light. 8 runs.
- **S.**
- This is the strongest published evidence that **probabilistic state-matching (C2) matters**.

**LLM-generated machines.**

| Work | What the LLM does | Measured | Grade |
|---|---|---|---|
| LARL-RM (Alsadat et al., arXiv 2402.07069) | A GPT-series model drafts a DFA of domain knowledge; counterexamples correct it in closed loop | 30% faster convergence in two gridworld case studies; 5 runs; it "converges to the optimal policy faster" with compatible or incompatible drafts (results) | **S** |
| Counting Reward Automata (Bester et al., AAAI 2025 workshop, arXiv 2312.11364) | ChatGPT turns language into counter-augmented automata (beyond regular languages) | 40 trials on LetterEnv; numbers only in figures | **S** |
| ARM-FM (Castanyer et al., ICLR 2026, arXiv 2510.14176) | GPT-4o generates language-aligned RMs: automaton, Python labelling functions, a language instruction per state | Solves hard MiniGrid tasks where DQN, DQN+ICM and an LLM-as-agent (ReAct) make no progress; also 3D Craftium and Meta-World; "averaged over 3 independent random seeds" (results) | **S** |
| RM-VLM (Parac et al., arXiv 2611.08308, Nov 2026) | An LLM writes propositions and an RM from the task text; **a VLM is the labelling function**; the agent "maintains an RM state belief, a probability distribution over the agent's possible positions in the automaton, rather than committing to a single RM state" | Near-perfect on gridworld tasks; above 0.65 success on 3 of 4 manipulation tasks; 5 seeds (results) | **S** (weeks old, no venue) |
| Eureka (Ma et al., ICLR 2024, arXiv 2310.12931) | GPT-4 evolves reward code | Beats human rewards on 83% of 29 environments, 52% average normalised improvement (abstract) | **P.** Independent re-run (arXiv 2511.19355): beating the original rewards needs a multi-run strategy |
| Language to Rewards (Yu et al., CoRL 2023, arXiv 2306.08647) | The LLM sets reward parameters for MPC | 90% of 17 tasks vs 50% for a Code-as-Policies baseline (abstract) | **S** |

### 2.5 LLM planners, generated FSMs and behaviour trees, and critics (C1, C2, C3)

**LLM proposes, a learned critic grounds.**
- SayCan (Ahn et al., CoRL 2022, arXiv 2204.01691):
  - It multiplies the LLM's "is this skill useful" score by a learned value function's "can it succeed here".
  - Planning 84% and execution 74% on 101 instructions in a mock kitchen; 81% and 60% in a real kitchen (re-checked against the PDF).
  - 65% of errors came from the LLM and 35% from the affordance model.
  - **P:** VP² (EMNLP 2023) re-implemented the SayCan score in simulation. There, with a trained affordance model, SayCan "only performs slightly better than Ignore", a baseline that ignores observations.
- SayCan is the earliest working instance of C2/C3's split. Its critic is per-skill and has no concept of objectives or novelty.

**Closed-loop and code-writing planners.**
- **Inner Monologue** (arXiv 2207.05608): real tabletop success went from 20% (LLM only) to 90% with object and success feedback. **P** (LLM-State, arXiv 2311.17406, windowed re-run: 65%).
- **Code as Policies** (ICRA 2023, arXiv 2209.07753): long-horizon unseen split 80.0 vs NL planner 64.0 vs CLIPort 0.0. **P:** in Statler's re-run (arXiv 2306.17840), CaP scores about 1.0 on tasks without hidden state but 0.31/0.05/0.00 on tasks that need it.
- **ProgPrompt** (arXiv 2209.11302): VirtualHome success 0.40 with Codex. **P** (85% with replanning in LLM-State's re-run).

**Critiques of LLM planning.**
- Valmeekam et al. (NeurIPS 2023, arXiv 2305.15771): GPT-4 generated executable plans at "an average success rate of ~12% across the domains". On Blocksworld it fell from 34.3% to 4.3% when object names were disguised.
- The follow-up (arXiv 2409.13373): o1-preview reaches 97.8% on Blocksworld but 23.63% on larger problems, at 40 s per problem vs 0.265 s for a classical planner.
- LLM-Modulo (ICML 2024 position, arXiv 2402.01817): "auto-regressive LLMs cannot, by themselves, do planning or self-verification", so they belong in a generate-test loop with external critics.
- LLM+P (arXiv 2304.11477): an LLM writes PDDL for a sound planner. TIC (arXiv 2402.06608) independently shows this translation drops to 0 on 5 of 7 domains under paraphrase. **C** for robustness.

**LLM-generated control structures.**
- **BTGenBot** (IROS 2024, arXiv 2403.12761): ≤7B fine-tuned models generate behaviour trees; syntactic correctness 86% after fine-tuning (CodeLlama, zero-shot). **P** (re-run by the GPSFSM group: 54% successful).
- **BTGenBot-2** (arXiv 2602.01870): a 1B model at 90.38% zero-shot on the authors' own 52-task benchmark. **S.**
- **GPSFSM** (Ratnayake et al., arXiv 2607.15674):
  - "the first GPSFSM framework for robotics": an LLM generates partially specified FSMs with event-triggered transitions, executed by a validating engine on ROS 2.
  - The authors report 90% success / 10% partial with GPT models vs BTGenBot's 54/11/34 on 5 navigation tasks (10 runs each, human-judged).
  - **S.**
- **AFSM-Nav** (IROS 2026; conference PDF, no arXiv id seen):
  - An 8B LLM builds a target-specific FSM from skills and **repairs it locally at runtime**.
  - HM3D ObjectNav: 67.05% success, falling to 58.7% without self-repair.
  - **S.**
- **Serialized state machines** (arXiv 2503.05114): up to 98% vs 60% on long-horizon puzzle tasks (abstract). **S.**

**Calibration in the loop.**
- KnowNo (CoRL 2023, arXiv 2307.01928): conformal prediction over the LLM planner's own option scores gives a calibrated set of next steps, with "statistical guarantees on task completion".
- **P:** IntroPlan (NeurIPS 2024) re-ran it. KnowNo met its 85% target (84.5%) but asked for help in 77.5% of cases, and over-asked 51.3% of the time.
- This is the only published robot-planning work we found that evaluates calibration. There, the calibration comes from the planner itself, not from a separate judge model.

**State tracking.** Statler (ICRA 2024, arXiv 2306.17840) has the LLM keep an explicit world-state text. It beats Code as Policies on tasks with hidden state (episode success 0.50/0.40/0.55 vs 0.00). **S.**

**Brain-inspired planner modules.** Modular Agentic Planner (Webb, Mondal, Momennejad, Nature Communications 2025, DOI 10.1038/s41467-025-63804-5):
- Planning is split into LLM modules for state prediction, state evaluation, conflict monitoring and others, by analogy to prefrontal brain regions.
- Finding: "LLMs are often capable of carrying out these functions in isolation, but struggle to autonomously coordinate them in the service of a goal" (abstract).
- **S.**

### 2.6 World models, with JEPA as a contrast (alternative to C1)

The main alternative to an LLM-written symbolic machine is a **learned** world model.

- **DreamerV3** (arXiv 2301.04104; Nature 640:647–653, 2025, DOI 10.1038/s41586-025-08744-2):
  - One configuration beats specialised methods on over 150 tasks.
  - "All the Dreamer agents we trained on Minecraft discover diamonds in 100M environment steps", on one A100 for 9 days (re-checked).
  - **S:** peer reviewed, no independent replication found.
- **DayDreamer** (CoRL 2022, arXiv 2206.14176): learns online on four real robots.
  - An A1 quadruped learns to "roll off its back, stand up, and walk from scratch and without resets in only 1 hour" (re-checked).
  - A UR5 picks 2.5 objects per minute after 8 hours.
  - **S.**
- **Plan2Explore** (ICML 2020, arXiv 2005.05960): explores toward expected novelty, measured as ensemble disagreement, which falls as the model learns. It is a learned counterpart of C6. **S.**
- **JEPA** (LeCun 2022, OpenReview BZ5a1r-kVsf): **not opened** (the fetch was blocked); its content is not used in this review.
  - I-JEPA (CVPR 2023, arXiv 2301.08243) predicts in a learned embedding space.
  - V-JEPA 2-AC (arXiv 2506.09985) plans zero-shot on two Franka arms: pick-and-place 80% (cup) and 65% (box) vs Octo 15% and 10%, over 10 trials per task. It "requires only 16 seconds per action" vs 4 minutes for a video-generation model (re-checked). **S.**
- **The contrast** *(inference)*: learned models have the strongest results on long horizons and sparse reward, but their states are unnamed vectors. The owner's states are named, inspectable and editable by language, which is a different trade-off. No source compares the two on the same task.

### 2.7 The glia analogy (C7): does a computational literature exist?

**Yes.** It exists under the names *computational glioscience* (De Pittà & Berry, eds., Springer 2019, DOI 10.1007/978-3-030-00817-8; seen at title level only) and *Artificial Neuron-Glia Networks* (Porto-Pazos et al., PLoS One 2011, DOI 10.1371/journal.pone.0019109).

| Source | Claim (abstract) | Kind |
|---|---|---|
| Araque et al., Trends Neurosci 1999, DOI 10.1016/S0166-2236(98)01349-6 | Astrocytes are "integral modulatory elements of tripartite synapses" | biology review |
| Porto-Pazos et al. 2011 | Artificial astrocytes raise classification performance; this "established the concept of Artificial Neuron-Glia Networks" | AI experiment |
| De Pittà & Brunel, PNAS 2022, DOI 10.1073/pnas.2207912119 | Glia–synapse interactions create multiple stable states that hold working memory | theory/simulation |
| Kozachkov, Kastanenka, Krotov, PNAS 2023, DOI 10.1073/pnas.2219150120 | "neuron-astrocyte networks can naturally perform the core computation of a Transformer" | theory |
| Kozachkov, Slotine, Krotov, PNAS 2025, arXiv 2311.08135 | Astrocyte processes could store memories, as a Dense Associative Memory | theory |
| Rangel-Gomez et al., J Neurosci 2024, DOI 10.1523/JNEUROSCI.1231-24.2024 | Astrocytic calcium and metabolic coupling are linked to synaptic strength and learning | review |
| arXiv 2501.14539 (2025) | A slow, astrocyte-inspired meta-plasticity decides which neuron properties a fast plasticity tunes (learning-to-learn) | model |
| **Vedovati, Monosov, Papouin, Ching, arXiv 2609.16217 (Sep 2026)** | In a two-level neural–astrocyte network trained on a multi-context RL task, astrocytes accumulate evidence of a context change and then switch the neural dynamics: "these mechanisms amount to a hybrid automaton, in which uncertainty accumulates until, eventually, the neural dynamics are switched to a new context" (re-checked) | model, preprint |

**Findings:**
1. "Fast neurons, slow glia that modulate them" is a published computational framing. It has no single name; it appears as two-timescale astrocyte modulation.
2. The closest match to the owner's mapping is Vedovati et al.: slow glia decide **which discrete state (context) holds** and trigger the switch. In the owner's terms that is OpenJev's role (C2), not the LLM's.
3. In the best-known AI mapping (Kozachkov et al.), astrocytes are part of the attention computation, i.e. the Transformer side.
4. We found no paper mapping neurons and glia onto "LLM plus small calibrated judge". The searches are listed in `world_glia.md`. Absence is a search result, not proof.

### 2.8 The proposed judge: Jev and OpenJev (C2, C3)

No peer-reviewed paper exists. All of the following is **V** (vendor claim) unless marked.
- **Jev (TypeSafe):** a "System One" model. Given a state and typed questions (choice, score, yes/no, box), it returns probabilities, not text (docs.typesafe.ai).
- **OpenJev** (Loop AI, independent of TypeSafe; CC BY-NC 4.0):
  - 27B scores 84.0% on the vendor's own 10,000-question set, vs hosted Jev at 85.4%.
  - Flash 9B: "about a quarter of a second per decision on a Mac" (huggingface.co/openjev; `.abu/MArtisan/ux/research/JEV/REPORT.md`).
- **Third-party:** JevBench (github.com/fstandhartinger/jevbench) states it is independent of TypeSafe; it is not peer reviewed.
  - A JevBench-public report scores 197/231 for an Open-Jev 27B and 200/231 for Jev 1.13.
  - That report is about a **different** model of the same name (Zefan-Cai's Open-Jev).
- **Weak spots TypeSafe states itself:** option-order bias, adversarial state, counting and dates.
- **No evaluation exists** of Jev or OpenJev on robot state recognition, on calibration under distribution shift, or on transition selection.

### 2.9 Choice of focus among several drives and metrics (C8)

The owner's later addition: curiosity is one drive among several, and the agent chooses which metric or metrics to pursue, and when to switch. Four literatures each answer part of the question "who chooses the focus, on what evidence, and how is the choice logged and revisited". Evidence files: `autotelic_goals.md` (14 blocks) and `multiobj_drives.md` (13 blocks).

**Autotelic agents: the agent picks its own goals, usually by learning progress (LP).**

| Work | Who chooses, on what evidence | What was measured | Grade |
|---|---|---|---|
| Colas et al., JAIR 2022 (2012.09830), survey | Taxonomy of goal-selection drivers: intermediate difficulty, novelty/diversity, learning progress. Each system it reviews hard-wires one driver | — (survey) | — |
| CURIOUS, ICML 2019 (1810.06284) | The agent picks the next module (reach, push, pick-and-place, stack, distractors) with probability ∝ \|LP\|, mixed with ε random choice; the same distribution picks replay | Simulated Fetch arm, 10 trials, one-tailed Mann-Whitney. ≈250k vs ≈450k episodes against one-expert-per-module. After a sensor fault: 95% recovery in 43k vs 78k episodes, 45% faster (p<10⁻⁴) | S |
| IMGEP / Active Model Babbling, JMLR 2022 (1708.02190) | The agent picks which goal space (object) to explore by LP | Minecraft Mountain Cart, 20–42 runs: beats random goal-space choice (Welch, p<0.04); **a hand-coded curriculum reached a higher median in every goal space** | S; contrary on self-choice |
| ALP-GMM, CoRL 2019 (1910.07224) | A Gaussian mixture over task parameters, weighted by absolute LP, plus 20% random | BipedalWalker, 32 seeds. Short walkers: 14.9% of test tracks mastered vs 10.6% (Covar-GMM) and 8.6% (RIAC). Holds 39.6 → 38.6 → 34.3 as the infeasible region grows; Random 18.2 | P (re-run in TeachMyAgent, 2103.09815, by the same lab: "the only teacher performing significantly better than Random") |
| MAGELLAN, ICML 2025 (2502.07709) | An LLM agent learns to predict its own success per goal; LP comes from that prediction; goals sampled ∝ LP | Little-Zoo text world, 8 seeds. The only method without expert-defined goal groups to reach ≥90% success in all categories. Competence error on unseen goals: 0.11 vs 0.53 (online LP) vs 0.09 (expert groups). **Expert groups still learn faster** | S |
| IMAGINE, NeurIPS 2020 (2002.09253) | Goals invented from language; the choice among goals is uniform | Generalisation to held-out goals improves with imagination | S |
| HER (1707.01495), Skew-Fit (1903.03698), GoalGAN (1705.06366) | Goal-conditioned substrate (HER) and goal generators by coverage (Skew-Fit) or intermediate difficulty (GoalGAN) | HER: Fetch, 5 seeds. Skew-Fit: 6–9 seeds. GoalGAN: 5–10 seeds | S (used widely as baselines) |

LLM-proposed goals (ELLM, OMNI, Voyager) are in §2.2. OMNI combines LP with an LLM's interestingness filter: 82 vs 55 tasks learned (10 seeds). In all three, the LLM proposes or filters tasks inside a single exploration drive; none chooses between drives.

**Multi-objective RL: the focus is a utility function over a vector of returns.**
- **Who chooses:** Hayes et al. (JAAMAS 2022, 2103.09568) and Roijers et al. (JAIR 2013, DOI 10.1613/jair.3987) put the choice of utility with the user or designer: either the weights are unknown while learning, or the user picks from a set of policies afterwards ("decision support"). Hayes et al. warn that fixing a linear scalarisation in advance can be suboptimal when the user's utility is non-linear or unknown.
- **Acting under any chosen focus without retraining:** preference-conditioned networks.
  - Envelope Q-learning (NeurIPS 2019, 1908.08342; 5 runs) executes any linear preference and can infer a hidden preference.
  - Abels et al. (ICML 2019, 1809.07803; 10 runs) handles weights that change during the agent's life without forgetting the others.
  - **Grade C/P:** Felten et al. (2310.16487) found Envelope's default hyperparameters "fail to discover new policies". Terekhov & Gulcehre (2407.16807; 5 seeds) saw it collapse later in training.
- **Choosing which trade-off to practise next:** PGMORL (ICML 2020; 6 runs) uses a predicted Pareto-front improvement. **Grade P:** the independent re-run in MORL-Baselines (NeurIPS 2023 D&B, seeds 0–9) found denser fronts, but GPI-based methods beat it on hypervolume and expected utility.
- **An LLM as the weigher:** LISTEN (2510.25799, 2025 preprint) turns stated priorities into a choice among multi-metric options, scored against expert rankings over 50 replications. The options are static, not a running agent, and calibration is not reported. **Grade S.**

**Arbitration between drives inside one agent.**
- **Homeostatic RL** (Keramati & Gutkin, eLife 2014, DOI 10.7554/eLife.04811): reward is the reduction of a deficit from setpoints, so the most-deviated drive dominates. There is no explicit chooser and no log of choices. Simulations only. **Grade S.**
- **Konidaris & Barto** (SAB 2006, DOI 10.1007/11840541_29): per-drive priorities adapted over the robot's life from resource scarcity. 50 random environments; results in figures, without statistics. **Grade S.**
- **Dulberg et al.** (2204.06608, 2022): one learner per drive beats one combined network on homeostatic deviation. Their arbiter simply sums the learners' Q-values; they suggest that "an additional RL agent that dynamically re-weights individual drives" might do better, and they do not test it. **Grade S.**
- **Agent57** (ICML 2020, 2003.13350): a sliding-window UCB bandit on each actor picks the intrinsic-reward weight β and discount γ every episode, rewarded by extrinsic return. 6 seeds (baselines 3): above the human benchmark on all 57 Atari games. Removing the meta-controller lowers performance. No independent replication found. **Grade S.**
- **ZPDES** (J. Educational Data Mining 2015, 1310.3174): a bandit chooses the next activity by LP. Field study with 400 children: beats an expert-designed sequence on most exercise types. **Grade S.**

**What the four literatures show together:**
- **Self-chosen focus is published, but always within one drive.** CURIOUS, ALP-GMM and MAGELLAN choose among goals by LP; Agent57 chooses an exploration level by extrinsic return. *(inference)* No source found lets an agent choose between heterogeneous drives (LP, novelty, an owner objective) or pursue several at once with weights it set itself.
- **The arbiter's own objective is always fixed by the designer.** Examples: extrinsic return (Agent57), LP (ZPDES, CURIOUS) and setpoint deficit (homeostatic RL). The regress "what decides the decider" is answered by fixing one metric.
- **Self-chosen focus does not automatically beat an informed designer.** IMGEP's hand-coded curriculum and MAGELLAN's expert groups were faster. A designer-schedule baseline is therefore needed.
- **Switching focus cheaply is fragile.** One preference-conditioned network covering every focus collapsed or depended on hyperparameters in re-runs.
- **Logging:** published systems log the choice as a distribution or arm over time (CURIOUS p_LP curves; Agent57 one arm per episode). *(inference)* None records a reason for each switch.
- **The evidence is thin.** Almost all autotelic evidence comes from one lab (Inria Flowers), with 5–10 seeds. The drive-arbitration papers report figures without statistics. No independent replication was found for CURIOUS, MAGELLAN or Agent57.

---

## 3. Synthesis: who covers what

Each cell gives the nearest published coverage and its grade. "—" means no source found.

| Component | Nearest published work | How close | Grade of best evidence |
|---|---|---|---|
| C1 LLM authors states and transitions | GPSFSM (2607.15674); AFSM-Nav (IROS 2026); ARM-FM (2510.14176); RM-VLM (2611.08308); LARL-RM (2402.07069) | **Published.** Generated FSMs for robot behaviour, and generated reward machines for RL | S |
| C1′ LLM revises the machine online | AFSM-Nav (local self-repair on failure); LARL-RM (counterexample-driven prompt refinement) | Partly. Revision is triggered by failure or contradiction, not by novelty | S |
| C2 A separate model judges which state the conditions match | RM-VLM (VLM labelling plus belief over machine states); Li et al. 2406.00120 (belief tracking with noisy labels); SayCan (value function as affordance) | **Published as a labelling function with a belief.** Not as a general typed decision model | S |
| C2′ The judge's probabilities are calibrated and measured | KnowNo (conformal, on the planner's own scores; over-asks in a re-run) | **Not published for a separate judge.** No RM/FSM work reports calibration error | — |
| C3 The judge chooses transitions weighing desired states, outcomes and objectives | SayCan (usefulness × feasibility); LLM-Modulo (critics); in RM work, values are learned by RL | Partly. No work has a typed judge weigh explicit objectives per transition | — |
| C4 Transitions executed and recorded with actions | Options/SMDP execution; reward-machine traces; Go-Explore archives; Voyager skill library | **Standard practice** | R (as practice) |
| C5 Intrinsic novelty and skill objectives | ICM, RND, counts, NGU; IAC/IMGEP; DIAYN; OMNI; Motif; SENSEI | **Published and mature.** Fragile in re-evaluation | R/C |
| C6 "Until no longer novel, then move on" | Learning progress (Schmidhuber 2010; IAC 2007; IMGEP); OMNI (LP plus interestingness); Go-Explore (return, then explore) | **Published as learning progress.** On LLM-authored states: none found | S (robot LP evidence from one group) |
| C7 Two systems; a slow modulator decides context | Vedovati et al. 2609.16217 (astrocytes as context switch, "hybrid automaton"); MAP (LLM modules by brain-region analogy) | **Published in computational neuroscience.** Not mapped to LLM plus judge | S |
| C8 The agent chooses which drive(s) or metric(s) to focus on, and when to switch | CURIOUS, ALP-GMM, MAGELLAN (LP over goals of one drive); Agent57 (bandit over exploration levels); preference-conditioned MORL (focus given from outside); Dulberg et al. (a re-weighting arbiter suggested, not tested) | Partly. Choice within one drive, or weights set from outside; no choice between heterogeneous drives with a logged reason | S; P/C for MORL |
| All of C1–C8 together | — | **None found** | — |

## 4. What the owner's idea adds, stated precisely

**Already published, under these names:**
- "An LLM designs the states and transitions": *LLM-generated finite state machines* (GPSFSM, AFSM-Nav) and *LLM-generated reward machines* (ARM-FM, LARL-RM, RM-VLM).
- "A second model judges which state the world is in, with probabilities": *a VLM labelling function with a reward-machine state belief* (RM-VLM, building on Li et al. NeurIPS 2024).
- "Explore until no longer novel, then move on": *learning-progress-based intrinsic motivation* (Schmidhuber; Oudeyer's IAC/IMGEP), extended with a foundation-model *model of interestingness* (OMNI) and archive-based *return-then-explore* (Go-Explore; Intelligent Go-Explore).
- "Slow glia decide which context holds and switch fast dynamics": a *neural–astrocyte hybrid automaton* (Vedovati et al. 2026), in computational neuroscience only.
- "Choose which goal to work on": *learning-progress goal selection* in autotelic agents (CURIOUS, ALP-GMM, MAGELLAN). "Weigh several metrics": *multi-objective RL* with preference-conditioned policies. "Balance drives": *homeostatic RL* and *motivational systems* (Keramati & Gutkin; Konidaris & Barto).

**Not found in any source reviewed, so his candidate contributions** (each is *inference* from the absence documented in §3 and the evidence files):

1. **A calibrated, typed decision model as the labelling function and transition selector of an LLM-authored machine, with its calibration measured.** RM-VLM keeps a belief but reports task success only. KnowNo measures calibration, but of the planner's own scores. No work evaluates a separate judge's calibration on state membership.
2. **Transition choice by explicit, typed weighing of desired states, outcomes and objectives** (C3), as opposed to values learned by RL (reward machines) or a usefulness × feasibility product (SayCan).
3. **Learning-progress "boredom" defined over LLM-authored, named states, driving both the move-on decision and the growth of the machine.** Novelty triggers LLM revision; failure is no longer the only trigger. Published revision loops (AFSM-Nav, LARL-RM) are failure-driven. Published learning-progress loops (IAC, OMNI) work over hand-made regions or task lists.
4. **The combination of C1–C8 on an embedded robot,** with the judge on a host and the machine executing on TinyGo microcontrollers. We found no robot system with all parts. The deployment split is the project's, not the literature's.
5. **The neuron/glia mapping applied to "generative model plus calibrated judge".** The nearest work (Vedovati et al.) supports giving the "glial" role (slow evidence accumulation, context switching) to the **judge**, not to the LLM.
6. **Choice of focus between heterogeneous drives (C8), made by a judge on recorded evidence, with a logged reason and a revisit rule.** Published choosers work within one drive (LP over goals, as in CURIOUS, ALP-GMM, MAGELLAN), over fixed exploration arms (Agent57), or take the weights from outside (MORL). Dulberg et al. suggest a dynamic re-weighting arbiter but do not test it. Two contrary results bound this contribution: an informed designer schedule was faster in IMGEP and MAGELLAN.

**How strong the novelty claim is:**
- The idea is a novel *combination* of published parts, not a new mechanism in any single part.
- The combination is close enough to RM-VLM (Nov 2026) and OMNI/IGE that it should be positioned as **"calibrated-judge reward machines with learning-progress exploration"**, and cite those works directly.
- The riskiest assumption is that a general typed judge, not trained on the robot's data, labels states well and in a calibrated way. Every judge-type component in §2.2 failed somewhere:
  - ELLM's goal check;
  - Motif's preference hack;
  - SayCan's affordance errors (35% of failures).
- The only public evidence on Jev/OpenJev is vendor-run (§2.8).

## 5. Open problems (consolidated)

| # | Problem | Evidence |
|---|---|---|
| O1 | Prediction-error curiosity is trapped by unlearnable noise (the noisy TV); learning progress is the proposed fix, with real-robot evidence from one group | 1808.04355; 2102.04399 (R); Oudeyer 2007; 1708.02190 (S) |
| O2 | Exploration bonuses are fragile: their gains don't transfer across Atari, implementation details decide outcomes, and seed variance is large | 2109.11052; 2405.19548; 1810.12894; 1709.06560 |
| O3 | Novelty needs a bounded, meaningful state space; bad state partitions make archive methods fail | Lehman & Stanley 2011 (5/100 unbounded); 2208.14928 |
| O4 | Foundation-model judges fail at checking goal completion and can be reward-hacked | 2302.06692 + Bougie et al. ACML 2024; 2310.00166 §4.2 |
| O5 | Labelling functions are noisy. Hard state commitment is unsafe; beliefs help, but their calibration is never measured | 2406.00120; 2611.08308 |
| O6 | Calibrated decision-making in LLM planning over-asks (51.3% over-ask in a re-run) | 2307.01928; IntroPlan, NeurIPS 2024 |
| O7 | LLMs alone don't plan or self-verify; LLM translation into formal models breaks under paraphrase | 2305.15771; 2409.13373; 2402.01817; 2402.06608 |
| O8 | Learned option termination adds little; goal spaces and skill vocabularies are hand-chosen or drift | 2609.05508; 1906.05862; 2202.00914 |
| O9 | Evidence for LLM-generated machines is thin: 3–5 seeds, own benchmarks, no independent re-runs, several 2026 preprints | 2402.07069; 2510.14176; 2611.08308; 2607.15674 |
| O10 | Symbolic, LLM-written machines have never been compared with learned world models on the same task | §2.6, absence (inference) |
| O11 | No independent evaluation of Jev/OpenJev exists, and none on robot perception or calibration under shift | §2.8 |
| O12 | Computational glia models remain theoretical or toy-task level | DOI 10.1073/pnas.2219150120 (PNAS 2023); 2609.16217 |
| O13 | No source found in which an agent chooses between heterogeneous drives or metrics; choosers work within one drive, and an explicit re-weighting arbiter is suggested but untested | 1810.06284; 2502.07709; 2003.13350; 2204.06608 |
| O14 | The arbiter's own objective is fixed by the designer (the "who decides the decider" regress), and self-chosen focus lost to an informed designer schedule in two studies | 2003.13350; 1310.3174; 1708.02190; 2502.07709 |
| O15 | One policy conditioned on any focus is fragile (collapse, hyperparameter sensitivity), so cheap focus switching is not yet reliable | 2310.16487; 2407.16807; MORL-Baselines (NeurIPS 2023) |

## 6. Questions phase 2 must answer (not design)

These follow from §4 and §5. Phase 2 has to turn each into a testable hypothesis with a protocol:
1. Does a typed judge (OpenJev, or a stand-in) label states of an LLM-authored machine **as well as**, and **better calibrated than**, a VLM/LLM labeller or a learned classifier? Measure accuracy, expected calibration error, and the safety consequence of hard commitment (O5, O11).
2. Does learning-progress "boredom" over named states beat count-based novelty and RND under a noisy-TV condition (O1, O2)? Run it with enough seeds and a pre-registered statistical test (O2, O9).
3. Does novelty-triggered machine revision grow a useful, bounded state set (O3), compared with failure-triggered revision (AFSM-Nav, LARL-RM style)?
4. Does objective-weighed transition choice by the judge beat a SayCan-style usefulness × feasibility product, or a reward-machine value learner, on the same task (C3)?
5. Which baselines are mandatory: a hand-written FSM with count novelty; RND; OMNI-style LP plus interestingness; and an RM-VLM-style belief labeller. For C8, also a fixed designer schedule of drives and an Agent57-style bandit over drives (O14).
6. Choice of focus (C8): who chooses, the LLM or the judge; on what recorded evidence (LP per drive, outcome history, owner objectives); how the choice and its reason are logged; and what triggers a revisit. Does a judge-made choice between drives beat a fixed schedule and an LP bandit (O13, O14)?

---

## Appendix A. Sources by area (id → evidence file)

- **Curiosity** (`curiosity.md`, 22 blocks): Schmidhuber 1991, 2010; Oudeyer et al. 2007 (TEVC); Oudeyer & Kaplan 2007 (Frontiers); 1301.4862; 1708.02190; 1705.05363; 1808.04355; 1810.12894; 1606.01868; 1611.04717; 1703.01310; 2109.11052; 2002.06038; 2003.13350; 2102.04399; 2205.11184; Henaff et al. ICML 2023; 2405.19548; 2209.08890; 2302.06692; 2306.01711.
- **Open-endedness** (`openended.md`, 16 blocks): 10.1162/EVCO_a_00025; 1504.04909; 1901.01753; 2003.08536; 1901.10995; 2004.12919 / 10.1038/s41586-020-03157-9; 2405.15143; 2306.01711; 2405.15568; 2302.06692; 2305.16291; 2310.00166; 2406.04268; 2310.12931; 2503.01584; 2505.07815. Replication sources: 2301.05635; 2208.14928; 2407.15325; 2410.23022; Bougie et al. ACML 2024.
- **HRL and automata** (`hrl_automata.md`, 19 blocks): 10.1016/S0004-3702(99)00052-1; 1609.05140; 1703.01161; 1805.08296; 1802.06070; 10.1145/3453160; 1709.06560; ICML 2018 RM; 2010.03950; 2112.09477; 2406.00120; 1909.05912; 1911.10244; Angluin 1987; 2402.07069; 2312.11364; 2510.14176; 2611.08308; 2310.12931; 2306.08647. Replication sources: 2609.05508; 1906.05862; 2202.00914; 2511.19355.
- **LLM planning** (`llm_plan.md`, 18 blocks + Jev/OpenJev): 2204.01691; 2207.05608; 2209.07753; 2209.11302; 2304.11477; 2305.15771; 2402.01817; 2409.13373; 2403.12761; 2602.01870; 2401.08089; 2607.15674; 2503.05114; AFSM-Nav (IROS 2026); 2306.17840; 2309.02427; 2307.01928. Replication sources: VP² (EMNLP 2023); 2311.17406; 2402.06608; IntroPlan (NeurIPS 2024); BtBot (OOPSLA 2025).
- **World models and glia** (`world_glia.md`, 19 blocks): 1803.10122; 1912.01603; 2010.02193; 2301.04104 / 10.1038/s41586-025-08744-2; 2206.14176; 2005.05960; LeCun 2022 (not opened); 2301.08243; 2506.09985; Araque 1999; De Pittà & Berry 2019 (title only); Porto-Pazos 2011; De Pittà & Brunel 2022; Kozachkov et al. 2023; 2311.08135; Rangel-Gomez 2024; 2609.16217; 2501.14539; Webb et al. 2025.

- **Choice of focus: autotelic and goal curricula** (`autotelic_goals.md`, 14 blocks): 2012.09830; 1810.06284; 1708.02190; 2002.09253; 1910.07224; 2103.09815; 2003.04664; 2502.07709; 2306.01711; 1707.01495; 1903.03698; 1705.06366; 2012.08564 (abstract only); 2105.11977 (abstract only).
- **Choice of focus: multi-objective RL and drive arbitration** (`multiobj_drives.md`, 13 blocks): 2103.09568; 10.1613/jair.3987; 1908.08342; 1809.07803; PGMORL (PMLR v119 xu20h); MO-Gymnasium/MORL-Baselines (NeurIPS 2023 D&B); 2407.16807; 2510.25799; 10.7554/eLife.04811; 10.1007/11840541_29; 2204.06608; 2003.13350; 1310.3174. Replication source: 2310.16487.

## Appendix B. The integrator's own re-check (2026-12-25 23:38–23:44 and 23:52–23:55 EET)

Quotes and numbers fetched again from the primary pages (`curl` of the arXiv abs/HTML/PDF, then string match after whitespace normalisation). **All 38 matched.** Three of the eight §2.9 strings matched only after allowing for PDF extraction artifacts ("CovarGMM", "M - UVFA", "nonstationary"); the text is otherwise identical.
- **Abstract pages (13):**
  - 2109.11052; 1705.05363; 1606.01868; 2306.01711 (abstract quote); 2607.15674; 2402.01817; 2305.15771; 2609.16217; 2307.01928; 2310.12931; 1708.02190; 2102.04399; 2609.05508.
- **HTML pages (12):**
  - 2402.07069; 2405.15143;
  - 2306.01711 ("In Crafter, the agent learns 82 (CI: 80");
  - 2109.11052 ("all average close to 5000 points");
  - 2310.00166 ("it almost never goes past the first level");
  - 2301.04104 (the diamonds sentence);
  - 2206.14176 (the quadruped sentence);
  - 2506.09985 ("requires only 16 seconds per action");
  - 2302.06692 ("ELLM learns to unlock about 6 achievements every episode");
  - 2406.00120 (the TDM sentence);
  - 2510.14176 (3 seeds);
  - 2002.06038 (the NGU intrinsic-reward sentence).
- **PDFs (4 documents, 5 strings):**
  - 2611.08308 (the RM-state-belief sentence);
  - 2204.01691 ("planning success rate of 84% and an execution rate of 74%", and "81% planning and 60% execution in a real kitchen");
  - 1805.08296 (HIRO Table 1: 3.02 ± 1.49, 0.99 ± 0.01, 0.92 ± 0.04, 0.66 ± 0.07);
  - Lehman & Stanley 2011 author PDF ("39 out of 40 runs").
- **§2.9 (8 strings):**
  - abstract pages: 1908.08342 (the "any given preference" sentence); 2103.09568 (the "simple linear combination" sentence);
  - HTML: 2502.07709 (the "at least 90% in all categories" sentence);
  - PDFs: 1910.07224 ("reaching 14.9% against 10.6% for Covar-GMM and 8.6% for RIAC"); 1810.06284 ("significantly faster recovery when compared to M-UVFA"); 2003.13350 (the "non-stationary multi-arm bandit" sentence); 2204.06608 (the "modular agent" sentence); 1708.02190 ("hard-coded curriculum (FC) reached higher median performances").
- **Not re-checked by the integrator:** the per-row table values in the Tang, Ostrovski and NGU tables (from PDF text extracts; the evidence file flags Tang's column order), GPSFSM Table I (garbled in conversion; only its headline numbers are used here), and all vendor claims in §2.8.
