# curio-grid stats

The pre-registered statistics of experiment E1 (design section 5.4, `../PREREGISTRATION.md`), over the output of `cmd/curio-grid`. Go, standard library only, no network.

```
cd cmd/curio-grid/stats
go run . -summary RUN/summary.csv -out RUN/stats [-ledgers RUN]
```

It writes `H1.md` to `H4.md` (one per hypothesis: every test, its statistic, raw and Holm-corrected p-value, the median paired difference with a 95% bootstrap interval, the interquartile mean of each arm, and the verdict with the decision rule of design 5.5), `index.md` and `guards.md`. A hypothesis whose arms are not in the data is reported as NOT COMPUTABLE, with the arms it lacks.

## What it refuses

- A summary whose `# prereg_sha256` is not the hash of `../PREREGISTRATION.md` followed by `../configs.json` (`-prereg`, `-configs` name other files): the pre-registration changed after the run.
- Seeds that are not development seeds (0 to 9). `-confirmatory` allows confirmatory seeds (1000 to 1049) and then refuses development seeds.

## Tests

| hypothesis | endpoint | test | family |
|---|---|---|---|
| H1 | `tv_share`, TV-on: T-multi against B1, B6, T-PE | two-sided Wilcoxon signed-rank, paired by seed | Holm over 3 |
| H1 | `coverage`, TV-on | lower bound of the 95% bootstrap interval of (mean T-multi - mean B1) / mean B1 above -0.10 | |
| H1 | manipulation check: B1 and B6 `tv_share`, TV-on against TV-off | one-sided Wilcoxon at 0.05, not corrected; neither trapped means "uninformative" | |
| H2 | S, TV-on: T-multi against B3, B5, B4, B7 | two-sided Wilcoxon | Holm over 4 |
| H3 | S, TV-on: T-multi against T-single (TV-off reported, not tested) | two-sided Wilcoxon | 1 |
| H4 | hazard-miss rate, kappa = 1: belief against hard at a = 0.75 and 0.6 | one-sided Wilcoxon (belief lower) | Holm over 3 |
| H4 | the per-seed gap (hard - belief) over a = 0.9, 0.75, 0.6 | Page's L, seeds as blocks, "the gap increases as a falls" | with the two above |

A test passes when its Holm-corrected p-value is under 0.05 and the median paired difference has the direction the hypothesis claims. As a sensitivity analysis Holm is also applied across all 11 tests; a result that passes only without it is flagged.

- Wilcoxon: zero differences are dropped, ties get average ranks. The p-value is exact when no absolute differences tie and at most 50 pairs remain; otherwise it is the normal approximation with the tie correction and no continuity correction (what `scipy.stats.wilcoxon(method="approx", correction=False)` computes).
- Page's L: exact for up to 8 columns and 100 blocks without ties, otherwise the normal approximation (`scipy.stats.page_trend_test`).
- Bootstrap: 10,000 resamples, percentile intervals. The seed is fixed (20261229) and every interval takes its own stream from it and its label, so the intervals are reproducible and do not depend on which others were computed. Paired statistics resample seeds in pairs. The interquartile mean is the mean after cutting 25% from each end (`scipy.stats.trim_mean(v, 0.25)`); its interval resamples within each stratum (for S the strata are the four drives, for `tv_share` there is one).
- S per seed is the mean over the four drives of (m_d(arm) - m_d(B0)) / max(m_d(Spec-d) - m_d(B0), floor_d), with that seed's B0 and specialist; the floors (novelty 20, skill 0.1, valence 5, energy 0.05) are read from `metrics.gapFloor` in `configs.json`; values outside 0 to 1 are kept.

## Choices the pre-registration leaves open (declared here)

- "T" of H1 is T-multi.
- H3 is tested in TV-on, as H2 is; TV-off is reported descriptively.
- The H1 non-inferiority statistic is the ratio of means over seeds, resampled in pairs.
- "Trapped" in the manipulation check: TV-on `tv_share` above TV-off by a one-sided Wilcoxon at 0.05.
- The specialists are the agents `Spec-novelty`, `Spec-skill`, `Spec-valence`, `Spec-energy`, for the metrics `m_nov`, `m_skill`, `m_val`, `m_en`; the other arms are named as in the design: `B0` to `B7`, `T-multi`, `T-single`, `T-PE`.

## Inputs

`summary.csv` is the output of `cmd/curio-grid`: one row per life, columns read by name (`agent,seed,tv,steps,coverage,tv_share,m_nov,m_skill,m_val,m_en,cov_gain_q4,hazard_miss,hazard_steps,falls,reflex_stops,bumps,toy_solved`; a column added later is read too; `steps` to `toy_solved` of step 1 must be there).

The H4 cells are the agents named `H4-<belief|hard>-a<a>-k<kappa>` (for example `H4-belief-a0.75-k1`, TV-off, T-multi with the noise-controlled judge) whose `hazard_miss` is the hazard-miss rate of the life, from 0 to 1; a life with no judge writes -1 and is refused.

The ledgers (`*.csv.gz`, not the `*.focus.csv.gz` decision files) are read only for the arbiter guards: the number of changes of the `focus` column per 1,000 steps, and whether each switch of T-multi, T-single and T-PE carries a `reason` that is neither empty nor 0.

`-alias "T-multi=B2,..."` reads an arm from another agent's rows so that the pipeline can run before the treatment agents exist. Every report made that way says in its first line that it is not a pre-registered result; every report says in its first line whether the data is development data or confirmatory.
