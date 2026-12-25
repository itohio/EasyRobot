---
type: algorithm
status: partial
tags: [easyrobot, colorscience]
workstream: W1
module: "[[colorscience]]"
summary: "pass; ΔE2000 matches the Sharma data"
source: [x/math/colorscience/color_types.go]
tests: [x/math/colorscience/color_types_test.go, x/math/colorscience/delta_e2000_sharma_test.go]
test_result: pass
complete: yes
correct: yes
evidence: "TestDeltaE76/76WithKnownValues exact → PASS; DeltaE94 test only checks >0; TestDeltaE2000SharmaPairs: all 34 Sharma, Wu and Dalal 2005 pairs, both orders, to 1e-4 → PASS (2026-12-25; before the fix errors up to 4.39: pair 31.9030 gave 27.5153)"
---
# Colour difference ΔE (CIE76, CIE94, CIEDE2000)

**What it does:** perceptual distance between two CIELAB colours.

**Where:** `color_types.go:133-135` `DeltaE76` (Euclidean); `:140-172` `DeltaE94(lab1, lab2, "graphic"|"textiles")`; `:176-251` `DeltaE2000`; helpers `:255-288`.

**Inputs → outputs:** `LAB, LAB → float32`. Production use: `cmd/spectrometer/internal/render/patch.go:20` calls `DeltaE76` only.

## Completeness review

- Complete: yes, three variants. No CMC l:c.
- **ΔE76**: correct. `TestDeltaE76`, `TestDeltaE76WithKnownValues` assert exact Euclidean values → PASS.
- **ΔE94**: formula correct (S_L = 1, S_C = 1 + K1·C1, S_H = 1 + K2·C1, K_C = K_H = 1, textiles K_L = 2). Probe Sharma pair 1 gives 1.3950, which matches the published ΔE94 for that pair. The test only checks > 0 and graphic ≠ textiles.
- **ΔE2000**: correct (CIE 142-2001, kL = kC = kH = 1). `TestDeltaE2000SharmaPairs` checks the 34 pairs of test data published with Sharma, Wu and Dalal (2005) (`testdata/ciede2000testdata.txt`, from https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/dataNprograms/ciede2000testdata.txt, sha256 `44aebb39107128328add54fbef5ac8ee89909e50508f448a1580adea2058a4b8`), in both argument orders, to 1e-4. It used to be wrong in three ways, all fixed: the G factor and R_C used `C̄`-based forms instead of `C̄⁷/(C̄⁷ + 25⁷)`, and the hue angles were in (−180, 180] instead of [0, 360), so the R_T rotation lost the blues. The arithmetic is float64 and hues within 1e-9° of exactly opposite are a tie (the data has one).
- Mixed float32/float64 (`hypot` in float64, rest float32); fine for ΔE precision.

## TODOs

- [x] Fix CIEDE2000 G and R_C formulas, normalise h' to [0,360); Sharma 34-pair test for ΔE2000 (2026-12-25)
- [ ] Add the published ΔE94 values as a test — `color_types_test.go` #p2

## Links

- Module: [[colorscience]]
