# E4 golden hashes: the dust and the scratch of the accepted pedal image

The owner accepted the sound of lofi-pedal image **E4** (commit `48e6719`, branch `lofi-eval-e4`): "i love dust now" for the dust; the scratch is E3's, kept ("sounds okayish"). That sound is a contract: the types that carry it into EasyRobot (`noise.StereoDust`, `noise.BankScratch`, ticket ER-REAL-*) must reproduce it bit for bit. This directory holds the measured output hashes of E4's own code, which those types are tested against. Nothing here is code that runs in EasyRobot; `golden.tsv` is data.

Spec: lofi-pedal ER-SPEC-1 spec.md (written from 48e6719; in the evidence folder of the lofi-pedal project). Measured by ER-REAL-GOLD-1 (panel), 24 runs.

## What `golden.tsv` is

One row per run: 2 effects x 4 settings x 3 seeds. Each run is 60 s as the spec defines it: **45,000 blocks of 64 frames** (2,880,000 frames; 60 s at 750 blocks a second; the spec's "2,882,812 frames" is 60 s of 48,046.875 Hz, the harness runs the 45,000 blocks), `LPFTableRate = 48,046.875`, the effect alone on cleared buffers, the seed given to the constructor, the caps `effectCap[Dust] = 420,426` and `effectCap[Scratch] = 2,107,123`. The hash is **FNV-1a 64** (offset basis 14695981039346656037, prime 1099511628211) over the **int32** `l` then the int32 `r` of every frame (the spec's definition; the ticket text said int16, the spec and the code say int32).

Columns: `effect case seed seconds blocks params hash_fnv64_l_r scratch_hits dust_sum_l_plus_r_hash pin_noise_Dust_stereo_hash pin_noise_Dust_sum_hash main_noise_Dust_sum_hash sum_mismatch_frames`.
- `params`: what lofi's `Compile` gives for the case (the dust's `EventParams` and tone, the scratch's `ScratchParams`), so a test can build the structs directly.
- Scratch rows: `scratch_hits` is `Cost.Starts` over the 60 s.
- Dust rows, besides the stereo hash of E4's `stereoDust`: the hash of **L+R** per frame (`dust_sum_l_plus_r_hash`); the same hashes of the **unmodified `noise.Dust` at the pin lofi 48e6719 used (EasyRobot bac3301e)** (`pin_noise_Dust_*`); the L+R hash of the unmodified `noise.Dust` at EasyRobot main **849ea0d4** (`main_noise_Dust_sum_hash`); and the count of frames where E4's L+R differs from the pin's `noise.Dust` l+r.

## Result recorded with the table
- All 24 hashes equal the table in section 3.1 of the spec.
- Dust L+R equals the unmodified `noise.Dust`'s l+r for all 12 dust runs: the two hash columns are equal, 0 mismatching frames of 2,880,000 in each run, and the unmodified `noise.Dust` of main 849ea0d4 gives the same L+R hash as the pin's (the stereo hash of the pin's and main's `noise.Dust` also agree in the runs where it was taken with main: the defaults and the busy case, 6 runs).
- The scratch hashes in rows whose case name starts with `dust-` or `scratch-` repeat the defaults' where the scratch settings are the defaults (the spec's "as defaults"); every row was run.

## How to re-measure

The harness is a throwaway test in the pedal's own package (it uses lofi's unexported `newStereoDust`, `newBankScratch` and `Compile`), so it runs on a copy of lofi-pedal at 48e6719; lofi's repository is read only for this (no commit, no branch).

```
mkdir -p /tmp/rg/_pins && cd /tmp/rg
git -C <lofi-pedal> archive 48e6719 | (mkdir lofi && tar -x -C lofi)
ln -s <_pins>/EasyRobot-bac3301e _pins/EasyRobot-bac3301e     # lofi's go.mod: replace EasyRobot => ../_pins/EasyRobot-bac3301e
cp realgold_test.go lofi/internal/play/                         # the file below
cd lofi && GOTOOLCHAIN=local GOPROXY=off GOFLAGS=-mod=mod GOLD_OUT=/tmp/rg/gold.txt go test -count=1 -run TestRealGold -v ./internal/play
```

The 24 runs take about 1.4 s in all (host, Apple M-series, warm build). The harness text is below. The unmodified `noise.Dust` of EasyRobot main was hashed with a second, 25-line test in `x/math/dsp/noise` of an archive of 849ea0d4: `NewDust(48046.875, seed, 25, 2, 0.15)`, `SetCap(420426)`, `Apply(<the params column>)`, `SetBrightness(<tone>)`, the same loop and hash over `l[i]+r[i]`.

### The harness (`realgold_test.go`)

```go
package play

import (
	"fmt"
	"os"
	"testing"

	"github.com/itohio/EasyRobot/x/math/dsp/noise"
)

// ER-REAL-GOLD-1: the golden hashes of E4's stereo dust and bank scratch (lofi-pedal 48e6719), 4 settings x 3 seeds x 60 s, both effects.
// Run: go test -count=1 -run TestRealGold -v ./internal/play   (writes GOLD lines; GOLD_OUT=<file> also writes the table there)
// Hash: FNV-1a 64 over the int32 l then the int32 r of every frame (the spec's), 64-frame blocks, 45,000 blocks (60 s at 750 blocks/s).
func fnvw(h uint64, v int32) uint64 { return (h ^ uint64(uint32(v))) * 1099511628211 }

const fnvBasis = 14695981039346656037

func TestRealGold(t *testing.T) {
	cases := []struct {
		name string
		mod  func(*Settings)
	}{
		{"defaults", nil},
		{"dust-rate10-cluster10-width10-tone3", func(s *Settings) { s.Dust.Rate, s.Dust.Cluster, s.Dust.Width, s.DustTone = StepMax, StepMax, StepMax, 3 }},
		{"scratch-4-vary10-width10-len3", func(s *Settings) { s.Scratch.Scratches, s.Scratch.DepthVary, s.Scratch.Width, s.Scratch.Length = 4, StepMax, StepMax, 3 }},
		{"scratch-vary0-width0-decay4", func(s *Settings) { s.Scratch.DepthVary, s.Scratch.Width, s.Scratch.Decay = 0, 0, 4 }},
	}
	var out []string
	emit := func(s string) { out = append(out, s); t.Log(s) }
	emit(fmt.Sprintf("#caps dust=%d scratch=%d rate=%v", effectCap[Dust], effectCap[Scratch], LPFTableRate))
	for _, c := range cases {
		s := DefaultSettings
		if c.mod != nil {
			c.mod(&s)
		}
		cp := Compile(&s, LPFTableRate)
		emit(fmt.Sprintf("#params %s dust %+v tone %d", c.name, cp.Dust, cp.DustTone))
		emit(fmt.Sprintf("#params %s scratch %+v", c.name, cp.Scratch))
		for _, seed := range []uint32{2, 77, 90210} {
			// E4's stereo dust, and the pin's own noise.Dust beside it with the same settings
			d := newStereoDust(seed, LPFTableRate)
			d.SetCap(effectCap[Dust])
			d.Apply(cp.Dust)
			d.SetBrightness(int(cp.DustTone))
			x := noise.NewDust(LPFTableRate, seed, 25, 2, 0.15)
			x.SetCap(effectCap[Dust])
			x.Apply(cp.Dust)
			x.SetBrightness(int(cp.DustTone))
			hd, hsum, hx, hxs := uint64(fnvBasis), uint64(fnvBasis), uint64(fnvBasis), uint64(fnvBasis)
			mism := 0
			l, r, xl, xr := make([]int32, 64), make([]int32, 64), make([]int32, 64), make([]int32, 64)
			for b := 0; b < 60*750; b++ {
				clear(l)
				clear(r)
				clear(xl)
				clear(xr)
				d.Process(l, r)
				x.Process(xl, xr)
				for i := range l {
					hd = fnvw(fnvw(hd, l[i]), r[i])
					hsum = fnvw(hsum, l[i]+r[i])
					hx = fnvw(fnvw(hx, xl[i]), xr[i])
					hxs = fnvw(hxs, xl[i]+xr[i])
					if l[i]+r[i] != xl[i]+xr[i] {
						mism++
					}
				}
			}
			emit(fmt.Sprintf("dust\t%s\t%d\t%d\t%d\t%d\t%d\t%d", c.name, seed, hd, hsum, hx, hxs, mism))
			sc := newBankScratch(seed)
			sc.SetCap(effectCap[Scratch])
			sc.Apply(cp.Scratch)
			hs := uint64(fnvBasis)
			for b := 0; b < 60*750; b++ {
				clear(l)
				clear(r)
				sc.Process(l, r)
				for i := range l {
					hs = fnvw(fnvw(hs, l[i]), r[i])
				}
			}
			emit(fmt.Sprintf("scratch\t%s\t%d\t%d\t%d", c.name, seed, hs, sc.Cost.Starts))
		}
	}
	if f := os.Getenv("GOLD_OUT"); f != "" {
		var s string
		for _, l := range out {
			s += l + "\n"
		}
		if err := os.WriteFile(f, []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}
```
