package noise

import (
	"flag"
	"fmt"
	"go/format"
	"math"
	"os"
	"strings"
	"testing"
)

// This file is the table generator: the only code that makes the banks and
// tables, and the only float in the package outside the one-time setters. It
// runs at build time:
//
//	go generate ./x/math/dsp/noise
//
// writes tables_data.go. The tests below check that
// the committed files are what the generator makes now.

var writeTables = flag.Bool("write", false, "rewrite tables_data_<rate>.go from the generator")

// tableSet has the same fields as the package's tables.
type tableSet struct {
	expTab       [256]uint16
	weibullTab   [careSteps][quantiles]uint16
	depthProfile [profiles][profilePts]uint16
	popBank      [popVariants][popLen + 1]int16
	dustBank     [dustVariants][dustLen + 1]int16
	dustNoise    [dustVariants][dustLen + 1]int16
	scratchBank  [scratchVariants][scratchLen + 1]int16
	thumpBank    [thumpVariants][popLen + 1]int16
	crackBank    [crackVariants][crackLen + 1]int16
	mixTab       [mixBuckets][quantiles]uint16
	clusterN     [ClusterMax + 1][quantiles]uint8
	clusterOff   [clusterMaxKids * clusterRows][clusterMaxKids]uint16
}

func buildTables() *tableSet {
	t := new(tableSet)
	expTab, weibullTab, depthProfile := &t.expTab, &t.weibullTab, &t.depthProfile
	popBank, dustBank, scratchBank := &t.popBank, &t.dustBank, &t.scratchBank
	for i := range expTab {
		expTab[i] = uint16(math.Round(-math.Log((float64(i)+0.5)/256) * 1024))
	}
	for c := range weibullTab {
		shape := 0.5 + 0.1*float64(c)
		for q := range weibullTab[c] {
			u := (float64(q) + 0.5) / quantiles
			v := math.Pow(-math.Log(1-u), 1/shape) * 1024
			weibullTab[c][q] = uint16(math.Min(math.Round(v), 65535))
		}
	}
	for k := range profilePts {
		x := float64(k) / (profilePts - 1)
		for p, v := range [profiles]float64{1, 0.4 + 0.6*x, 1 - 0.6*x, 0.4 + 0.6*math.Sin(math.Pi*x)} {
			depthProfile[p][k] = uint16(math.Round(v * 32767))
		}
	}
	r := NewRand(0xC0FFEE)
	for v := range popBank {
		genPop(&popBank[v], &r)
	}
	for v := range dustBank {
		genDust(&dustBank[v], &t.dustNoise[v], v, &r)
	}
	for v := range scratchBank {
		genScratch(&scratchBank[v], &r)
	}
	r2 := NewRand(0x7A11C4) // its own stream: adding the banks below leaves the draws of the older ones unchanged
	for v := range t.thumpBank {
		genThump(&t.thumpBank[v], v, &r2)
	}
	for v := range t.crackBank {
		genCrack(&t.crackBank[v], v, &r2)
	}
	genMix(&t.mixTab)
	genCluster(&t.clusterN, &t.clusterOff)
	return t
}

// unit returns a float in [0, 1) from the generator, for the table builders.
func unit(r *Rand) float64 { return float64(r.Next()>>8) / (1 << 24) }

// genPop fills a pop: a 2-sample impulse into a two-pole resonator whose
// frequency falls from about 100 Hz to about 20 Hz with a 30 ms time constant
// (each +-20 % per variant), the coefficients updated every 16 samples.
func genPop(dst *[popLen + 1]int16, r *Rand) {
	const fs = popRate
	fStart := 100 * (0.8 + 0.4*unit(r))
	fEnd := 20 * (0.8 + 0.4*unit(r))
	tau := 0.030 * (0.8 + 0.4*unit(r))
	sign := 1.0
	if r.Next()&1 == 0 {
		sign = -1
	}
	var y1, y2, a1, a2 float64
	var raw [popLen + 1]float64
	for n := range popLen {
		if n%16 == 0 {
			f := fEnd + (fStart-fEnd)*math.Exp(-float64(n)/(fs*tau))
			rho := math.Exp(-math.Pi * f / (6 * fs)) // Q of 6
			a1 = 2 * rho * math.Cos(2*math.Pi*f/fs)
			a2 = -rho * rho
		}
		x := 0.0
		if n < 2 {
			x = sign
		}
		y := x + a1*y1 + a2*y2
		raw[n] = y
		y2, y1 = y1, y
	}
	normalise(dst[:], raw[:], popLen, 128)
}

// genThump fills a thump: a short step (2 to 7 samples) into a two-pole resonator at about 80 to 400 Hz (variant v takes its own
// slice of that range, log-spaced), falling to half or so with a 12 ms time constant, Q of 4 to 8.
func genThump(dst *[popLen + 1]int16, v int, r *Rand) {
	const fs = popRate
	fStart := 80 * math.Pow(5, (float64(v)+unit(r))/thumpVariants)
	fEnd := fStart * (0.5 + 0.3*unit(r))
	tau := 0.012 * (0.7 + 0.6*unit(r))
	q := 4 + 4*unit(r)
	step := 2 + int(unit(r)*6)
	var y1, y2, a1, a2 float64
	var raw [popLen + 1]float64
	for n := range popLen {
		if n%16 == 0 {
			f := fEnd + (fStart-fEnd)*math.Exp(-float64(n)/(fs*tau))
			rho := math.Exp(-math.Pi * f / (q * fs))
			a1 = 2 * rho * math.Cos(2*math.Pi*f/fs)
			a2 = -rho * rho
		}
		x := 0.0
		if n < step {
			x = 1
		}
		y := x + a1*y1 + a2*y2
		raw[n] = y
		y2, y1 = y1, y
	}
	normalise(dst[:], raw[:], popLen, 128)
}

// genCrack fills a crack (PRO-2: the owner heard the old 2-9 kHz resonator as a pitched ping, "not a sharp crack like a scratch played
// once"): the scratch hit's own transient, sharpened. The same noise-burst recipe as the scratch bank (band-limited noise under an
// attack and a decay) but broadband (high-pass 0.5 to 1.5 kHz, two one-poles at 5 to 9 kHz), a 0.1 ms attack, a decay of 0.3 to 0.5 ms
// (stratified over the variants, so it is under -40 dB by 3 ms) and no thump. Nothing rings: there is no resonator.
func genCrack(dst *[crackLen + 1]int16, v int, r *Rand) {
	const fs = GenRate
	hp := 500 + 1000*unit(r)
	lp := 5000 + 4000*unit(r)
	tau := 0.0003 * math.Pow(5.0/3, (float64(v)+unit(r))/crackVariants)
	var raw [crackLen + 1]float64
	noiseBurst(raw[:], crackLen, fs, hp, lp, 2, 0.0001, tau, r)
	normalise(dst[:], raw[:], crackLen, 64)
}

// genMix fills the crack-share table: class b (a quarter of full scale of severity) and quantile q give u^e with e falling from
// 1.6 to 0.25 as the class rises, so low severities lean to thumps and high ones to cracks; under 0.12 is a pure thump, over
// 0.88 a pure crack.
func genMix(dst *[mixBuckets][quantiles]uint16) {
	for b := range dst {
		e := 1.6 - 0.45*float64(b)
		for q := range dst[b] {
			s := math.Pow((float64(q)+0.5)/quantiles, e)
			switch {
			case s < 0.12:
				s = 0
			case s > 0.88:
				s = 1
			}
			dst[b][q] = uint16(math.Round(s * 256))
		}
	}
}

// dustTilt is the click's k in 1 - k z^-1 at the last variant. dustNoiseBank is the noise bank's peak as a share of full scale: with the share each tick mixes it at (0.2 to 0.5, dust.go) the noise
// stays under the click, so the tick's spectrum stays flat. dustZeroOver is the number of leading samples a tick's area is taken out of.
const (
	dustNoiseBank = 0.7
	dustZeroOver  = 4
	dustTilt      = 1.0
)

// zeroArea removes x's sum (its area, the spectrum at 0 Hz) evenly from its first n samples. A click with an area leaves a low thud
// behind any high-pass after it (a pedal's output stage, or a measurement's 500 Hz high-pass: a 14 dB bump at 470 Hz in lofi-fw's
// ring measure); a click without one does not.
func zeroArea(x []float64, n int) {
	var a float64
	for _, v := range x {
		a += v
	}
	for i := range n {
		x[i] -= a / float64(n)
	}
}

// genDust fills a dust tick and its noise: a click, not a ring. The tick is a one-sample spike followed by a white noise burst (0.1 to
// 0.3 of the spike) whose envelope decays exponentially with a time constant of 0.04 to 0.12 ms, so it is down 40 dB by 0.18 to 0.55 ms;
// its area is taken out (zeroArea), and it goes through 1 - k z^-1 with k from 0 (variant 0) to dustTilt (the last), a rise with no peak
// (the bright side of the spread; the area stays 0). The noise bank is the coloured part: white noise through three one-poles at 3 kHz (variant 0) to
// 12 kHz (the last), a smooth slope with no peak, under an envelope with a time constant of 0.06 to 0.1 ms, also without area; a tick
// mixes it at a share drawn per event, so the ticks' spectral centroid spreads by the variant and by the share. Every tick plays at the
// bank's own rate: the ticks differ by their noise, its share and its decay, not by a pitch. The draws are four and one per sample, as
// they were for the resonant tick, so the banks generated after this one (the scratches) keep the random stream they had; the noise bank
// takes its samples from its own stream, seeded by the fourth draw.
func genDust(dst, noise *[dustLen + 1]int16, v int, r *Rand) {
	const fs = GenRate
	tau := 0.00004 * (1 + 2*unit(r))
	tauNoise := 0.00006 + 0.00004*unit(r)
	amp := 0.3 + 0.3*unit(r)
	own := NewRand(r.Next())
	lp := 1000 * math.Pow(12, float64(v)/(dustVariants-1)) // the variants run from dull to bright: 3 to 12 kHz
	aLP := 1 - math.Exp(-2*math.Pi*lp/fs)
	var raw, nz [dustLen + 1]float64
	raw[0] = 1
	for n := range dustLen {
		w := 2*unit(r) - 1 // one draw a sample, the spike's too (unused), to keep the stream
		if n > 0 {
			raw[n] = amp * w * math.Exp(-float64(n)/(tau*fs))
		}
	}
	var l1, l2, l3 float64
	for n := range dustLen {
		w := 2*unit(&own) - 1
		l1 += (w - l1) * aLP
		l2 += (l1 - l2) * aLP
		l3 += (l2 - l3) * aLP
		nz[n] = l3 * math.Exp(-float64(n)/(tauNoise*fs))
	}
	zeroArea(raw[:dustLen], dustZeroOver)
	var tilted [dustLen + 1]float64 // the bright side of the spread: the click through 1 - k z^-1, k from 0 to dustTilt by variant (its area stays 0)
	k := dustTilt * float64(v) / (dustVariants - 1)
	for n := range dustLen {
		tilted[n] = raw[n]
		if n > 0 {
			tilted[n] -= k * raw[n-1]
		}
	}
	raw = tilted
	zeroArea(nz[:dustLen], dustZeroOver)
	normalise(dst[:], raw[:], dustLen, 32)
	normalise(noise[:], nz[:], dustLen, 32)
	for n := range noise {
		noise[n] = int16(math.Round(float64(noise[n]) * dustNoiseBank))
	}
}

// noiseBurst fills raw[:n] with the scratch hit's own recipe: white noise, high-passed at hpHz, then 2 or 3 one-poles at lpHz, under an
// attack and an exponential decay of time constant tau. The caller draws tau first, so the random stream stays what it was.
func noiseBurst(raw []float64, n int, fs, hpHz, lpHz float64, poles int, attack, tau float64, r *Rand) {
	aHP := 1 - math.Exp(-2*math.Pi*hpHz/fs)
	aLP := 1 - math.Exp(-2*math.Pi*lpHz/fs)
	var hp, l1, l2, l3 float64
	for i := range n {
		t := float64(i) / fs
		env := (1 - math.Exp(-t/attack)) * math.Exp(-t/tau)
		w := 2*unit(r) - 1
		hp += (w - hp) * aHP
		l1 += (w - hp - l1) * aLP
		l2 += (l1 - l2) * aLP
		l3 += (l2 - l3) * aLP
		out := l3
		if poles == 2 {
			out = l2
		}
		raw[i] = out * env * 3
	}
}

// genScratch fills a scratch hit: band-limited noise (high-passed near 1 kHz, then three one-poles near 3.5 kHz, so little is left
// above 8 kHz) under a 0.3 ms attack and a decay of 2 to 4 ms (one time constant per hit), plus a thump at 120 Hz that dies in 8 ms.
func genScratch(dst *[scratchLen + 1]int16, r *Rand) {
	const fs = 48000
	var raw [scratchLen + 1]float64
	tau := 0.003 * (0.7 + 0.6*unit(r))
	noiseBurst(raw[:], scratchLen, fs, 1000, 3500, 3, 0.0003, tau, r)
	for n := range scratchLen {
		t := float64(n) / fs
		raw[n] += 0.1 * math.Sin(2*math.Pi*120*t) * math.Exp(-t/0.008)
	}
	normalise(dst[:], raw[:], scratchLen, 64)
}

// normalise scales raw[:n] to a 16-bit peak of 32767 with a fade over the last
// fade samples, writing dst[:n+1] (the extra sample is 0, so an interpolating
// read never runs off the end).
func normalise(dst []int16, raw []float64, n, fade int) {
	peak := 0.0
	for i := range n {
		peak = math.Max(peak, math.Abs(raw[i]))
	}
	if peak == 0 {
		peak = 1
	}
	for i := range n {
		v := raw[i] / peak
		if i >= n-fade {
			v *= 0.5 * (1 + math.Cos(math.Pi*float64(i-(n-fade))/float64(fade)))
		}
		dst[i] = int16(math.Round(v * 32767))
	}
	dst[n] = 0
}

// goArray formats integers as a Go array literal: one brace level for a
// one-row array, one per row (an inner literal each) for a nested one.
func goArray(typ string, rows [][]int64, nested bool) string {
	var sb strings.Builder
	sb.WriteString(typ + "{\n")
	for _, row := range rows {
		sb.WriteString("\t")
		if nested {
			sb.WriteString("{")
		}
		for i, x := range row {
			if i > 0 {
				sb.WriteString(", ")
				if i%16 == 0 {
					sb.WriteString("\n\t")
				}
			}
			fmt.Fprint(&sb, x)
		}
		if nested {
			sb.WriteString("}")
		}
		sb.WriteString(",\n")
	}
	sb.WriteString("}")
	return sb.String()
}

func flat[T ~int16 | ~uint16 | ~uint8](v []T) []int64 {
	o := make([]int64, len(v))
	for i, x := range v {
		o[i] = int64(x)
	}
	return o
}

// source renders the generated file.
func (t *tableSet) source() string {
	var sb strings.Builder
	sb.WriteString("// Code generated by tablegen_test.go (go generate); DO NOT EDIT.\n\npackage noise\n\n")
	sb.WriteString("// expTab[i] is -ln((i+0.5)/256) in Q10: an exponential gap is the mean\n// times this, so a Poisson countdown is a multiply and a shift.\n")
	sb.WriteString("var expTab = " + goArray("[256]uint16", [][]int64{flat(t.expTab[:])}, false) + "\n\n")
	sb.WriteString("// weibullTab[c][q] is the q-th quantile of a Weibull of shape 0.5+0.1c and\n// scale 1, in Q10 (a severity is the scale times this).\n")
	var rows [][]int64
	for c := range t.weibullTab {
		rows = append(rows, flat(t.weibullTab[c][:]))
	}
	sb.WriteString("var weibullTab = " + goArray("[careSteps][quantiles]uint16", rows, true) + "\n\n")
	sb.WriteString("// depthProfile[p][k] is the depth shape across a scratch's hits, in Q15.\n")
	rows = nil
	for p := range t.depthProfile {
		rows = append(rows, flat(t.depthProfile[p][:]))
	}
	sb.WriteString("var depthProfile = " + goArray("[profiles][profilePts]uint16", rows, true) + "\n\n")
	sb.WriteString("// popBank holds the pops: a short impulse through a resonant two-pole whose\n// frequency falls from about 100 Hz to about 20 Hz. The range is the author's\n// inference of what a pop sounds like, not a sourced figure.\n")
	rows = nil
	for p := range t.popBank {
		rows = append(rows, flat(t.popBank[p][:]))
	}
	sb.WriteString("var popBank = " + goArray("[popVariants][popLen + 1]int16", rows, true) + "\n\n")
	sb.WriteString("// thumpBank holds the pops' second body: a short step through a resonant two-pole at about 80 to 400 Hz\n// falling a little. The range is the author's inference, as popBank's.\n")
	rows = nil
	for p := range t.thumpBank {
		rows = append(rows, flat(t.thumpBank[p][:]))
	}
	sb.WriteString("var thumpBank = " + goArray("[thumpVariants][popLen + 1]int16", rows, true) + "\n\n")
	sb.WriteString("// crackBank holds the pops' sharp edge: a burst of 1 to 8 samples through a high-Q two-pole at 2 to 9 kHz that\n// dies in 0.3 to 3 ms. The ranges are the owner's brief.\n")
	rows = nil
	for p := range t.crackBank {
		rows = append(rows, flat(t.crackBank[p][:]))
	}
	sb.WriteString("var crackBank = " + goArray("[crackVariants][crackLen + 1]int16", rows, true) + "\n\n")
	sb.WriteString("// mixTab[b][q] is the crack share of a pop of severity class b (a quarter of full scale each), Q8: 0 is a pure\n// thump, 256 a pure crack, between them a mix; a higher class leans to cracks.\n")
	rows = nil
	for b := range t.mixTab {
		rows = append(rows, flat(t.mixTab[b][:]))
	}
	sb.WriteString("var mixTab = " + goArray("[mixBuckets][quantiles]uint16", rows, true) + "\n\n")
	sb.WriteString("// clusterN[s][q] is the number of children of a parent at Cluster step s: a Poisson of mean 0.6 s, at most 8, read by 6 bits.\n")
	rows = nil
	for s := range t.clusterN {
		rows = append(rows, flat(t.clusterN[s][:]))
	}
	sb.WriteString("var clusterN = " + goArray("[ClusterMax + 1][quantiles]uint8", rows, true) + "\n\n")
	sb.WriteString("// clusterOff[(n-1)*16+r] holds n sorted uniform offsets in Q15 of the cluster window: where a parent's n children fall.\n")
	rows = nil
	for s := range t.clusterOff {
		rows = append(rows, flat(t.clusterOff[s][:]))
	}
	sb.WriteString("var clusterOff = " + goArray("[clusterMaxKids * clusterRows][clusterMaxKids]uint16", rows, true) + "\n\n")
	sb.WriteString("// dustBank holds the dust clicks: a one-sample spike and a short white noise burst decaying in about 0.5 ms; no resonance.\n")
	rows = nil
	for p := range t.dustBank {
		rows = append(rows, flat(t.dustBank[p][:]))
	}
	sb.WriteString("var dustBank = " + goArray("[dustVariants][dustLen + 1]int16", rows, true) + "\n\n")
	sb.WriteString("// dustNoise holds the noise each dust tick carries under its click: duller noise (white through three one-poles at 3 to 12 kHz, by variant) with a decay of 0.06 to 0.1 ms baked in. A tick\n// mixes it at a share drawn per event.\n")
	rows = nil
	for p := range t.dustNoise {
		rows = append(rows, flat(t.dustNoise[p][:]))
	}
	sb.WriteString("var dustNoise = " + goArray("[dustVariants][dustLen + 1]int16", rows, true) + "\n\n")
	sb.WriteString("// scratchBank holds the scratch hits: a tick of band-limited noise with a\n// small low thump.\n")
	rows = nil
	for p := range t.scratchBank {
		rows = append(rows, flat(t.scratchBank[p][:]))
	}
	sb.WriteString("var scratchBank = " + goArray("[scratchVariants][scratchLen + 1]int16", rows, true) + "\n")
	return sb.String()
}

func dataFile() string { return "tables_data.go" }

// TestGenerateTables writes the data file when run with -write (see go generate).
func TestGenerateTables(t *testing.T) {
	if !*writeTables {
		t.Skip("run with -write (go generate) to rewrite " + dataFile())
	}
	src, err := format.Source([]byte(buildTables().source()))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dataFile(), src, 0o644); err != nil {
		t.Fatal(err)
	}
}

// checkTables holds a table set to what the effects rely on, as properties (not as a copy of the generator's output): the tables that
// ship and the ones the generator makes now must both have them. A generator change that breaks one is caught; one that only moves the
// numbers is not a bug.
func checkTables(t *testing.T, ts *tableSet) {
	t.Helper()
	// expTab: the exponential gap factor, falling from about 6.4 (x 1024) to about 0, with a mean of 1
	var sum float64
	for i, v := range ts.expTab {
		if i > 0 && v > ts.expTab[i-1] {
			t.Fatalf("expTab rises at %d", i)
		}
		sum += float64(v)
	}
	if m := sum / 256 / 1024; m < 0.99 || m > 1.01 || ts.expTab[0] < 6000 || ts.expTab[255] > 8 {
		t.Errorf("expTab mean %.4f, runs %d to %d: want mean 1 and 6390 to 2", m, ts.expTab[0], ts.expTab[255])
	}
	// weibullTab[c]: the quantiles of a Weibull of shape 0.5 + 0.1 c, scale 1 (Q10), rising
	for c := range ts.weibullTab {
		shape := 0.5 + 0.1*float64(c)
		for q := range ts.weibullTab[c] {
			if q > 0 && ts.weibullTab[c][q] < ts.weibullTab[c][q-1] {
				t.Fatalf("weibullTab[%d] falls at %d", c, q)
			}
			want := math.Pow(-math.Log(1-(float64(q)+0.5)/quantiles), 1/shape) * 1024
			if got := float64(ts.weibullTab[c][q]); math.Abs(got-want) > 1+0.01*want && want < 65535 {
				t.Errorf("weibullTab[%d][%d] = %.0f, a Weibull of shape %.1f has %.0f", c, q, got, shape, want)
			}
		}
	}
	// depthProfile: flat, rising 0.4 to 1, falling 1 to 0.4, a bump 0.4 - 1 - 0.4 (Q15)
	p := ts.depthProfile
	n := profilePts - 1
	for k := range profilePts {
		if p[0][k] < 32700 || p[1][k] > 32767 || p[2][k] > 32767 || p[3][k] > 32767 {
			t.Fatalf("depthProfile out of range at %d", k)
		}
		if k > 0 && (p[1][k] < p[1][k-1] || p[2][k] > p[2][k-1]) {
			t.Fatalf("depthProfile rising/falling not monotonic at %d", k)
		}
	}
	if a, b := float64(p[1][0])/32767, float64(p[2][n])/32767; math.Abs(a-0.4) > 0.01 || math.Abs(b-0.4) > 0.01 || p[1][n] < 32700 || p[2][0] < 32700 {
		t.Errorf("rising/falling profiles run %.2f to %d and %d to %.2f, want 0.4 to 1 and 1 to 0.4", a, p[1][n], p[2][0], b)
	}
	if p[3][0] > 14000 || p[3][n] > 14000 || p[3][n/2] < 32000 {
		t.Errorf("the bump runs %d - %d - %d, want 0.4 - 1 - 0.4", p[3][0], p[3][n/2], p[3][n])
	}
	// the banks: a usable level, a start and an end that do not click
	bank := func(name string, row []int16, minPeak int) {
		var pk int
		for _, v := range row {
			pk = max(pk, int(v), -int(v))
		}
		if pk < minPeak || pk > 32767 {
			t.Errorf("%s: peak %d, want %d to 32767", name, pk, minPeak)
		}
		if e := max(int(row[len(row)-1]), -int(row[len(row)-1])); e > pk/50 {
			t.Errorf("%s: ends at %d against a peak of %d (a click)", name, e, pk)
		}
	}
	for v := range ts.popBank {
		bank("popBank", ts.popBank[v][:], 8000)
	}
	for v := range ts.thumpBank {
		bank("thumpBank", ts.thumpBank[v][:], 8000)
	}
	for v := range ts.crackBank {
		bank("crackBank", ts.crackBank[v][:], 8000)
	}
	for v := range ts.dustBank {
		bank("dustBank", ts.dustBank[v][:], 8000)
		bank("dustNoise", ts.dustNoise[v][:], 4000)
	}
	for v := range ts.scratchBank {
		bank("scratchBank", ts.scratchBank[v][:], 8000)
	}
	// mixTab: the crack share of an event (0 to 256) rises with the severity class
	var prev float64
	for b := range ts.mixTab {
		var m float64
		for _, v := range ts.mixTab[b] {
			if v > 256 {
				t.Fatalf("mixTab[%d] has %d over 256", b, v)
			}
			m += float64(v) / quantiles
		}
		if b > 0 && m <= prev {
			t.Errorf("mixTab class %d has a mean crack share %.1f, not above class %d's %.1f", b, m, b-1, prev)
		}
		prev = m
	}
	// clusterN: step 0 has no children, step s has a mean of 0.6 s, at most clusterMaxKids
	for s := range ts.clusterN {
		var m float64
		for _, v := range ts.clusterN[s] {
			if v > clusterMaxKids {
				t.Fatalf("clusterN[%d] has %d children, at most %d", s, v, clusterMaxKids)
			}
			m += float64(v) / quantiles
		}
		if want := 0.6 * float64(s); math.Abs(m-want) > 0.1+0.1*want {
			t.Errorf("clusterN[%d] has a mean of %.2f children, want about %.1f", s, m, want)
		}
	}
	// clusterOff: for a row of n children, the first n offsets (Q15 of the window) rise and stay inside it
	for row := range ts.clusterOff {
		kids := row/clusterRows + 1
		for k := 0; k < kids; k++ {
			v := ts.clusterOff[row][k]
			if v == 0 || v > 32767 || k > 0 && v < ts.clusterOff[row][k-1] {
				t.Fatalf("clusterOff row %d (%d children) offset %d is %d after %d", row, kids, k, v, ts.clusterOff[row][max(k-1, 0)])
			}
		}
	}
}

func TestTheShippedTablesHaveTheirProperties(t *testing.T) {
	checkTables(t, &tableSet{expTab: expTab, weibullTab: weibullTab, depthProfile: depthProfile, popBank: popBank, dustBank: dustBank, dustNoise: dustNoise,
		scratchBank: scratchBank, thumpBank: thumpBank, crackBank: crackBank, mixTab: mixTab, clusterN: clusterN, clusterOff: clusterOff})
}

func TestTheGeneratorMakesTablesWithTheSameProperties(t *testing.T) {
	checkTables(t, buildTables())
}

// BenchmarkBuildTables is what start-up used to cost on the host: the reason
// the tables are generated at build time (the board's soft-float is thousands
// of times slower than this).
func BenchmarkBuildTables(b *testing.B) {
	for range b.N {
		buildTables()
	}
}
