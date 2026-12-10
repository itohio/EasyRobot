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
// writes tables_data_48k.go and tables_data_24k.go. The tests below check that
// the committed files are what the generator makes now.

var writeTables = flag.Bool("write", false, "rewrite tables_data_<rate>.go from the generator")

// tableSet has the same fields as the package's tables.
type tableSet struct {
	expTab       [256]uint16
	weibullTab   [careSteps][quantiles]uint16
	scratchRevs  [quantiles]uint8
	depthProfile [profiles][profilePts]uint16
	popBank      [popVariants][popLen + 1]int16
	dustBank     [dustVariants][dustLen + 1]int16
	dustNoise    [dustVariants][dustLen + 1]int16
	scratchBank  [scratchVariants][scratchLen + 1]int16
}

func buildTables() *tableSet {
	t := new(tableSet)
	expTab, weibullTab, scratchRevs, depthProfile := &t.expTab, &t.weibullTab, &t.scratchRevs, &t.depthProfile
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
	for q := range scratchRevs {
		u := (float64(q) + 0.5) / quantiles
		scratchRevs[q] = uint8(math.Round(2 * math.Exp(u*math.Log(20))))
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
		genDust(&dustBank[v], &t.dustNoise[v], &r)
	}
	for v := range scratchBank {
		genScratch(&scratchBank[v], &r)
	}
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

// genDust fills a dust tick and its noise: the tick is a raised-cosine pulse of 0.1 to 0.3 ms (the soft edge) through a two-pole
// resonator at 1 to 3 kHz whose amplitude decays with a time constant of 0.5 to 2 ms; the noise is white noise through a 800 Hz
// high-pass and three one-poles near 3 kHz (so almost nothing is left above 8 kHz), under the same attack and an envelope with a
// time constant of 0.8 to 1.6 ms.
func genDust(dst, noise *[dustLen + 1]int16, r *Rand) {
	const fs = GenRate
	f := 1000 + 2000*unit(r)
	tau := 0.0005 * math.Pow(4, unit(r))
	rho := math.Exp(-1 / (tau * fs))
	a1, a2 := 2*rho*math.Cos(2*math.Pi*f/fs), -rho*rho
	attack := max(int(math.Round((0.0001+0.0002*unit(r))*fs)), 2)
	var y1, y2 float64
	var raw, nz [dustLen + 1]float64
	envTau := 0.0008 * (1 + unit(r))
	aHP := 1 - math.Exp(-2*math.Pi*800/fs)
	aLP := 1 - math.Exp(-2*math.Pi*2500/fs)
	var hp, l1, l2, l3 float64
	for n := range dustLen {
		ramp := 1.0
		x := 0.0
		if n < attack { // the soft edge: the pulse and the noise's ramp are raised cosines
			ramp = 0.5 * (1 - math.Cos(math.Pi*float64(n+1)/float64(attack+1)))
			x = math.Sin(math.Pi * float64(n+1) / float64(attack+1))
		}
		y := x + a1*y1 + a2*y2
		raw[n] = y
		y2, y1 = y1, y
		w := 2*unit(r) - 1
		hp += (w - hp) * aHP
		l1 += (w - hp - l1) * aLP
		l2 += (l1 - l2) * aLP
		l3 += (l2 - l3) * aLP
		nz[n] = l3 * ramp * math.Exp(-float64(n)/(envTau*fs))
	}
	normalise(dst[:], raw[:], dustLen, 32)
	normalise(noise[:], nz[:], dustLen, 32)
}

// genScratch fills a scratch hit: band-limited noise (high-passed near 1 kHz, then three one-poles near 3.5 kHz, so little is left
// above 8 kHz) under a 0.3 ms attack and a decay of 2 to 4 ms (one time constant per hit), plus a thump at 120 Hz that dies in 8 ms.
func genScratch(dst *[scratchLen + 1]int16, r *Rand) {
	const fs = 48000
	aHP := 1 - math.Exp(-2*math.Pi*1000/fs)
	aLP := 1 - math.Exp(-2*math.Pi*3500/fs)
	var hp, l1, l2, l3 float64
	var raw [scratchLen + 1]float64
	tau := 0.003 * (0.7 + 0.6*unit(r))
	for n := range scratchLen {
		t := float64(n) / fs
		env := (1 - math.Exp(-t/0.0003)) * math.Exp(-t/tau)
		w := 2*unit(r) - 1
		hp += (w - hp) * aHP
		l1 += (w - hp - l1) * aLP
		l2 += (l1 - l2) * aLP
		l3 += (l2 - l3) * aLP
		raw[n] = l3*env*3 + 0.1*math.Sin(2*math.Pi*120*t)*math.Exp(-t/0.008)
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

// source renders the generated file for this generator rate.
func (t *tableSet) source() string {
	tag := "!gen24k"
	if genShift == 1 {
		tag = "gen24k"
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "// Code generated by tablegen_test.go (go generate); DO NOT EDIT.\n\n//go:build %s\n\npackage noise\n\n", tag)
	sb.WriteString("// expTab[i] is -ln((i+0.5)/256) in Q10: an exponential gap is the mean\n// times this, so a Poisson countdown is a multiply and a shift.\n")
	sb.WriteString("var expTab = " + goArray("[256]uint16", [][]int64{flat(t.expTab[:])}, false) + "\n\n")
	sb.WriteString("// weibullTab[c][q] is the q-th quantile of a Weibull of shape 0.5+0.1c and\n// scale 1, in Q10 (a severity is the scale times this).\n")
	var rows [][]int64
	for c := range t.weibullTab {
		rows = append(rows, flat(t.weibullTab[c][:]))
	}
	sb.WriteString("var weibullTab = " + goArray("[careSteps][quantiles]uint16", rows, true) + "\n\n")
	sb.WriteString("// scratchRevs[q] is a scratch's number of revolutions: 2 to 40, log-uniform.\n")
	sb.WriteString("var scratchRevs = " + goArray("[quantiles]uint8", [][]int64{flat(t.scratchRevs[:])}, false) + "\n\n")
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
	sb.WriteString("// dustBank holds the dust ticks: soft-edged, a resonator at 1 to 3 kHz decaying in 0.5 to 2 ms.\n")
	rows = nil
	for p := range t.dustBank {
		rows = append(rows, flat(t.dustBank[p][:]))
	}
	sb.WriteString("var dustBank = " + goArray("[dustVariants][dustLen + 1]int16", rows, true) + "\n\n")
	sb.WriteString("// dustNoise holds the noise each dust tick carries under its click: white noise band-limited to about 800 Hz to 4 kHz, with the\n// tick's attack and decay baked in. A tick mixes it at a share drawn per event.\n")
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

func dataFile() string {
	if genShift == 1 {
		return "tables_data_24k.go"
	}
	return "tables_data_48k.go"
}

// TestGenerateTables writes the data file for this build's generator rate when
// run with -write (see go generate).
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

// TestCommittedTablesAreWhatTheGeneratorMakes catches a generator change that
// was not followed by go generate (or a hand edit of the data).
func TestCommittedTablesAreWhatTheGeneratorMakes(t *testing.T) {
	got := tableSet{expTab, weibullTab, scratchRevs, depthProfile, popBank, dustBank, dustNoise, scratchBank}
	if want := buildTables(); got != *want {
		t.Fatalf("the committed tables differ from the generator's: run go generate ./x/math/dsp/noise")
	}
}

// BenchmarkBuildTables is what start-up used to cost on the host: the reason
// the tables are generated at build time (the board's soft-float is thousands
// of times slower than this).
func BenchmarkBuildTables(b *testing.B) {
	for range b.N {
		buildTables()
	}
}
