package noise

import (
	"math"
	"testing"
)

const sr = GenRate

// run processes seconds of silence through e in blocks of 64 and returns the
// two channels.
func run(e Effect, seconds float64) (l, r []int32) {
	n := int(seconds * sr)
	l, r = make([]int32, n), make([]int32, n)
	for i := 0; i < n; i += 64 {
		j := min(i+64, n)
		e.Process(l[i:j], r[i:j])
	}
	return
}

func peak(x []int32) (p int32) {
	for _, v := range x {
		p = max(p, v, -v)
	}
	return
}

func rms(x []int32) float64 {
	var s float64
	for _, v := range x {
		s += float64(v) * float64(v)
	}
	return math.Sqrt(s / float64(len(x)))
}

func within(got, want, tol float64) bool { return math.Abs(got-want) <= tol*want }

func TestSaturationAndScaleStayInTheTwentyFourBitRange(t *testing.T) {
	if AddSat(FullScale-1, 1000) != FullScale-1 || AddSat(-FullScale, -1000) != -FullScale {
		t.Error("AddSat does not clamp at the 24-bit limits")
	}
	if Sat(FullScale) != FullScale-1 || Sat(-FullScale-1) != -FullScale {
		t.Error("Sat limits")
	}
	for _, x := range []int32{0, 1, -1, 12345, -12345, FullScale - 1, -FullScale, 777777, -888888} {
		for _, g := range []int32{0, 1, 100, 16384, 32767, 32768} {
			want := int32(int64(x) * int64(g) >> 15)
			if d := Scale(x, g) - want; d < -1 || d > 1 {
				t.Errorf("Scale(%d, %d) = %d, want %d", x, g, Scale(x, g), want)
			}
		}
	}
}

func TestEffectsSaturateAtFullScaleOnALoudSignal(t *testing.T) {
	l, r := make([]int32, 4800), make([]int32, 4800)
	for i := range l {
		l[i], r[i] = FullScale-1, -FullScale
	}
	h := NewHiss(sr, 1, HissVinyl, 0.2)
	d := NewDust(sr, 2, 500, 2, 1)
	p := NewPops(sr, 3, 500, 1, 1)
	s := NewScratch(sr, 4, 50, 1, 1, RPM78)
	for range 50 {
		Chain{h, d, p, s}.Process(l, r)
		for i := range l {
			l[i], r[i] = Sat(l[i]), Sat(r[i])
			if l[i] > FullScale-1 || r[i] < -FullScale {
				t.Fatal("left the 24-bit range")
			}
		}
	}
}

func TestEventRatesMatchTheRateSetting(t *testing.T) {
	for _, c := range []struct {
		name string
		e    interface {
			Effect
			Events() uint32
		}
		rate, secs float64
	}{
		{"pops", NewPops(sr, 11, 5, 1.5, 0.5), 5, 200},
		{"dust", NewDust(sr, 12, 25, 2, 0.1), 25, 40},
	} {
		run(c.e, c.secs)
		got := float64(c.e.Events()) / c.secs
		if !within(got, c.rate, 0.10) {
			t.Errorf("%s: %.2f events per second, want %.2f +-10 %%", c.name, got, c.rate)
		}
	}
}

func TestScratchBirthsFollowTheRateAndNeverOverfillThePool(t *testing.T) {
	s := NewScratch(sr, 21, 0.2, 2, 0.5, RPM78)
	n := 600 * sr
	l, r := make([]int32, 64), make([]int32, 64)
	for i := 0; i < n; i += 64 {
		s.Process(l, r)
		if s.Active() > scratchSlots {
			t.Fatalf("%d slots in use, the pool has %d", s.Active(), scratchSlots)
		}
	}
	got := float64(s.Births()) / 600
	if !within(got, 0.2, 0.2) {
		t.Errorf("%.3f scratches born per second, want 0.2 +-20 %%", got)
	}
}

func TestThePoolIsNeverOverfilledAtAHighRate(t *testing.T) {
	s := NewScratch(sr, 22, 20, 2, 0.5, RPM33)
	l, r := make([]int32, 64), make([]int32, 64)
	most := 0
	for range GenRate * 60 / 64 {
		s.Process(l, r)
		most = max(most, s.Active())
		live := 0
		for k := range s.slots {
			if s.slots[k].live || s.slots[k].play {
				live++
			}
		}
		if live > scratchSlots || live != s.Active() {
			t.Fatalf("live %d, Active %d, pool %d", live, s.Active(), scratchSlots)
		}
	}
	if most != scratchSlots {
		t.Errorf("at 20 births a second the pool should fill, at most %d used", most)
	}
}

func TestWeibullSeverityFollowsCare(t *testing.T) {
	// The mean of a Weibull of shape k and scale s is s*Gamma(1+1/k).
	for _, care := range []float64{0.5, 1.5, 5} {
		e := &events{}
		e.init(31)
		e.setCare(care)
		e.setScale(0.5)
		var sum float64
		const n = 200000
		for range n {
			sum += float64(e.severity())
		}
		got := sum / n / Q15One
		want := 0.5 * math.Gamma(1+1/care)
		if care < 1 { // the tail is clamped at full scale: E[min(X, 1)] = integral of exp(-(x/s)^k) from 0 to 1
			want = 0
			for x := 0.0; x < 1; x += 1e-5 {
				want += math.Exp(-math.Pow(x/0.5, care)) * 1e-5
			}
		}
		tol := 0.06
		if care < 1 {
			tol = 0.10 // 64 quantiles carry the heavy tail only roughly
		}
		if !within(got, want, tol) {
			t.Errorf("care %.1f: mean severity %.3f, want %.3f +-%.0f %%", care, got, want, tol*100)
		}
	}
}

func TestEveryBankPopFallsInFrequencyOverItsLength(t *testing.T) {
	for v := range popBank {
		var cross []int
		for i := 1; i < popLen-200; i++ {
			if (popBank[v][i-1] < 0) != (popBank[v][i] < 0) {
				cross = append(cross, i)
			}
		}
		if len(cross) < 6 {
			t.Fatalf("pop %d has only %d zero crossings", v, len(cross))
		}
		first := float64(cross[3]-cross[0]) / 3
		last := float64(cross[len(cross)-1]-cross[len(cross)-4]) / 3
		if last <= first*1.3 {
			t.Errorf("pop %d: half-period %.0f samples at the start, %.0f at the end: the frequency does not fall", v, first, last)
		}
	}
}

func TestEveryBankSoundIsUsedAndTheTablesAreSane(t *testing.T) {
	p := NewPops(sr, 41, 50, 1.5, 0.5)
	p.SetBalance(PopBalanceMid) // all 12 low and 8 thump variants are in the draw once the balance leaves 0
	d := NewDust(sr, 42, 200, 2, 0.1)
	s := NewScratch(sr, 43, 2, 2, 0.5, RPM78)
	pops, dust, scratch := map[*[popLen + 1]int16]bool{}, map[*[dustLen + 1]int16]bool{}, map[*[scratchLen + 1]int16]bool{}
	l, r := make([]int32, 64), make([]int32, 64)
	for range GenRate * 120 / 64 {
		p.Process(l, r)
		d.Process(l, r)
		s.Process(l, r)
		if p.bank != nil {
			pops[p.bank] = true
		}
		if d.bank != nil {
			dust[d.bank] = true
		}
		for k := range s.slots {
			if s.slots[k].bank != nil {
				scratch[s.slots[k].bank] = true
			}
		}
	}
	if len(pops) != popVariants+thumpVariants || len(dust) != dustVariants || len(scratch) != scratchVariants {
		t.Errorf("variants used: pops %d/%d, dust %d/%d, scratch %d/%d",
			len(pops), popVariants+thumpVariants, len(dust), dustVariants, len(scratch), scratchVariants)
	}
	lo, hi := scratchRevs[0], scratchRevs[quantiles-1]
	if lo < 2 || lo > 3 || hi < 30 || hi > 40 {
		t.Errorf("revolutions span %d to %d, want a few to tens (2..3 to 30..40)", lo, hi)
	}
	for q := 1; q < quantiles; q++ {
		if scratchRevs[q] < scratchRevs[q-1] {
			t.Fatal("revolution table is not increasing")
		}
	}
	if expTab[0] < 6000 || expTab[255] > 8 {
		t.Errorf("exponential table runs %d..%d, want about 6390..2", expTab[0], expTab[255])
	}
}

func TestDustIsMuchQuieterThanPopsAtTheDefaults(t *testing.T) {
	dl, _ := run(NewDust(sr, 51, 25, 2, 0.05), 60)
	pl, _ := run(NewPops(sr, 52, 0.2, 1.5, 0.5), 120)
	if peak(dl)*3 > peak(pl) { // 3x: the pops carry cracks now, so a draw of pops can be a little less than its thumps' peak
		t.Errorf("dust peak %d against pops peak %d: want dust at least 3x quieter", peak(dl), peak(pl))
	}
}

func TestWidthZeroIsMonoAndTheDefaultWidthIsSmallAndBounded(t *testing.T) {
	for _, mk := range []struct {
		name string
		make func(w float64) Effect
	}{
		{"pops", func(w float64) Effect { p := NewPops(sr, 61, 20, 1.5, 0.5); p.SetWidth(w); return p }},
		{"dust", func(w float64) Effect { d := NewDust(sr, 62, 200, 2, 0.3); d.SetWidth(w); return d }},
		{"scratch", func(w float64) Effect { s := NewScratch(sr, 63, 5, 2, 0.5, RPM78); s.SetWidth(w); return s }},
	} {
		l, r := run(mk.make(0), 20)
		if peak(l) == 0 {
			t.Fatalf("%s makes no sound", mk.name)
		}
		for i := range l {
			if l[i] != r[i] {
				t.Fatalf("%s width 0: left and right differ at %d (%d, %d)", mk.name, i, l[i], r[i])
			}
		}
		l, r = run(mk.make(0.15), 20)
		var diff, pk int32
		for i := range l {
			diff = max(diff, l[i]-r[i], r[i]-l[i])
			pk = max(pk, l[i], r[i])
		}
		if diff == 0 {
			t.Errorf("%s width 0.15: no stereo difference at all", mk.name)
		}
		if float64(diff) > 0.15*float64(pk) {
			t.Errorf("%s width 0.15: L/R difference %d against peak %d: not small", mk.name, diff, pk)
		}
	}
}

func TestAScratchHitsItsRevolutionsAtThePeriodPlusDriftThenFreesItsSlot(t *testing.T) {
	s := NewScratch(sr, 71, 0.001, 2, 0.5, RPM78) // births by hand
	s.until = 1 << 30
	s.born()
	sl := &s.slots[0]
	revs, drift, period := sl.left, sl.drift, s.period
	if revs < 2 || revs > 40 || s.Active() != 1 {
		t.Fatalf("born with %d revolutions, %d active", revs, s.Active())
	}
	var times []int
	last := s.count
	l, r := make([]int32, 1), make([]int32, 1)
	for i := 0; i < GenRate*60 && s.Active() > 0; i++ {
		s.Process(l, r)
		if s.count != last {
			last = s.count
			times = append(times, i)
		}
	}
	if int32(len(times)) != revs {
		t.Fatalf("%d hits, want %d revolutions", len(times), revs)
	}
	for k := 1; k < len(times); k++ {
		gap := int32(times[k] - times[k-1])
		if d := gap - (period + drift); d < -scratchJitter || d > scratchJitter {
			t.Errorf("hit %d came %d samples after the last: want %d +-%d (period %d, drift %d)", k, gap, period+drift, scratchJitter, period, drift)
		}
	}
	if s.Active() != 0 || sl.live || sl.play {
		t.Error("the slot was not freed after its last hit")
	}
}

func TestAScratchsDepthFollowsItsProfileWithinThePerHitVariation(t *testing.T) {
	for prof := range profiles {
		s := NewScratch(sr, 81+uint32(prof), 0.001, 2, 0.5, RPM78)
		s.until = 1 << 30
		s.born()
		sl := &s.slots[0]
		sl.prof = uint8(prof)
		sl.profStep = uint32((profilePts - 1) << 16 / max(sl.left-1, 1))
		sl.depth = 20000
		revs := int(sl.left)
		l, r := make([]int32, 1), make([]int32, 1)
		for i := 0; i < GenRate*60 && s.Active() > 0; i++ {
			s.Process(l, r)
		}
		got := make([]float32, recentEvents)
		n := s.Recent(got)
		for k := range n {
			hit := revs - n + k
			want := 20000 * float64(depthProfile[prof][(uint32(hit)*sl.profStep)>>16]) / 32768 / Q15One
			if !within(float64(got[k]), want, 0.16) {
				t.Errorf("profile %d, hit %d of %d: depth %.3f, want %.3f +-16 %%", prof, hit, revs, got[k], want)
			}
		}
	}
}

func TestHissLevelToneAndVinylRumble(t *testing.T) {
	l, _ := run(NewHiss(sr, 91, HissTape, 0.01), 5)
	if got := rms(l) / FullScale; !within(got, 0.01, 0.15) {
		t.Errorf("tape hiss RMS %.4f of full scale, want 0.01 +-15 %%", got)
	}
	// Low-passed: the sample-to-sample difference carries less than white noise's.
	var dsum float64
	for i := 1; i < len(l); i++ {
		d := float64(l[i] - l[i-1])
		dsum += d * d
	}
	if ratio := math.Sqrt(dsum/float64(len(l))) / rms(l); ratio > 1.0+0.2*genShift { // the same cutoff is a smaller share of the band at the half rate
		t.Errorf("difference to RMS ratio %.2f: the hiss is not low-passed (white would be 1.41)", ratio)
	}
	v, _ := run(NewHiss(sr, 91, HissVinyl, 0.01), 5)
	var mean float64
	for _, x := range v {
		mean += float64(x)
	}
	if rms(v) <= rms(l) {
		t.Errorf("vinyl RMS %.0f is not above tape %.0f: no rumble", rms(v), rms(l))
	}
}

func TestMuteFreezesEventsAndTheCapLimitsThePeak(t *testing.T) {
	p := NewPops(sr, 101, 20, 1.5, 0.9)
	p.SetMute(true)
	l, _ := run(p, 5)
	if peak(l) != 0 || p.Events() != 0 || p.Position() != 5*sr {
		t.Errorf("muted: peak %d, events %d, position %d", peak(l), p.Events(), p.Position())
	}
	p.SetMute(false)
	p.SetCap(FullScale / 10)
	l, _ = run(p, 10)
	if peak(l) == 0 || peak(l) > FullScale/10 {
		t.Errorf("cap %d: peak %d", FullScale/10, peak(l))
	}
}

func TestNothingAllocatesWhileProcessing(t *testing.T) {
	h := NewHiss(sr, 1, HissVinyl, 0.01)
	d := NewDust(sr, 2, 500, 2, 0.3)
	p := NewPops(sr, 3, 100, 1, 0.5)
	s := NewScratch(sr, 4, 20, 1, 0.5, RPM45)
	chain := Chain{h, d, p, s}
	l, r := make([]int32, 64), make([]int32, 64)
	if n := testing.AllocsPerRun(2000, func() { chain.Process(l, r) }); n != 0 {
		t.Errorf("the chain allocated %v times per block", n)
	}
}

func BenchmarkChainBlock64(b *testing.B) {
	chain := Chain{NewHiss(sr, 1, HissVinyl, 0.01), NewDust(sr, 2, 100, 2, 0.1), NewPops(sr, 3, 2, 1.5, 0.5), NewScratch(sr, 4, 10, 2, 0.5, RPM78)}
	l, r := make([]int32, 64), make([]int32, 64)
	for range b.N {
		chain.Process(l, r)
	}
}
