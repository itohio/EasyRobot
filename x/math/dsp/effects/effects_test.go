package effects

import (
	"math"
	"testing"
)

const testRate = 48000

func silence(n int) ([]float32, []float32) {
	return make([]float32, n), make([]float32, n)
}

func equal(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func peak(x []float32) float32 {
	var p float32
	for _, v := range x {
		p = max(p, float32(math.Abs(float64(v))))
	}
	return p
}

func TestEffectSameSeedSameOutput(t *testing.T) {
	mk := func() Effect {
		return NewDust(testRate, 7, DustDefaults())
	}
	l1, r1 := silence(testRate)
	l2, r2 := silence(testRate)
	mk().Process(l1, r1)
	mk().Process(l2, r2)
	if !equal(l1, l2) || !equal(r1, r2) {
		t.Fatal("same seed produced different output")
	}
	l3, r3 := silence(testRate)
	NewDust(testRate, 8, DustDefaults()).Process(l3, r3)
	if equal(l1, l3) {
		t.Fatal("different seeds produced identical output")
	}
}

func TestEffectMuteAddsNothing(t *testing.T) {
	for _, e := range []Effect{
		NewHiss(testRate, 1, HissTape, 0.5),
		NewDust(testRate, 1, DustDefaults()),
		NewPops(testRate, 1, PopsDefaults()),
	} {
		e.SetLevel(1)
		e.SetMute(true)
		l, r := silence(testRate)
		e.Process(l, r)
		if peak(l) != 0 || peak(r) != 0 {
			t.Fatalf("%T muted but added peak L=%v R=%v", e, peak(l), peak(r))
		}
	}
}

func TestEffectLevelCapsPeak(t *testing.T) {
	const cap = 0.05
	strong := DustDefaults()
	strong.Strength = Weibull{Shape: 2, Scale: 5} // impulses far above the cap
	for _, e := range []Effect{
		NewHiss(testRate, 3, HissVinyl, 1),
		NewDust(testRate, 3, strong),
		NewPops(testRate, 3, PopsDefaults()),
	} {
		e.SetLevel(cap)
		l, r := silence(10 * testRate)
		e.Process(l, r)
		if p := peak(l); p > cap+1e-6 {
			t.Errorf("%T: L peak %v above level %v", e, p, cap)
		}
		if p := peak(r); p > cap+1e-6 {
			t.Errorf("%T: R peak %v above level %v", e, p, cap)
		}
		if peak(l) == 0 {
			t.Errorf("%T: produced nothing in 10 s", e)
		}
	}
}

func TestEffectMixesIntoInput(t *testing.T) {
	// The effects add to the passing signal; they must not overwrite it.
	l, r := silence(testRate)
	for i := range l {
		l[i] = 0.25
		r[i] = -0.25
	}
	NewHiss(testRate, 5, HissTape, 0.01).Process(l, r)
	var mean float64
	for _, v := range l {
		mean += float64(v)
	}
	mean /= float64(len(l))
	if math.Abs(mean-0.25) > 0.01 {
		t.Fatalf("input DC changed: mean L = %v, want about 0.25", mean)
	}
}

func TestPopsEventCountNearRate(t *testing.T) {
	// Poisson arrivals: over 60 s at rate lambda per second, per channel,
	// the count is lambda*60 +- a few sqrt(count).
	cfg := PopsDefaults()
	cfg.Gap = Exponential{Mean: 1.0 / 2} // 2 pops per second per channel
	cfg.CrackleMin, cfg.CrackleMax = 0, 0
	p := NewPops(testRate, 11, cfg)
	const seconds = 60
	l, r := silence(seconds * testRate)
	p.Process(l, r)
	want := 2.0 * 2 * seconds // both channels
	got := float64(p.Events())
	if math.Abs(got-want) > 4*math.Sqrt(want) {
		t.Fatalf("pops events = %v in %d s, want about %v", got, seconds, want)
	}
}

func TestPopsDecayAndCrackleBurst(t *testing.T) {
	cfg := PopsDefaults()
	cfg.Gap = Exponential{Mean: 100} // no event for the first 100 s: fire one by hand
	p := NewPops(testRate, 13, cfg)
	p.fire(0)
	l, r := silence(testRate / 10) // 100 ms
	p.Process(l, r)
	// The impulse decays: the first 1 ms carries more energy than the last 1 ms.
	early := energy(l[:testRate/1000])
	late := energy(l[len(l)-testRate/1000:])
	if !(early > 10*late) {
		t.Fatalf("pop does not decay: early energy %v, late %v", early, late)
	}
}

func TestPopsCrackleClicksCount(t *testing.T) {
	// With the decay gone after one sample, every non-zero sample is a
	// crackle click: a burst of exactly 6 (plus the event's first sample).
	cfg := PopsDefaults()
	cfg.Gap = Exponential{Mean: 100}
	cfg.DecayTime = 1e-9
	cfg.CrackleMin, cfg.CrackleMax = 6, 6
	p := NewPops(testRate, 13, cfg)
	p.fire(0)
	l, _ := silence(testRate / 10)
	r := make([]float32, len(l))
	p.Process(l, r)
	clicks := 0
	for _, v := range l {
		if v != 0 {
			clicks++
		}
	}
	if clicks < 6 || clicks > 7 {
		t.Fatalf("crackle clicks = %d, want 6 (or 7 with the first sample)", clicks)
	}
}

func TestWeibullShapeChangesStrengthSpread(t *testing.T) {
	// Coefficient of variation: small shape (old, faulty gear) spreads wide,
	// large shape (cared-for gear) clusters around the scale.
	cv := func(d Distribution) float64 {
		rng := NewRand(42)
		var sum, sum2 float64
		const n = 20000
		for range n {
			v := d.Sample(&rng)
			sum += v
			sum2 += v * v
		}
		mean := sum / n
		return math.Sqrt(sum2/n-mean*mean) / mean
	}
	wide := cv(Weibull{Shape: 0.5, Scale: 1})
	narrow := cv(Weibull{Shape: 5, Scale: 1})
	if !(wide > 2*narrow) {
		t.Fatalf("CV shape 0.5 = %v, shape 5 = %v: spread does not change with shape", wide, narrow)
	}
}

func TestHissTapeAndVinylDiffer(t *testing.T) {
	// Vinyl adds a slow rumble: its energy below 20 Hz is clearly higher.
	lowBand := func(e Effect) float64 {
		l, r := silence(4 * testRate)
		e.Process(l, r)
		const fc = 20.0
		a := math.Exp(-2 * math.Pi * fc / testRate)
		var y, acc float64
		for _, v := range l {
			y = a*y + (1-a)*float64(v)
			acc += y * y
		}
		return acc / float64(len(l))
	}
	tape := lowBand(NewHiss(testRate, 9, HissTape, 0.1))
	vinyl := lowBand(NewHiss(testRate, 9, HissVinyl, 0.1))
	if !(vinyl > 2*tape) {
		t.Fatalf("low-band power: tape %g, vinyl %g; vinyl should be much higher", tape, vinyl)
	}
}

func TestChainRunsInOrder(t *testing.T) {
	var log []string
	c := Chain{&recorder{name: "a", log: &log}, &recorder{name: "b", log: &log}}
	l, r := silence(4)
	c.Process(l, r)
	if len(log) != 2 || log[0] != "a" || log[1] != "b" {
		t.Fatalf("chain order = %v, want [a b]", log)
	}
}

type recorder struct {
	name string
	log  *[]string
}

func (r *recorder) Process(l, rt []float32) { *r.log = append(*r.log, r.name) }
func (r *recorder) SetMute(bool)            {}
func (r *recorder) SetLevel(float32)        {}

func energy(x []float32) float64 {
	var e float64
	for _, v := range x {
		e += float64(v) * float64(v)
	}
	return e
}

func TestExponentialGapsArePoisson(t *testing.T) {
	// A Poisson process has exponential gaps: mean 1 and coefficient of
	// variation 1. A regular clock would have CV 0.
	rng := NewRand(5)
	d := Exponential{Mean: 1}
	var sum, sum2 float64
	const n = 50000
	for range n {
		v := d.Sample(&rng)
		sum += v
		sum2 += v * v
	}
	mean := sum / n
	cv := math.Sqrt(sum2/n-mean*mean) / mean
	if math.Abs(mean-1) > 0.02 || math.Abs(cv-1) > 0.02 {
		t.Fatalf("gaps mean %v CV %v, want 1 and 1", mean, cv)
	}
}
