package noise

import "math"

const (
	dustHPFHz   = 800
	maxDustGain = 30000 // keeps (x>>1)*gain inside 32 bits
	// A tick carries noise at 0.2 to 0.5 of the click (Q15), drawn per tick.
	dustNoiseMin  = 6554
	dustNoiseSpan = 9830
)

// Dust plays small, short clicks from a small bank of the same family as the
// pops, much quieter. Each click has xorshift noise mixed in under a decaying
// envelope, and the whole is high-passed by a one-pole near 2 kHz. Idle, it is
// a countdown and a compare per sample; during a click, per sample: one table
// read, a noise multiply and an envelope multiply, the high-pass, and one gain
// multiply per channel (the second is the stereo width: 2 operations).
type Dust struct {
	gate
	events
	bank   *[dustLen + 1]int16
	n      int32 // position in the click
	live   bool
	gl, gr int32 // channel gains, Q15
	noise  int32 // noise amount, Q15
	aHP    int32 // high-pass coefficient, Q13
	nbank  *[dustLen + 1]int16
	hp     int32
}

// NewDust returns the dust effect at sampleRate Hz.
func NewDust(sampleRate float64, seed uint32, rate, care, scale float64) *Dust {
	d := &Dust{gate: newGate()}
	d.events.init(seed)
	d.noise = dustNoiseMin + dustNoiseSpan/2
	d.aHP = int32(math.Round((1 - math.Exp(-2*math.Pi*dustHPFHz/sampleRate)) * (1 << 13)))
	d.setScale(scale)
	d.setCare(care)
	d.setRate(rate, sampleRate)
	return d
}

// Set changes the settings of the running effect.
func (d *Dust) Set(sampleRate, rate, care, scale float64) {
	d.setScale(scale)
	d.setCare(care)
	d.setRate(rate, sampleRate)
}

// SetWidth sets the stereo width, 0 (mono) to 1. Dust has no time offset, only
// the gain difference.
func (d *Dust) SetWidth(w float64) { d.setWidth(w) }

func (d *Dust) start() {
	g := d.severity()
	d.note(g)
	k := d.rng.Next() >> 8 % dustVariants
	d.bank, d.nbank = &dustBank[k], &dustNoise[k]
	d.noise = dustNoiseMin + int32(d.rng.Next()>>17)*dustNoiseSpan>>15 // each tick carries its own share of noise
	gl, gr, _, _ := d.spread(g)
	s := d.rng.Next() // and its own polarity
	d.gl, d.gr = sign(min(gl, maxDustGain), s), sign(min(gr, maxDustGain), s)
	d.n, d.live = 0, true
	d.until = d.gap()
}

// Process implements Effect.
func (d *Dust) Process(l, r []int32) {
	n := min(len(l), len(r))
	if d.mute {
		d.pos += uint64(n)
		return
	}
	for i := range n {
		d.until--
		if d.until <= 0 {
			d.start()
		}
		if !d.live {
			continue
		}
		x := int32(d.bank[d.n]) + int32(d.nbank[d.n])*d.noise>>15
		y := x - d.hp
		d.hp += (y * d.aHP) >> 13
		l[i] = AddSat(l[i], d.limit((y>>1)*d.gl>>6))
		r[i] = AddSat(r[i], d.limit((y>>1)*d.gr>>6))
		if d.n++; d.n >= dustLen {
			d.live = false
		}
	}
	d.pos += uint64(n)
}
