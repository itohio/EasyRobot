package noise

const (
	// A tick carries noise at 0.2 to 0.5 of the click (Q15), drawn per tick.
	dustNoiseMin  = 6554
	dustNoiseSpan = 9830
)

// Dust plays small, short clicks from a small bank, much quieter than the pops. A click is broadband, not a ring: a one-sample spike
// and a white noise burst that decays in under half a millisecond (dustBank), all at the bank's own rate. Each click has more xorshift
// noise mixed in under a decaying envelope. Idle, it is
// a countdown and a compare per sample; during a click, per sample: one table
// read, a noise multiply and an envelope multiply, and one gain
// multiply per channel (the second is the stereo width: 2 operations).
type Dust struct {
	gate
	events
	bank   *[dustLen + 1]int16
	ph     uint32 // read position in the click, Q16
	step   uint32 // read rate, Q16: 65536 is the bank's own pitch
	live   bool
	gl, gr int32 // channel gains, Q15
	noise  int32 // noise amount, Q15
	nbank  *[dustLen + 1]int16
}

// NewDust returns the dust effect at sampleRate Hz. A running effect takes its settings from Apply(NewEventParams(...)).
func NewDust(sampleRate float64, seed uint32, rate, care, scale float64) *Dust {
	d := &Dust{gate: newGate()}
	d.events.init(seed)
	d.Apply(NewEventParams(sampleRate, rate, care, scale, 0))
	return d
}

// start begins a tick. There is one voice: a tick that starts while the last one still sounds (a cluster child can start a sample after
// its parent) takes over the bank, the read position and the gains, so the old tail is cut mid-waveform. That is the intended sound
// (clicks that land on each other make a sharper crackle, as on a record) and it costs no second voice's cycles.
func (d *Dust) start() {
	d.beginEvent()
	g := d.severity()
	d.note(g)
	k := d.rng.Next() >> 8 % dustVariants
	d.bank, d.nbank = &dustBank[k], &dustNoise[k]
	d.noise = dustNoiseMin + int32(d.rng.Next()>>17)*dustNoiseSpan>>15 // each tick carries its own share of noise
	gl, gr, _, _ := d.spread(g, d.width)
	s := d.rng.Next() // and its own polarity
	d.gl, d.gr = sign(gl, s), sign(gr, s)
	d.step = 65536 // every tick at the bank's own rate: a click has no pitch
	d.ph, d.live = 0, true
	d.until = d.nextGap()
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
		// the tick is read at its own rate (a pitch change, linear interpolation), the click and its noise together
		j := d.ph >> 16
		f := int32(d.ph >> 4 & 0xFFF)
		a, b := int32(d.bank[j]), int32(d.bank[j+1])
		na, nb := int32(d.nbank[j]), int32(d.nbank[j+1])
		x := a + (b-a)*f>>12 + (na+(nb-na)*f>>12)*d.noise>>15
		y := x                                       // no filter after the click: a one-pole high-pass leaves a tail of the click's area (at 500 Hz, a thud 1 ms long under the click)
		l[i] = AddSat(l[i], d.limit((y>>2)*d.gl>>5)) // |y| = |x| <= 49,150, so |y>>2| * gl <= 12,287 * 40,958 = 5.03e8, under 2^31
		r[i] = AddSat(r[i], d.limit((y>>2)*d.gr>>5))
		if d.ph += d.step; d.ph>>16 >= dustLen {
			d.live = false
		}
	}
	d.pos += uint64(n)
}
