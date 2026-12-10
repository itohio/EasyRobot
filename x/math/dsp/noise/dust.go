package noise

import "math"

const (
	dustHPFHz = 500
	// A tick carries noise at 0.2 to 0.5 of the click (Q15), drawn per tick.
	dustNoiseMin  = 6554
	dustNoiseSpan = 9830
	dustPitch     = 18350 // the read-rate change of a tick: +-18350 of 65536 (+-28 %), so the 0.8-2.4 kHz bank rings at 0.58 to 3.1 kHz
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
	ph     uint32 // read position in the click, Q16
	step   uint32 // read rate, Q16: 65536 is the bank's own pitch
	live   bool
	gl, gr int32 // channel gains, Q15
	noise  int32 // noise amount, Q15
	aHP    int32 // high-pass coefficient, Q13
	nbank  *[dustLen + 1]int16
	hp     int32
	maxIdx uint16 // the largest bank index read, for the health counters (must stay under dustLen)
}

// MaxIndex returns the largest bank index a dust tick has read; the limit is dustLen (an index must stay below it).
func (d *Dust) MaxIndex() uint16 { return d.maxIdx }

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
	d.beginEvent()
	g := d.severity()
	d.note(g)
	k := d.rng.Next() >> 8 % dustVariants
	d.bank, d.nbank = &dustBank[k], &dustNoise[k]
	d.noise = dustNoiseMin + int32(d.rng.Next()>>17)*dustNoiseSpan>>15 // each tick carries its own share of noise
	gl, gr, _, _ := d.spread(g)
	s := d.rng.Next() // and its own polarity
	d.gl, d.gr = sign(gl, s), sign(gr, s)
	d.step = uint32(65536 + d.rng.White()*dustPitch>>15) // each tick's pitch: +-25 %, as the pops do with theirs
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
		if uint16(j) > d.maxIdx {
			d.maxIdx = uint16(j)
		}
		f := int32(d.ph >> 4 & 0xFFF)
		a, b := int32(d.bank[j]), int32(d.bank[j+1])
		na, nb := int32(d.nbank[j]), int32(d.nbank[j+1])
		x := a + (b-a)*f>>12 + (na+(nb-na)*f>>12)*d.noise>>15
		y := x - d.hp
		d.hp += (y * d.aHP) >> 13
		l[i] = AddSat(l[i], d.limit((y>>2)*d.gl>>5)) // |y| <= 98,300 (|x| <= 49,150 and |hp| <= max|x|), so |y>>2| * gl <= 24,575 * 40,958 = 1.01e9, under 2^31
		r[i] = AddSat(r[i], d.limit((y>>2)*d.gr>>5))
		if d.ph += d.step; d.ph>>16 >= dustLen {
			d.live = false
		}
	}
	d.pos += uint64(n)
}
