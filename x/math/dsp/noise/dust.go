package noise

const (
	// A tick carries noise at 0.2 to 0.5 of the click (Q15), drawn per tick.
	dustNoiseMin  = 6554
	dustNoiseSpan = 9830
)

// dustToneJitter is how much duller a tick can be than its setting, Q15: the tick's low-pass coefficient falls by up to this share (a
// uniform draw), so the ticks of one setting differ in colour, as the ticks of a record do.
const dustToneJitter = 24000

// dustToneFloor is the lowest coefficient a tick gets ((about 4 kHz)): the jitter never makes a tick duller than that, which would show as a slope.
const dustToneFloor = 14000

// dustToneComp is the gain a tick gets back for it, per unit of dullness, Q15.
const dustToneComp = 40000

// The dust brightness runs from 0 (dull: a one-pole low-pass at 5.5 kHz after the click) to DustBrightnessMax (the click as it is,
// Logic-like: by lofi-fw's an.py measure the median centroid is about 8 kHz and about half the energy is above 8 kHz), so a pedal's 0 to
// 10 TONE row maps onto it one to one. The cutoffs rise by a constant ratio (5.5 kHz to 30 kHz, and none at 10; dustToneA), a smooth
// one-pole slope: no setting rings (the median ring is under 10 dB at every setting, the bar). Each tick is also somewhat duller than the
// setting by a draw (dustToneJitter), so no two ticks sound alike. A new Dust is at DustBrightnessDefault, the bright end.
const (
	DustBrightnessMax     = 10
	DustBrightnessDefault = DustBrightnessMax
)

// dustToneA is the one-pole coefficient (Q15) of each brightness: 1 - exp(-2 pi fc / GenRate) for fc = 5500 * (30000/5500)^(b/10) Hz, and 1 (32768: no filter) at DustBrightnessMax.
var dustToneA = [DustBrightnessMax + 1]int32{16817, 18805, 20842, 22875, 24840, 26670, 28299, 29676, 30770, 31577, 32768}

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
	// the brightness: the setting, its filter coefficient (Q15) and the filter's state (0 at the start of a tick)
	brightness int
	toneA      int32 // the setting's coefficient
	tickA      int32 // this tick's: toneA, less by a draw per tick (dustToneJitter)
	tone       int32
}

// NewDust returns the dust effect at sampleRate Hz. A running effect takes its settings from Apply(NewEventParams(...)).
func NewDust(sampleRate float64, seed uint32, rate, care, scale float64) *Dust {
	d := &Dust{gate: newGate()}
	d.SetBrightness(DustBrightnessDefault)
	d.events.init(seed)
	d.Apply(NewEventParams(sampleRate, rate, care, scale, 0))
	return d
}

// SetBrightness sets how bright a tick is, 0 (dull: low-passed at 5.5 kHz) to DustBrightnessMax (the default: the click as it is,
// Logic-like, see DustBrightnessMax); values outside the range are clamped. Apply does not change it. It is one table read and two integer writes, safe
// to call between blocks; Process does one more multiply and shift a sample while a tick sounds.
func (d *Dust) SetBrightness(b int) {
	d.brightness = min(max(b, 0), DustBrightnessMax)
	d.toneA = dustToneA[d.brightness]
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
	d.step = 65536                   // every tick at the bank's own rate: a click has no pitch
	u := int32(d.rng.Next() >> 17)   // a tick is some duller than the setting: its low-pass coefficient is toneA less a share of dustToneJitter
	dull := u * dustToneJitter >> 15 // how much duller than the setting, Q15
	d.tickA = max(d.toneA*(32768-dull)>>15, min(d.toneA, dustToneFloor))
	comp := 32768 + dull*dustToneComp>>15 // a duller tick is quieter (its low-pass takes its peak): lift it, so the peaks keep the Weibull of the Care step
	d.gl, d.gr = d.gl*comp>>15, d.gr*comp>>15
	d.ph, d.live = 0, true
	d.tone = 0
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
		// the brightness: a one-pole low-pass (its tail is 0.4 ms to -40 dB at the dull end; at the bright end tickA is 1 and it is x)
		// (x - tone) is at most 98,300 in size: halved, times tickA (at most 32,768), it is under 1.6e9, under 2^31
		d.tone += ((x - d.tone) >> 1) * d.tickA >> 14
		y := d.tone
		l[i] = AddSat(l[i], d.limit((y>>2)*d.gl>>5)) // |y| <= 49,150 (the filter's output stays within its input's range), so |y>>2| * gl <= 12,287 * 77,400 (40,958 times the dullness gain, at most 1.89) = 9.5e8, under 2^31
		r[i] = AddSat(r[i], d.limit((y>>2)*d.gr>>5))
		if d.ph += d.step; d.ph>>16 >= dustLen {
			d.live = false
		}
	}
	d.pos += uint64(n)
}
