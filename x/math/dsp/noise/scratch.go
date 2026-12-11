package noise

const (
	// scratchStep is the unvaried phase step: the bank is stored at the link rate.
	scratchStep = 65536
	// scratchPitch is the share the scratch's own pitch is drawn within (+-1/20 of the bank's rate), once, when the scratch is born.
	scratchPitch = scratchStep / 20
)

// RPM is the record speed.
type RPM uint8

const (
	RPM33 RPM = iota // 33 1/3
	RPM45
	RPM78
)

func (r RPM) value() float64 { return [...]float64{100.0 / 3, 45, 78}[r%3] }

// Scratch is the fourth effect: one defect on the record that the needle hits once per revolution, for as long as the effect is on. The
// hit is the same every revolution (the scratch's own bank, pitch, stereo placement and the depth the level sets); it first meets the
// needle at a random angle, so the first hit is less than a revolution after the effect starts (or is unmuted: Skip lets the record
// keep turning meanwhile, so the angle is where the record has got to). A change of the settings is heard at the next hit: the depth and
// width are read when it starts, the period when the next one is scheduled. A hit costs a countdown and a table read.
type Scratch struct {
	gate
	events
	period int32 // samples per revolution; events.until is the countdown to the next hit

	// the scratch, drawn when it is born (NewScratch)
	bank   *[scratchLen + 1]int16
	step   uint32 // phase step: the hit's pitch
	pan    int32  // the stereo placement, a draw of -32768 to 32767: the gains deviate by pan x width
	delay  int32  // the channel delay, a draw of 0 to 3: the wait is delay x width
	delayL bool   // the left channel waits

	play bool      // a hit is sounding
	ph   [2]uint32 // read positions in the bank, Q16
	wait [2]int32
	gain [2]int32
}

// NewScratch returns the scratch effect at sampleRate Hz with the defaults of NewScratchParams (width 0.3) at depth scale (a share of
// full scale) and rpm. It draws its scratch from seed: which of the banks, its pitch, its stereo placement and the angle it meets the
// needle at. A running effect takes its settings from Apply.
func NewScratch(sampleRate float64, seed uint32, scale float64, rpm RPM) *Scratch {
	s := &Scratch{gate: newGate()}
	s.events.init(seed)
	s.Apply(NewScratchParams(sampleRate, scale, 0.3, rpm))
	q := s.rng.Next()
	s.bank = &scratchBank[q>>12&7]
	s.step = uint32(int32(scratchStep) + (s.rng.White()*scratchPitch)>>15)
	s.pan = int32(s.rng.Next()>>16) - 32768
	s.delay = int32(s.rng.Next() >> 30)
	s.delayL = s.rng.Next()&1 == 1
	s.until = max(int32(uint64(s.rng.Next())*uint64(s.period)>>32), 1) // the needle first meets it at a random angle
	return s
}

// Skip lets the record keep turning for n samples without playing: nothing is heard and the next hit stays at its angle, so unmuting, or
// turning the level up from zero, hears the next hit within a revolution like a real record. It is a subtraction per hit passed, no audio
// work; whoever skips Process (the mixer at gain 0, a mute) must call it.
func (s *Scratch) Skip(n int) {
	s.pos += uint64(n)
	s.play = false
	for n >= int(s.until) {
		n -= int(s.until)
		s.until = s.period
	}
	s.until -= int32(n)
}

// hit starts the next hit and schedules the one after: at the depth and width as they are now.
func (s *Scratch) hit() {
	d := min(max(s.scale, 0), 32767)
	s.note(d)
	dev := ((s.pan * s.width) >> 15) >> 2 // up to +-8192 at full width, as events.spread
	gl, gr := d*(32768+dev)>>15, d*(32768-dev)>>15
	w := (s.delay * s.width) >> 15
	s.gain = [2]int32{gl, gr}
	s.wait = [2]int32{}
	if s.delayL {
		s.wait[0] = w
	} else {
		s.wait[1] = w
	}
	s.ph = [2]uint32{}
	s.play = true
	s.until = s.period
}

// read returns one channel's next sample of the hit.
func (s *Scratch) read(c int) int32 {
	if s.wait[c] > 0 {
		s.wait[c]--
		return 0
	}
	i := s.ph[c] >> 16
	if i >= scratchLen {
		return 0
	}
	a, b := int32(s.bank[i]), int32(s.bank[i+1])
	v := a + (b-a)*int32((s.ph[c]>>4)&0xFFF)>>12
	s.ph[c] += s.step
	return v * s.gain[c] >> 7
}

// Process implements Effect.
func (s *Scratch) Process(l, r []int32) {
	n := min(len(l), len(r))
	if s.mute {
		s.Skip(n)
		return
	}
	for i := range n {
		if s.until--; s.until <= 0 {
			s.hit()
		}
		if !s.play {
			continue
		}
		sl, sr := s.read(0), s.read(1)
		if s.ph[0]>>16 >= scratchLen && s.ph[1]>>16 >= scratchLen {
			s.play = false
		}
		if sl != 0 || sr != 0 {
			l[i] = AddSat(l[i], s.limit(sl))
			r[i] = AddSat(r[i], s.limit(sr))
		}
	}
	s.pos += uint64(n)
}
