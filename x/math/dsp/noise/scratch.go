package noise

import "math"

const (
	scratchSlots = 6
	// scratchStep is the unvaried phase step: the bank is stored at the link rate.
	scratchStep   = 65536 << genShift
	scratchDrift  = 96 >> genShift // a scratch's fixed drift per revolution, up to +-96 samples (2 ms)
	scratchJitter = 8 >> genShift  // per-hit jitter, +-8 samples
)

// RPM is the record speed.
type RPM uint8

const (
	RPM33 RPM = iota // 33 1/3
	RPM45
	RPM78
)

func (r RPM) value() float64 { return [...]float64{100.0 / 3, 45, 78}[r%3] }

// slot is one scratch: a defect on the record that the needle hits once per
// revolution, for a number of revolutions. Everything about it is drawn when
// it is born, so a hit costs a countdown and a table read.
type slot struct {
	live     bool   // still has hits to come
	left, k  int32  // hits left, hit index
	count    int32  // samples to the next hit
	drift    int32  // per revolution, samples
	depth    int32  // Q15, the scratch's depth (Weibull)
	prof     uint8  // depth profile
	profStep uint32 // Q16 step through the profile per hit
	bank     *[scratchLen + 1]int16
	step     uint32 // phase step: the hit's pitch
	width    int32
	play     bool // a hit is sounding
	pos      [2]uint32
	wait     [2]int32
	gain     [2]int32
}

// Scratch is the fourth effect: a pool of slots, each a scratch with its own
// length (a few to tens of revolutions), angle (a fixed drift in where in the
// turn it hits, plus jitter), depth profile and hit sound, mostly centred in
// the stereo image. New scratches are born by a Poisson process at the Rate
// setting, only when a slot is free.
type Scratch struct {
	gate
	events
	slots  [scratchSlots]slot
	active int   // slots that are live or sounding
	period int32 // samples per revolution
	births uint32

	lenLo, lenSpan          int32    // the window of scratchRevs a length is drawn from (the whole table by default)
	profMap                 [4]uint8 // the depth profile a 2-bit draw picks (all four by default)
	depthVary               int32    // Q15, see ScratchParams
	maxHit, maxProf, maxLen uint16   // the largest table indexes read, for the health counters
}

// NewScratch returns the scratch effect at sampleRate Hz: rate births per
// second, Weibull care and scale for its depth, at rpm.
func NewScratch(sampleRate float64, seed uint32, rate, care, scale float64, rpm RPM) *Scratch {
	s := &Scratch{gate: newGate(), lenSpan: quantiles, profMap: [4]uint8{0, 1, 2, 3}}
	s.events.init(seed)
	s.Set(sampleRate, rate, care, scale, rpm)
	return s
}

// Set changes the settings of the running effect.
func (s *Scratch) Set(sampleRate, rate, care, scale float64, rpm RPM) {
	s.setScale(scale)
	s.setCare(care)
	s.setRate(rate, sampleRate)
	s.period = int32(math.Round(sampleRate * 60 / rpm.value()))
}

// SetWidth sets the stereo width, 0 (mono) to 1.
func (s *Scratch) SetWidth(w float64) { s.setWidth(w) }

// Active returns how many slots are in use.
func (s *Scratch) Active() int { return s.active }

// Births returns how many scratches have been born (a birth at a full pool is
// not counted).
func (s *Scratch) Births() uint32 { return s.births }

// born starts a scratch in a free slot, if there is one.
func (s *Scratch) born() {
	for k := range s.slots {
		sl := &s.slots[k]
		if sl.live || sl.play {
			continue
		}
		q := s.rng.Next()
		li := s.lenLo + int32(q>>26)*s.lenSpan>>6
		s.maxLen = max(s.maxLen, uint16(li))
		sl.left = int32(scratchRevs[li])
		sl.k = 0
		sl.prof = s.profMap[q>>8&3]
		sl.profStep = uint32((profilePts - 1) << 16 / max(sl.left-1, 1))
		sl.bank = &scratchBank[q>>12&7]
		sl.step = uint32(int32(scratchStep) + (s.rng.White()*(scratchStep/20))>>15)
		sl.drift = s.rng.White() * scratchDrift >> 15
		sl.depth = s.severity()
		if s.depthVary > 0 { // a random cut of each scratch's depth, so the depth spreads wider
			sl.depth -= sl.depth * (int32(s.rng.Next()>>17) * s.depthVary >> 15) >> 15
		}
		sl.width = s.width
		sl.count = int32(s.rng.Next() % uint32(s.period)) // the needle first meets it at a random angle
		sl.live = true
		s.active++
		s.births++
		return
	}
}

// hit starts slot sl's next hit and schedules the one after.
func (s *Scratch) hit(sl *slot) {
	pi := (uint32(sl.k) * sl.profStep) >> 16
	if uint16(pi) > s.maxProf {
		s.maxProf = uint16(pi)
	}
	d := sl.depth * int32(depthProfile[sl.prof][pi]) >> 15
	d += d * (s.rng.White() * 3932 >> 15) >> 15 // +-12 % per hit
	d = min(max(d, 0), 32767)
	s.note(d)
	gl, gr, wl, wr := s.spreadAt(d, sl.width)
	sl.gain = [2]int32{gl, gr}
	sl.wait = [2]int32{wl, wr}
	sl.pos = [2]uint32{}
	sl.play = true
	sl.k++
	if sl.left--; sl.left <= 0 {
		sl.live = false
		return
	}
	jitter := int32(s.rng.Next()>>(28+genShift)) - scratchJitter
	sl.count = max(s.period+sl.drift+jitter, 1)
}

// spreadAt is spread with the slot's width.
func (s *Scratch) spreadAt(g, width int32) (gl, gr, wl, wr int32) {
	w := s.width
	s.width = width
	gl, gr, wl, wr = s.spread(g)
	s.width = w
	return
}

// read returns one channel's next sample of slot sl's hit. *mx keeps the largest bank index read (the health counter).
func (sl *slot) read(c int, mx *uint16) int32 {
	if sl.wait[c] > 0 {
		sl.wait[c]--
		return 0
	}
	i := sl.pos[c] >> 16
	if i >= scratchLen {
		return 0
	}
	if uint16(i) > *mx {
		*mx = uint16(i)
	}
	a, b := int32(sl.bank[i]), int32(sl.bank[i+1])
	v := a + (b-a)*int32((sl.pos[c]>>4)&0xFFF)>>12
	sl.pos[c] += sl.step
	return v * sl.gain[c] >> 7
}

// MaxIndex returns the largest index each table has been read at: the scratch hit bank (limit scratchLen), the depth profile
// (limit profilePts) and the revolutions table (limit quantiles). An index at or over its limit would be an out-of-range read.
func (s *Scratch) MaxIndex() (hit, profile, length uint16) { return s.maxHit, s.maxProf, s.maxLen }

// Process implements Effect.
func (s *Scratch) Process(l, r []int32) {
	n := min(len(l), len(r))
	if s.mute {
		s.pos += uint64(n)
		return
	}
	for i := range n {
		s.until--
		if s.until <= 0 {
			s.beginEvent()
			s.born()
			s.until = s.nextGap()
		}
		if s.active == 0 {
			continue
		}
		var sl, sr int32 // the slots add before the cap, so the cap limits what the scratch adds, not each slot (as the pops do)
		for k := range s.slots {
			c := &s.slots[k]
			if !c.live && !c.play {
				continue
			}
			if c.live {
				if c.count--; c.count <= 0 && !c.play {
					s.hit(c)
				}
			}
			if c.play {
				sl += c.read(0, &s.maxHit)
				sr += c.read(1, &s.maxHit)
				if c.pos[0]>>16 >= scratchLen && c.pos[1]>>16 >= scratchLen {
					c.play = false
					if !c.live {
						s.active--
					}
				}
			}
		}
		if sl != 0 || sr != 0 {
			l[i] = AddSat(l[i], s.limit(sl))
			r[i] = AddSat(r[i], s.limit(sr))
		}
	}
	s.pos += uint64(n)
}
