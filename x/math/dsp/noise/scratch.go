package noise

const (
	// scratchSlots is the most scratches sounding at once: the most a side holds (5), so the pool never runs dry on a normal side.
	scratchSlots = 5
	// scratchStep is the unvaried phase step: the bank is stored at the link rate.
	scratchStep   = 65536 << genShift
	scratchDrift  = 96 >> genShift // a scratch's fixed drift per revolution, up to +-96 samples (2 ms)
	scratchJitter = 8 >> genShift  // per-hit jitter, +-8 samples
)

// MaxScratches is the most scratches a record side can hold, the top of the Scratches control.
const MaxScratches = scratchSlots

// scratchCountCum is the cumulative weight of a side's scratch count, out of 1000: 1 scratch 80 %, 2 17 %, 3 2.5 %, 4 0.4 %, 5 0.1 %.
// The owner: "usually there is 1 or two scratches. usually one ... highly unlikely more than two." With a maximum of M the count is
// drawn from the first M weights, so a maximum of 2 gives 82 % one and 18 % two. The weights are a stated choice, not a measurement.
var scratchCountCum = [MaxScratches]uint16{800, 970, 995, 999, 1000}

// scratchDurFactor[q] is the q-th of 64 quantiles of a log-normal (sigma 0.4, median 1) in Q10: a scratch lasts the Length control times
// this, so the Length is the median and the durations spread from 0.38x to 2.6x. (Generated: exp(0.4 x normal quantile) x 1024.)
var scratchDurFactor = [quantiles]uint16{
	389, 462, 506, 540, 568, 593, 615, 636, 656, 675, 693, 710, 726, 743, 759, 774,
	790, 805, 820, 835, 850, 864, 879, 894, 909, 924, 939, 954, 969, 985, 1000, 1016,
	1032, 1048, 1065, 1082, 1099, 1117, 1135, 1154, 1173, 1193, 1213, 1234, 1256, 1279, 1303, 1328,
	1354, 1382, 1412, 1444, 1477, 1514, 1554, 1598, 1648, 1704, 1769, 1846, 1943, 2072, 2268, 2693,
}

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
	depth    int32  // Q15, the scratch's depth: the effect's scale times its decay share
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

// PlannedScratch is one scratch of the current record side: when it starts and how long it lasts in samples from the side's start, and
// its gain (Q15, 32768 for the definitive one, the first in time; each later one is the previous times the Decay).
type PlannedScratch struct {
	Start, Dur, Gain int32
}

// Scratch is the fourth effect: scratches placed per virtual record side. A side lasts Side minutes; at power-up and after each side
// a new random one begins: a random count up to the Scratches maximum (mostly 1), each starting at a random moment, lasting at least a
// minute (the Length control is the median), the first the definitive one and each later one smaller by the Decay. The stylus hits a
// scratch once per revolution for as many revolutions as it spans (hundreds, minutes at 33 1/3 rpm); each has its own drift, depth
// profile across the hits and hit sound, and sits mostly in the centre of the stereo image.
type Scratch struct {
	gate
	events
	slots  [scratchSlots]slot
	active int    // slots that are live or sounding
	births uint32 // scratches started

	// the record side (integers; the settings arrive from core 0 through Apply)
	period, invPeriod int32 // samples per revolution; 2^32 / period, so revolutions = duration x invPeriod >> 32 with no division
	maxN              int32 // the Scratches control: the most scratches a side holds
	lenMean, minDur   int32 // the median duration and the shortest, samples
	side              int32 // samples per side
	decay             int32 // Q15: each later scratch is this much of the one before
	replan            bool  // a setting changed: begin a new side at once
	resume            bool  // the effect was skipped: start the scratches still running when it plays again
	sidePos           int32 // samples into the side at the last scheduled moment
	nextAt            int32 // the side position of the next scheduled moment (a scratch start, or the side's end)
	nplan, next       int
	plan              [scratchSlots]PlannedScratch // sorted by start
	sides             uint32                       // sides begun

	profMap                 [4]uint8 // the depth profile a 2-bit draw picks (all four by default)
	depthVary               int32    // Q15, see ScratchParams
	ampJitter               int32    // Q15, see ScratchParams
	maxHit, maxProf, maxDur uint16   // the largest table indexes read, for the health counters
}

// NewScratch returns the scratch effect at sampleRate Hz with the defaults of NewScratchParams (2 scratches a side, 3 minutes, 22
// minute sides) at the Weibull-free depth scale (a share of full scale) and rpm. A running effect takes its settings from Apply.
func NewScratch(sampleRate float64, seed uint32, scale float64, rpm RPM) *Scratch {
	s := &Scratch{gate: newGate(), profMap: [4]uint8{0, 1, 2, 3}}
	s.events.init(seed)
	s.Apply(NewScratchParams(sampleRate, 2, 3, 22, 6, scale, 0.3, rpm, 0, 0))
	return s
}

// SetWidth sets the stereo width, 0 (mono) to 1.
func (s *Scratch) SetWidth(w float64) { s.setWidth(w) }

// Active returns how many slots are in use.
func (s *Scratch) Active() int { return s.active }

// Births returns how many scratches have been started.
func (s *Scratch) Births() uint32 { return s.births }

// Sides returns how many record sides have begun (the first at power-up).
func (s *Scratch) Sides() uint32 { return s.sides }

// Plan returns the current side's scratches, sorted by start, and how many there are.
func (s *Scratch) Plan() (plan [MaxScratches]PlannedScratch, n int) { return s.plan, s.nplan }

// BeginSide starts a record side now with the given scratches instead of a random plan (at most MaxScratches, sorted by start; each
// Start and Dur in samples from now, inside the side). It is for tests and demonstrations; the running effect plans its own sides.
func (s *Scratch) BeginSide(plan []PlannedScratch) {
	s.replan = false
	s.sides++
	s.sidePos, s.next = 0, 0
	s.nplan = copy(s.plan[:], plan)
	s.nextAt = s.side
	if s.nplan > 0 {
		s.nextAt = s.plan[0].Start
	}
	s.until = max(s.nextAt, 1)
}

// draw returns a number in [0, n) from one random word, without a division.
func (s *Scratch) draw(n int32) int32 {
	return int32(uint64(s.rng.Next()) * uint64(max(n, 1)) >> 32)
}

// startSide begins a new random record side: it draws the count, then each scratch's duration and start (a start that lands in an
// earlier scratch is drawn again, up to three times, so overlaps are rare), and sorts them by start.
func (s *Scratch) startSide() {
	s.replan = false
	s.sides++
	s.sidePos, s.next, s.nplan = 0, 0, 0
	s.nextAt = s.side
	if s.maxN <= 0 {
		return
	}
	m := min(int(s.maxN), MaxScratches)
	u := int32(s.rng.Next()>>22) * int32(scratchCountCum[m-1]) >> 10 // 0 to the cumulative weight of M
	n := 1
	for n < m && u >= int32(scratchCountCum[n-1]) {
		n++
	}
	room := max(s.side-s.minDur, 0) // the latest a scratch can start and still last the minimum
	for j := 0; j < n; j++ {
		q := s.rng.Next() >> 26
		s.maxDur = max(s.maxDur, uint16(q))
		dur := int32(min(max(int64(s.lenMean)*int64(scratchDurFactor[q])>>10, int64(s.minDur)), int64(s.side)))
		var start int32
		for try := 0; try < 4; try++ {
			start = s.draw(room + 1)
			clash := false
			for i := 0; i < s.nplan; i++ {
				if start < s.plan[i].Start+s.plan[i].Dur && start+dur > s.plan[i].Start {
					clash = true
				}
			}
			if !clash {
				break
			}
		}
		dur = min(dur, s.side-start) // the side ends the scratch
		i := s.nplan
		for i > 0 && s.plan[i-1].Start > start { // insertion, sorted by start
			s.plan[i] = s.plan[i-1]
			i--
		}
		s.plan[i] = PlannedScratch{Start: start, Dur: dur}
		s.nplan++
	}
	g := int32(Q15One)
	for i := 0; i < s.nplan; i++ { // the first in time is the definitive one
		s.plan[i].Gain = g
		g = g * s.decay >> 15
	}
	s.nextAt = s.plan[0].Start
}

// schedule runs when a planned moment arrives: it starts the next scratch, or the next side when this one has ended, and returns the
// samples to the moment after.
func (s *Scratch) schedule(start bool) int32 {
	if s.replan || s.sides == 0 || s.sidePos >= s.side && s.nextAt >= s.side {
		s.startSide()
	} else {
		s.sidePos = s.nextAt
		if s.next < s.nplan {
			if start {
				s.born(s.plan[s.next])
			}
			s.next++
		}
		if s.next < s.nplan {
			s.nextAt = s.plan[s.next].Start
		} else {
			s.nextAt = s.side
		}
	}
	return max(s.nextAt-s.sidePos, 1)
}

// SidePos returns how many samples into the current record side the effect is.
func (s *Scratch) SidePos() int32 { return s.nextAt - s.until }

// Skip lets the record keep turning for n samples without playing: the side clock and the plan advance (a new side begins when one
// ends) and nothing is heard, so unmuting, or turning the level up from zero, lands in the middle of the side like a real record. It
// is a counter add per planned moment, no audio work; whoever skips Process (the mixer at gain 0, a mute) must call it. Scratches
// sounding are dropped and the ones still running when the effect runs again are started from where they have got to.
func (s *Scratch) Skip(n int) {
	s.pos += uint64(n)
	if s.active > 0 {
		for k := range s.slots {
			s.slots[k].live, s.slots[k].play = false, false
		}
		s.active = 0
	}
	s.resume = true
	for n > 0 {
		if int(s.until) > n {
			s.until -= int32(n)
			return
		}
		n -= int(s.until)
		s.until = s.schedule(false)
	}
}

// resumeRunning starts, from where they have got to, the scratches of the side that began before now and have not ended.
func (s *Scratch) resumeRunning() {
	now := s.SidePos()
	for i := 0; i < s.next; i++ {
		if rest := s.plan[i].Start + s.plan[i].Dur - now; rest > 0 {
			s.born(PlannedScratch{Dur: rest, Gain: s.plan[i].Gain})
		}
	}
}

// born starts planned scratch p in a free slot, if there is one.
func (s *Scratch) born(p PlannedScratch) {
	for k := range s.slots {
		sl := &s.slots[k]
		if sl.live || sl.play {
			continue
		}
		q := s.rng.Next()
		sl.left = max(int32(uint64(p.Dur)*uint64(s.invPeriod)>>32), 1) // one hit per revolution
		sl.k = 0
		sl.prof = s.profMap[q>>8&3]
		sl.profStep = uint32((profilePts - 1) << 16 / max(sl.left-1, 1))
		sl.bank = &scratchBank[q>>12&7]
		sl.step = uint32(int32(scratchStep) + (s.rng.White()*(scratchStep/20))>>15)
		sl.drift = s.rng.White() * scratchDrift >> 15
		sl.depth = s.scale * p.Gain >> 15
		sl.depth += sl.depth * (s.rng.White() * s.ampJitter >> 15) >> 15 // each scratch's own amplitude, +-ampJitter
		if s.depthVary > 0 {                                             // a random cut of each scratch's depth, so the depth spreads wider
			sl.depth -= sl.depth * (int32(s.rng.Next()>>17) * s.depthVary >> 15) >> 15
		}
		sl.width = s.width
		sl.count = int32(uint64(s.rng.Next()) * uint64(s.period) >> 32) // the needle first meets it at a random angle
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
// (limit profilePts) and the duration table (limit quantiles). An index at or over its limit would be an out-of-range read.
func (s *Scratch) MaxIndex() (hit, profile, length uint16) { return s.maxHit, s.maxProf, s.maxDur }

// Process implements Effect.
func (s *Scratch) Process(l, r []int32) {
	n := min(len(l), len(r))
	if s.mute {
		s.Skip(n)
		return
	}
	if s.resume {
		s.resume = false
		s.resumeRunning()
	}
	for i := range n {
		s.until--
		if s.until <= 0 {
			s.until = s.schedule(true)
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
