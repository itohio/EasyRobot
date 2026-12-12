package noise

// The scratch of the pedal image E4 (accepted by the owner, kept): a REAL recorded scratch played back, beside Scratch (the synthetic one).
// A defect on the record is hit once a revolution (the period is the rpm's). A scratch is one variant of the bank (bank_scratch_data.go: eight real
// events from CC0 recordings of a vinyl record, lightest to deepest) chosen when the scratch is born and played back EACH revolution as it was
// recorded: the real chains repeat their shape turn to turn (corr 0.90-0.99). Between turns only the level moves (0 to -1 dB in 0.5 dB steps) and
// the hit time (+-0.3 ms). Integer only, no heap: a sample copy with a 2x2 gain matrix (the recorded channels, the width and the scratch's balance
// in one) and a clamp.
//
// Controls (a ScratchParams, as Scratch takes): Scale is the depth; Count the scratches (0 to 4); Revs how many revolutions one lasts (1 to
// MaxBankRevs); Period the revolution in samples; Decay the share of the last revolutions that fades linearly to zero; Width 0 to 1 is the recording's
// own stereo kept 2 x the share up to 0.5 and above (0 is its mono sum), and the scratch's balance spread by the same share; Vary 0 to 1 decides which
// variants a new scratch may take: at 0 only the two middle ones (a low tick or thud), at 1 any from the hairline tick to the deep thump.

const (
	// MaxBankRevs is the most revolutions a bank scratch lasts: the top of the pedal's Length control.
	MaxBankRevs = 256

	bankSlots = 4
	// the level calibration, Q10: a typical scratch peak of -36 dBFS +-2 at the default Scale (median -37.0 dBFS over 120 seeds, -42.0 to -36.0).
	bankLevelK = 1400
	// the data's peak (30,000 of int16) to the port's 24-bit words, as a Q10 gain that makes a unit (1.0 = 32768) gain a peak of the Scale share
	bankPeakQ10 = 1118
	// the level wobble: rsDB steps 0..2 are 0, -0.5, -1 dB
	bankWobbleSteps = 3
	// the hit time's wobble: 0.3 ms at the port's rate
	bankJit = int32(14)

	// the ops model of the cost report (the same as the pedal's cost study counted)
	bankOpsRun    = 19 // a sounding voice-sample: the recursion 6, two gain multiplies, loads, adds and stores 10, the loop 3
	bankOpsVoice  = 40 // a voice's setup in a block (state loads and stores, the range, the expiry)
	bankOpsActive = 4  // a sample in the clamp pass over the touched range
)

// BankCost counts what the loops did, for a host cost report (a few adds a block).
type BankCost struct {
	Blocks, ActiveBlocks uint64
	VoiceRun             uint64 // voice-samples computed
	Voices               uint64 // voices run (a voice in a block)
	Clamped              uint64 // samples of the clamp pass
	Starts               uint64 // hits started
	BlockOpsMax          uint64 // the ops model of the dearest block
	BlockOps             uint64 // summed over the blocks
}

type bankSlot struct {
	live  bool
	until int32 // samples to the next hit, from the start of the block being built
	k     int32 // hits so far
	v     int32 // the variant of this scratch
	pan   int32 // -1024..1024, the balance of this scratch
	pos   int32 // frames of the sounding hit played
	left  int32 // frames of it still to play (0: silent)
	g     [4]int32
}

// BankScratch is the real-scratch effect.
type BankScratch struct {
	rng    Rand
	sl     [bankSlots]bankSlot
	Cost   BankCost
	period int32
	pmod   int32 // the warp's change of the period, in 2^-20
	revs   int32
	count  int32
	depth  int32 // Q15
	width  int32 // 0..10
	vary   int32 // 0..10
	fade   int32 // revolutions that fade, 0 for none
	capv   int32
	mute   bool
	pos    uint64 // samples the record has turned, muted ones included
}

// bankRnd is a draw from 0 to n-1.
func bankRnd(r *Rand, n int32) int32 { return int32(uint64(r.Next()) * uint64(n) >> 32) }

// NewBankScratch returns the real-scratch effect, drawing from seed. It is silent (Count 0) until Apply gives it settings; the cap is full scale.
func NewBankScratch(seed uint32) *BankScratch {
	return &BankScratch{rng: NewRand(seed), capv: FullScale - 1, period: 86484, revs: 128}
}

// SetMute mutes the scratch: the record keeps turning (Skip).
func (s *BankScratch) SetMute(m bool) { s.mute = m }

// SetPeriodMod changes the revolution time by pmod x 2^-20 (the warp's groove speed), read when the next hit is scheduled; 0 is no change at all.
func (s *BankScratch) SetPeriodMod(pmod int32) { s.pmod = pmod }

// Position is how many samples the record has turned.
func (s *BankScratch) Position() uint64 { return s.pos }

// SetCap sets the cap on what the scratch adds: neither channel passes it.
func (s *BankScratch) SetCap(v int32) { s.capv = v }

// Apply stores the controls: a changed period or Length is read when the next hit is scheduled, Count when a slot is looked at.
func (s *BankScratch) Apply(p ScratchParams) {
	s.period = max(p.Period, 1)
	s.revs = min(max(p.Revs, 1), MaxBankRevs)
	s.count = min(max(p.Count, 0), bankSlots)
	s.depth = min(max(p.Scale, 0), Q15One) * bankLevelK >> 10
	s.width = min(10, min(max(p.Width, 0), Q15One)*10*2>>15)
	vary := min(max(p.Vary, 0), Q15One) * 10 >> 15
	if vary != s.vary { // the scratches already on the record take a new variant now (their next hit), not after Length revolutions
		s.vary = vary
		for i := range s.sl {
			if s.sl[i].live {
				s.born(&s.sl[i])
			}
		}
	}
	s.fade = int32(int64(s.revs) * int64(min(max(p.Decay, 0), Q15One)) >> 15)
	for i := range s.sl {
		q := &s.sl[i]
		if int32(i) < s.count && !q.live {
			s.born(q)
			q.live = true
			q.until = int32(uint64(s.rng.Next()) * uint64(s.period) >> 32) // a random angle of the record
		}
	}
}

// born draws a new defect: a variant of the bank (the middle two at Vary 0, all eight at 10) and a balance.
func (s *BankScratch) born(q *bankSlot) {
	q.k = 0
	const mid = (rsBankVariants - 1) / 2
	lo := int32(mid) - int32(mid)*s.vary/10
	hi := int32(mid+1) + int32(rsBankVariants-2-mid)*s.vary/10
	q.v = lo + bankRnd(&s.rng, hi-lo+1)
	q.pan = bankRnd(&s.rng, 2049) - 1024
}

// hit starts one revolution's hit of q: the level, the gain matrix, the time. It returns the frame of the block the hit starts at.
func (s *BankScratch) hit(q *bankSlot, u int32) int32 {
	s.Cost.Starts++
	g := s.depth * rsDB[bankRnd(&s.rng, bankWobbleSteps)] >> 15
	if s.fade > 0 {
		if left := s.revs - q.k; left < s.fade { // the last Decay share fades linearly
			g = int32(int64(g) * int64(left) / int64(s.fade))
		}
	}
	gain := min(g*bankPeakQ10>>10, 65535)
	ww := s.width * 1024 / 10                                                  // Q10: the share of the recorded stereo kept
	b := q.pan * ww >> 10                                                      // Q10 balance
	gl := 1024 - max(b, 0)*9/10                                                // Q10 gain of the left output
	gr := 1024 + min(b, 0)*9/10                                                // Q10 gain of the right output
	kl, ks := (1024+ww)/2, (1024-ww)/2                                         // Q10: the channel itself, the other one
	gL, gR := gain*gl>>10, gain*gr>>10                                         // Q15
	q.g = [4]int32{gL * kl >> 10, gL * ks >> 10, gR * ks >> 10, gR * kl >> 10} // L from a, L from b, R from a, R from b
	q.pos, q.left = 0, rsBankLen[q.v]
	return max(u+bankRnd(&s.rng, 2*bankJit+1)-bankJit, 0)
}

// step counts the hit that has just happened and schedules the next one a revolution on.
func (s *BankScratch) step(q *bankSlot) {
	if q.k++; q.k >= s.revs {
		s.born(q) // after Length revolutions a new scratch takes over at once
	}
	q.until += s.period + int32(int64(s.period)*int64(s.pmod)>>20)
}

// play adds the sounding hit of q to l and r from frame from to the end of the block or of the hit, and returns the ops the model counts for it.
func (s *BankScratch) play(q *bankSlot, l, r []int32, from int32) uint64 {
	m := min(q.left, int32(len(l))-from)
	if m <= 0 {
		return 0
	}
	g0, g1, g2, g3, capv := q.g[0], q.g[1], q.g[2], q.g[3], s.capv
	base := int(rsBankOff[q.v]+q.pos) * 2
	d := rsBankData[base : base+int(m)*2]
	ll, rr := l[from:from+m], r[from:from+m]
	for i := range ll {
		a, b := int32(d[2*i]), int32(d[2*i+1])
		ll[i] = min(max(ll[i]+(a*g0+b*g1)>>7, -capv), capv)
		rr[i] = min(max(rr[i]+(a*g2+b*g3)>>7, -capv), capv)
	}
	q.pos += m
	q.left -= m
	s.Cost.VoiceRun += uint64(m)
	s.Cost.Voices++
	s.Cost.Clamped += uint64(m)
	return uint64(m)*(bankOpsRun+bankOpsActive) + bankOpsVoice
}

// Process adds the scratch to l and r. The next hit of a scratch is a subtraction per block, not a compare per sample.
func (s *BankScratch) Process(l, r []int32) {
	if s.mute {
		s.Skip(len(l))
		return
	}
	n := int32(len(l))
	s.pos += uint64(n)
	var ops uint64
	for i := range s.sl {
		q := &s.sl[i]
		if int32(i) >= s.count {
			q.live, q.left = false, 0
			continue
		}
		if !q.live {
			q.live = true
			s.born(q)
			q.until = int32(uint64(s.rng.Next()) * uint64(s.period) >> 32)
		}
		if q.left > 0 {
			ops += s.play(q, l, r, 0)
		}
		for q.until < n {
			ops += s.play(q, l, r, s.hit(q, max(q.until, 0)))
			s.step(q)
		}
		q.until -= n
	}
	s.Cost.Blocks++
	if ops > 0 {
		s.Cost.ActiveBlocks++
	}
	s.Cost.BlockOps += ops
	if ops > s.Cost.BlockOpsMax {
		s.Cost.BlockOpsMax = ops
	}
}

// Skip lets the record keep turning for n samples without playing: the hits stay at their angles (a subtraction per hit passed).
func (s *BankScratch) Skip(n int) {
	s.pos += uint64(n)
	for i := range s.sl {
		q := &s.sl[i]
		if int32(i) >= s.count {
			q.live, q.left = false, 0
			continue
		}
		if !q.live {
			continue
		}
		q.left = 0
		q.until -= int32(n)
		for q.until < 0 {
			s.step(q)
		}
	}
}
