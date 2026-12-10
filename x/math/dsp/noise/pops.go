package noise

// popHead is one channel's read position in a sound of a bank.
type popHead struct {
	pos  uint32 // Q16 index into the bank
	wait int32  // samples before it starts (the stereo time offset)
	gain int32  // Q15, signed: the polarity is the sign
}

// Pops plays pops from the precomputed banks. A pop is a thump, a crack, or a mix of both. The thump is a short step through a
// low resonator (popBank: about 20 to 140 Hz falling, thumpBank: about 80 to 400 Hz); the crack is a burst of 1 to 8 samples
// through a bright, fast-dying resonator (crackBank: 2 to 9 kHz, 0.3 to 3 ms). An event draws, from tables: its Weibull severity,
// the crack share (mixTab, leaning to cracks at higher severity), the thump variant and the crack variant (the resonator and its
// decay), a pitch change of each (a slightly different read rate, linear interpolation), the polarity of each, and for each a
// slightly different gain and time in the two channels.
type Pops struct {
	gate
	events
	bank      *[popLen + 1]int16 // the thump's bank row (popBank's, or thumpBank's)
	crack     *[crackLen + 1]int16
	step      uint32
	cstep     uint32
	head      [2]popHead
	chead     [2]popHead
	live      bool
	crackLive bool
	balance   int32  // 0..PopBalanceMax
	maxThump  uint16 // the largest bank index read, for the health counters
	maxCrack  uint16
}

// popBaseStep is the phase step that plays the bank (stored at popRate) at
// GenRate, in Q16; the pitch variation is within a tenth of it.
const popBaseStep = popRate * 65536 / GenRate

// crackBaseStep plays the crack bank, stored at GenRate, as it is.
const crackBaseStep = 65536

// The pop/crack balance runs 0 (every pop a low thump) to PopBalanceMax (every pop a crack); PopBalanceMid leaves each event's crack
// share as its severity class draws it.
const (
	PopBalanceMax = 10
	PopBalanceMid = 5
	// PopBalanceDefault: cracks are part of the pops by default (PRO-2): about 90 % of the events carry a crack and, on average, a
	// little over half of an event's gain is the crack's (measured on the host: 0.42 at 3, 0.71 at 5).
	PopBalanceDefault = 4
)

// SetBalance sets the pop/crack balance, 0 to PopBalanceMax (the Crack control; default PopBalanceDefault). Rate and Care apply to cracks as to pops: an
// event is one pop with a thump, a crack or both, so the balance only shifts how its severity is shared between the two. It is one
// integer write, safe to call from another core between blocks.
func (p *Pops) SetBalance(b int) { p.balance = int32(min(max(b, 0), PopBalanceMax)) }

// NewPops returns the pops effect at sampleRate Hz: rate events per second,
// Weibull care and scale (a share of full scale).
func NewPops(sampleRate float64, seed uint32, rate, care, scale float64) *Pops {
	p := &Pops{gate: newGate(), balance: PopBalanceDefault}
	p.events.init(seed)
	p.setScale(scale)
	p.setCare(care)
	p.setRate(rate, sampleRate)
	return p
}

// Set changes the settings of the running effect.
func (p *Pops) Set(sampleRate, rate, care, scale float64) {
	p.setScale(scale)
	p.setCare(care)
	p.setRate(rate, sampleRate)
}

// SetWidth sets the stereo width, 0 (mono) to 1.
func (p *Pops) SetWidth(w float64) { p.setWidth(w) }

// sign applies a random polarity bit to a gain.
func sign(g int32, bit uint32) int32 {
	if bit&1 == 0 {
		return -g
	}
	return g
}

func (p *Pops) start() {
	p.beginEvent()
	g := p.severity()
	p.note(g)
	// The severity class is the severity as a share of the effect's own scale (a Weibull draw over 0.31, 0.63, 0.94 of it), not of full
	// scale: the crack share must not change when the pops are scaled louder or quieter (the pedal's scale is 0.4, the first design's 0.8).
	class := min(int(g*16/(5*max(p.scale, 1))), mixBuckets-1)
	crackShare := int32(mixTab[class][p.rng.Next()>>26]) // Q8, 0..256
	switch {                                             // the balance moves the share: 0 all thumps, 5 the table as it is, 10 all cracks
	case p.balance < PopBalanceMid:
		crackShare = crackShare * p.balance / PopBalanceMid
	case p.balance > PopBalanceMid:
		crackShare += (256 - crackShare) * (p.balance - PopBalanceMid) / (PopBalanceMax - PopBalanceMid)
	}
	gt, gc := g*(256-crackShare)>>8, g*crackShare>>8
	p.live, p.crackLive = false, false
	if gt > 0 {
		variants := popVariants // the 80-400 Hz thumps join the draw only once the balance leaves 0: at 0 a pop is the original low thump
		if p.balance > 0 {
			variants += thumpVariants
		}
		k := int(p.rng.Next()>>8) % variants
		if k < popVariants {
			p.bank = &popBank[k]
		} else {
			p.bank = &thumpBank[k-popVariants]
		}
		p.step = uint32(int32(popBaseStep) + (p.rng.White()*(popBaseStep/10))>>15)
		gl, gr, wl, wr := p.spread(gt)
		s := p.rng.Next()
		p.head = [2]popHead{{gain: sign(gl, s), wait: wl}, {gain: sign(gr, s), wait: wr}}
		p.live = true
	}
	if gc > 0 {
		p.crack = &crackBank[p.rng.Next()>>8%crackVariants]
		p.cstep = uint32(int32(crackBaseStep) + (p.rng.White()*(crackBaseStep/10))>>15)
		gl, gr, wl, wr := p.spread(gc)
		s := p.rng.Next()
		p.chead = [2]popHead{{gain: sign(gl, s), wait: wl}, {gain: sign(gr, s), wait: wr}}
		p.crackLive = true
	}
	p.until = p.nextGap()
}

// read returns the next sample of one channel's read of a bank row of n+1 samples, 0 once it has ended. *mx keeps the largest index
// read so far (the health counter: it must stay under n).
func read(b []int16, n uint32, h *popHead, step uint32, mx *uint16) int32 {
	if h.wait > 0 {
		h.wait--
		return 0
	}
	i := h.pos >> 16
	if i >= n {
		return 0
	}
	if uint16(i) > *mx {
		*mx = uint16(i)
	}
	a, c := int32(b[i]), int32(b[i+1])
	v := a + (c-a)*int32((h.pos>>4)&0xFFF)>>12
	h.pos += step
	return v * h.gain >> 7
}

// MaxIndex returns the largest bank index the thump and the crack have read; the limits are popLen and crackLen (an index must stay
// below them: a bank row has one more sample than its length).
func (p *Pops) MaxIndex() (thump, crack uint16) { return p.maxThump, p.maxCrack }

// Process implements Effect.
func (p *Pops) Process(l, r []int32) {
	n := min(len(l), len(r))
	if p.mute {
		p.pos += uint64(n)
		return
	}
	for i := range n {
		p.until--
		if p.until <= 0 {
			p.start()
		}
		var sl, sr int32 // the thump and the crack add before the cap, so the cap limits the pop, not each part
		if p.live {
			sl, sr = read(p.bank[:], popLen, &p.head[0], p.step, &p.maxThump), read(p.bank[:], popLen, &p.head[1], p.step, &p.maxThump)
			if p.head[0].pos>>16 >= popLen && p.head[1].pos>>16 >= popLen {
				p.live = false
			}
		}
		if p.crackLive {
			sl, sr = sl+read(p.crack[:], crackLen, &p.chead[0], p.cstep, &p.maxCrack), sr+read(p.crack[:], crackLen, &p.chead[1], p.cstep, &p.maxCrack)
			if p.chead[0].pos>>16 >= crackLen && p.chead[1].pos>>16 >= crackLen {
				p.crackLive = false
			}
		}
		if sl != 0 || sr != 0 {
			l[i] = AddSat(l[i], p.limit(sl))
			r[i] = AddSat(r[i], p.limit(sr))
		}
	}
	p.pos += uint64(n)
}
