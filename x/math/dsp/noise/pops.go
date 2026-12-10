package noise

// popHead is one channel's read position in a pop of the bank.
type popHead struct {
	pos  uint32 // Q16 index into the bank
	wait int32  // samples before it starts (the stereo time offset)
	gain int32  // Q15
}

// Pops plays pops from the precomputed bank: a step through a resonant filter
// whose frequency falls. An event picks a variant, scales it by its Weibull
// severity, reads it at a slightly varied rate (a pitch change) with linear
// interpolation, and offsets the two channels by a small gain and time.
type Pops struct {
	gate
	events
	bank *[popLen + 1]int16
	step uint32
	head [2]popHead
	live bool
}

// popBaseStep is the phase step that plays the bank (stored at popRate) at
// GenRate, in Q16; the pitch variation is within a tenth of it.
const popBaseStep = popRate * 65536 / GenRate

// NewPops returns the pops effect at sampleRate Hz: rate events per second,
// Weibull care and scale (a share of full scale).
func NewPops(sampleRate float64, seed uint32, rate, care, scale float64) *Pops {
	p := &Pops{gate: newGate()}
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

func (p *Pops) start() {
	g := p.severity()
	p.note(g)
	p.bank = &popBank[p.rng.Next()>>8%popVariants]
	p.step = uint32(int32(popBaseStep) + (p.rng.White()*(popBaseStep/10))>>15)
	gl, gr, wl, wr := p.spread(g)
	p.head = [2]popHead{{gain: gl, wait: wl}, {gain: gr, wait: wr}}
	p.live = true
	p.until = p.gap()
}

// next returns the next sample of one channel's read of the pop.
func (p *Pops) next(h *popHead) int32 {
	if h.wait > 0 {
		h.wait--
		return 0
	}
	i := h.pos >> 16
	if i >= popLen {
		return 0
	}
	a, b := int32(p.bank[i]), int32(p.bank[i+1])
	v := a + (b-a)*int32((h.pos>>4)&0xFFF)>>12
	h.pos += p.step
	return v * h.gain >> 7
}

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
		if p.live {
			l[i] = AddSat(l[i], p.limit(p.next(&p.head[0])))
			r[i] = AddSat(r[i], p.limit(p.next(&p.head[1])))
			if p.head[0].pos>>16 >= popLen && p.head[1].pos>>16 >= popLen {
				p.live = false
			}
		}
	}
	p.pos += uint64(n)
}

// sign applies a random polarity bit (its low bit) to a gain.
func sign(g int32, bit uint32) int32 {
	if bit&1 == 0 {
		return -g
	}
	return g
}
