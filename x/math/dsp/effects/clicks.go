package effects

import "math"

// ClickConfig describes a stream of clicks: when they come, how strong they
// are, and how each one decays and crackles. Times are in seconds.
type ClickConfig struct {
	// Gap is the time between events on one channel (a Poisson process when
	// Exponential).
	Gap Distribution
	// Strength is the peak amplitude of an event, before the level cap.
	Strength Distribution
	// DecayTime is the time for an event to fall to 1/e. Zero or less gives
	// a single-sample click.
	DecayTime float64
	// CrackleMin and CrackleMax bound the number of crackle clicks that
	// follow an event; the count is drawn uniformly in between.
	CrackleMin, CrackleMax int
	// CrackleGap is the time between crackle clicks in one burst.
	CrackleGap Distribution
}

// DustDefaults: frequent, small, short clicks (about 25 a second per channel).
func DustDefaults() ClickConfig {
	return ClickConfig{
		Gap:       Exponential{Mean: 1.0 / 25},
		Strength:  Weibull{Shape: 2, Scale: 0.2},
		DecayTime: 0.0003,
	}
}

// PopsDefaults: rare, larger pops (about one every 5 s per channel), each
// followed by a burst of 4 to 12 crackle clicks within a few tens of
// milliseconds.
func PopsDefaults() ClickConfig {
	return ClickConfig{
		Gap:        Exponential{Mean: 1.0 / 0.2},
		Strength:   Weibull{Shape: 1.5, Scale: 0.5},
		DecayTime:  0.004,
		CrackleMin: 4,
		CrackleMax: 12,
		CrackleGap: Exponential{Mean: 0.0015},
	}
}

// crackleLevel is the crackle clicks' amplitude as a share of the event.
const crackleLevel = 0.4

// Clicks is an effect of separate events per channel: dust, pops, or any
// stream described by a ClickConfig.
type Clicks struct {
	gate
	cfg    ClickConfig
	sr     float64
	decay  float32
	rng    Rand
	ch     [2]clickChannel
	events uint64

	// For the UI: the frame count processed so far (muted frames count), the
	// frame of the latest event, and a fixed ring of recent strengths.
	pos      uint64
	lastAt   uint64
	recent   [recentEvents]float32
	recorded uint64 // events written into recent; the newest is recent[(recorded-1)%recentEvents]
}

// recentEvents is how many event strengths Recent keeps.
const recentEvents = 16

type clickChannel struct {
	untilEvent   int     // samples to the next event
	tail         float32 // what is left of the current event
	crackleLeft  int     // crackle clicks still to come in this burst
	untilCrackle int     // samples to the next crackle click
	crackleAmp   float32
}

// NewClicks returns a click effect at sampleRate Hz, with a random seed.
func NewClicks(sampleRate float64, seed uint64, cfg ClickConfig) *Clicks {
	c := &Clicks{
		gate: gate{max: 1},
		cfg:  cfg,
		sr:   sampleRate,
		rng:  NewRand(seed),
	}
	if cfg.DecayTime > 0 {
		c.decay = float32(math.Exp(-1 / (cfg.DecayTime * sampleRate)))
	}
	for i := range c.ch {
		c.ch[i].untilEvent = c.samples(cfg.Gap)
	}
	return c
}

// NewDust returns the dust effect: clicks with DustDefaults-style shaping.
func NewDust(sampleRate float64, seed uint64, cfg ClickConfig) *Clicks {
	return NewClicks(sampleRate, seed, cfg)
}

// NewPops returns the pops-and-crackles effect.
func NewPops(sampleRate float64, seed uint64, cfg ClickConfig) *Clicks {
	return NewClicks(sampleRate, seed, cfg)
}

// Events returns how many events have started, on both channels.
func (c *Clicks) Events() uint64 { return c.events }

// Position returns how many frames the effect has been run for, muted ones
// included: the clock of LastEvent.
func (c *Clicks) Position() uint64 { return c.pos }

// LastEvent returns the frame at which the latest event started, on either
// channel. ok is false until an event has started.
func (c *Clicks) LastEvent() (frame uint64, ok bool) {
	return c.lastAt, c.events > 0
}

// Recent copies the strengths of the latest events into dst, oldest first,
// and returns how many it wrote: at most recentEvents, and at most len(dst).
// A strength is an event's peak before the level cap.
func (c *Clicks) Recent(dst []float32) int {
	n := min(c.recorded, recentEvents, uint64(len(dst)))
	first := c.recorded - n
	for k := range int(n) {
		dst[k] = c.recent[(first+uint64(k))%recentEvents]
	}
	return int(n)
}

// Process implements Effect. Its frames advance the clock even when muted.
func (c *Clicks) Process(l, r []float32) {
	n := min(len(l), len(r))
	if c.mute {
		c.pos += uint64(n)
		return
	}
	for i := range n {
		at := c.pos + uint64(i)
		l[i] += c.limit(c.next(&c.ch[0], at))
		r[i] += c.limit(c.next(&c.ch[1], at))
	}
	c.pos += uint64(n)
}

// next returns one channel's sample of clicks; at is the frame it is in.
func (c *Clicks) next(s *clickChannel, at uint64) float32 {
	s.untilEvent--
	if s.untilEvent <= 0 {
		c.startEvent(s, at)
	}
	y := s.tail
	s.tail *= c.decay
	if s.tail < 1e-7 && s.tail > -1e-7 {
		s.tail = 0
	}
	if s.crackleLeft > 0 {
		s.untilCrackle--
		if s.untilCrackle <= 0 {
			if c.rng.Uint64()&1 == 0 {
				y += s.crackleAmp
			} else {
				y -= s.crackleAmp
			}
			s.crackleLeft--
			s.untilCrackle = c.samples(c.cfg.CrackleGap)
		}
	}
	return y
}

// startEvent starts an event on one channel: its strength, its crackle burst,
// and the time to the next one.
func (c *Clicks) startEvent(s *clickChannel, at uint64) {
	c.events++
	c.lastAt = at
	s.tail = float32(c.cfg.Strength.Sample(&c.rng))
	c.recent[c.recorded%recentEvents] = s.tail
	c.recorded++
	s.crackleAmp = crackleLevel * s.tail
	s.crackleLeft = c.cfg.CrackleMin
	if c.cfg.CrackleMax > c.cfg.CrackleMin {
		span := uint64(c.cfg.CrackleMax - c.cfg.CrackleMin + 1)
		s.crackleLeft += int(c.rng.Uint64() % span)
	}
	s.untilCrackle = c.samples(c.cfg.CrackleGap)
	s.untilEvent = c.samples(c.cfg.Gap)
}

// samples turns a time distribution into at least one sample.
func (c *Clicks) samples(d Distribution) int {
	if d == nil {
		return 1 << 30 // never
	}
	n := d.Sample(&c.rng)*c.sr + 0.5
	switch {
	case n < 1:
		return 1
	case n > 1<<30:
		return 1 << 30
	}
	return int(n)
}

// fire starts an event on channel ch now. It is for tests.
func (c *Clicks) fire(ch int) { c.startEvent(&c.ch[ch], c.pos) }
