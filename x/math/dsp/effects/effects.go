// Package effects adds random noise to a stereo audio stream: hiss, dust,
// and pops with crackle. Each effect adds its signal to the block passing
// through it; the block is processed in place, one call per block, and the
// effects allocate nothing while they run.
//
// Randomness is reliability-style: how often an event comes, and how strong
// it is, are drawn from distributions the caller sets (Exponential arrivals,
// Weibull strength; the Weibull shape is the "care" of the gear: a small shape
// spreads the faults, a large one keeps them near the scale). A seed makes
// the output repeatable, on the host and on TinyGo alike.
package effects

// Effect adds its signal to a stereo block in place.
type Effect interface {
	// Process adds the effect's signal to l and r (the same length). It
	// must not overwrite what is there.
	Process(l, r []float32)
	// SetMute stops the effect from adding anything. Muting freezes its
	// random events; unmuting resumes them.
	SetMute(mute bool)
	// SetLevel caps the peak of what the effect adds, in the block's units.
	SetLevel(max float32)
}

// Chain runs effects in order over the same block.
type Chain []Effect

// Process runs every effect in the chain.
func (c Chain) Process(l, r []float32) {
	for _, e := range c {
		e.Process(l, r)
	}
}

// gate holds what every effect shares: the mute and the peak cap.
type gate struct {
	mute bool
	max  float32
}

// SetMute implements Effect.
func (g *gate) SetMute(mute bool) { g.mute = mute }

// SetLevel implements Effect. A negative max is taken as its magnitude.
func (g *gate) SetLevel(max float32) {
	if max < 0 {
		max = -max
	}
	g.max = max
}

// limit caps v to the level.
func (g *gate) limit(v float32) float32 {
	if v > g.max {
		return g.max
	}
	if v < -g.max {
		return -g.max
	}
	return v
}
