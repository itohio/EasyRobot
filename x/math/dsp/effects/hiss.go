package effects

import "math"

// HissKind selects the character of the hiss.
type HissKind uint8

const (
	// HissTape is steady hiss, low-passed at about 4 kHz (pinkish, tape-like).
	HissTape HissKind = iota
	// HissVinyl is the tape hiss plus a slow rumble below about 20 Hz.
	HissVinyl
)

const (
	hissCutoffHz = 4000
	rumbleCutoff = 20
	rumbleShare  = 0.5 // rumble amplitude relative to the hiss
)

// Hiss is a continuous noise bed. Its amplitude is the RMS of the hiss, in
// the block's units; the level cap (SetLevel) limits the peak.
type Hiss struct {
	gate
	kind                 HissKind
	amp                  float32
	tapeA, rumbleA       float32 // one-pole coefficients
	tapeNorm, rumbleNorm float32 // gains that give unit RMS
	rng                  Rand
	tape, rumble         [2]float32
}

// NewHiss returns a hiss at sampleRate Hz with RMS amp.
func NewHiss(sampleRate float64, seed uint64, kind HissKind, amp float32) *Hiss {
	tapeA := float32(math.Exp(-2 * math.Pi * hissCutoffHz / sampleRate))
	rumbleA := float32(math.Exp(-2 * math.Pi * rumbleCutoff / sampleRate))
	return &Hiss{
		gate:       gate{max: 1},
		kind:       kind,
		amp:        amp,
		tapeA:      tapeA,
		rumbleA:    rumbleA,
		tapeNorm:   normFor(tapeA),
		rumbleNorm: normFor(rumbleA),
		rng:        NewRand(seed),
	}
}

// normFor gives the gain that brings a one-pole low-pass of uniform noise
// (variance 1/3) to unit variance.
func normFor(a float32) float32 {
	return float32(math.Sqrt(3 * float64(1+a) / float64(1-a)))
}

// Process implements Effect.
func (h *Hiss) Process(l, r []float32) {
	if h.mute {
		return
	}
	for i := range min(len(l), len(r)) {
		l[i] += h.limit(h.sample(0))
		r[i] += h.limit(h.sample(1))
	}
}

// sample returns one sample of channel ch.
func (h *Hiss) sample(ch int) float32 {
	w := float32(h.rng.Float64()*2 - 1)
	h.tape[ch] = h.tape[ch]*h.tapeA + w*(1-h.tapeA)
	y := h.tape[ch] * h.tapeNorm
	if h.kind == HissVinyl {
		v := float32(h.rng.Float64()*2 - 1)
		h.rumble[ch] = h.rumble[ch]*h.rumbleA + v*(1-h.rumbleA)
		y += rumbleShare * h.rumble[ch] * h.rumbleNorm
	}
	return y * h.amp
}
