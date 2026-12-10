package noise

import "math"

// HissKind selects the character of the hiss.
type HissKind uint8

const (
	// HissTape is steady hiss low-passed at about 4 kHz.
	HissTape HissKind = iota
	// HissVinyl is the tape hiss plus a slow rumble below about 20 Hz.
	HissVinyl
)

const (
	hissCutoffHz = 4000
	rumbleCutoff = 20
	rumbleShare  = 0.5 // rumble RMS relative to the hiss RMS
	whiteRMS     = 18918.0
	maxHissGain  = 32000 // keeps lp*gain inside 32 bits
)

// Hiss is a continuous noise bed: xorshift white noise through a one-pole
// low-pass, scaled by a Q7 gain. Per channel and sample it is a generator
// step, a subtract, a multiply and shift, and a multiply and shift.
type Hiss struct {
	gate
	kind    HissKind
	rng     Rand
	sr      float64
	a       int32 // tape low-pass coefficient, Q14
	rumA    int32 // rumble low-pass coefficient, Q14, on a Q8 state
	gain    int32 // out = (lp * gain) >> 7
	rumGain int32 // out += (rumble * rumGain) >> 7
	lp      [2]int32
	rum     [2]int32 // Q8
}

// NewHiss returns a hiss at sampleRate Hz with RMS rms (a share of full scale).
func NewHiss(sampleRate float64, seed uint32, kind HissKind, rms float64) *Hiss {
	h := &Hiss{gate: newGate(), kind: kind, rng: NewRand(seed), sr: sampleRate}
	h.a = coeffQ14(hissCutoffHz, sampleRate)
	h.rumA = coeffQ14(rumbleCutoff, sampleRate)
	h.SetLevel(rms)
	return h
}

// coeffQ14 is the one-pole coefficient 1-exp(-2 pi f / fs) in Q14.
func coeffQ14(f, fs float64) int32 {
	return int32(math.Round((1 - math.Exp(-2*math.Pi*f/fs)) * (1 << 14)))
}

// SetLevel sets the RMS of the hiss, as a share of full scale. The gains come
// from the one-pole's variance, at a setting change, not per sample.
func (h *Hiss) SetLevel(rms float64) {
	target := rms * FullScale
	rmsLP := func(a float64) float64 { return whiteRMS * math.Sqrt(a/(2-a)) }
	a := float64(h.a) / (1 << 14)
	h.gain = int32(math.Min(target*128/rmsLP(a), maxHissGain))
	ar := float64(h.rumA) / (1 << 14)
	h.rumGain = int32(math.Min(rumbleShare*target*128/rmsLP(ar), maxHissGain))
}

// Kind returns the hiss character.
func (h *Hiss) Kind() HissKind { return h.kind }

// Process implements Effect.
func (h *Hiss) Process(l, r []int32) {
	if h.mute {
		return
	}
	n := min(len(l), len(r))
	a, g := h.a, h.gain
	lpL, lpR := h.lp[0], h.lp[1]
	if h.kind == HissTape {
		for i := range n {
			lpL += ((h.rng.White() - lpL) * a) >> 14
			lpR += ((h.rng.White() - lpR) * a) >> 14
			l[i] = AddSat(l[i], h.limit((lpL*g)>>7))
			r[i] = AddSat(r[i], h.limit((lpR*g)>>7))
		}
		h.lp[0], h.lp[1] = lpL, lpR
		return
	}
	ra, rg := h.rumA, h.rumGain
	rumL, rumR := h.rum[0], h.rum[1]
	for i := range n {
		lpL += ((h.rng.White() - lpL) * a) >> 14
		lpR += ((h.rng.White() - lpR) * a) >> 14
		rumL += (((h.rng.White() << 8) - rumL) * ra) >> 14
		rumR += (((h.rng.White() << 8) - rumR) * ra) >> 14
		l[i] = AddSat(l[i], h.limit((lpL*g)>>7+((rumL>>8)*rg)>>7))
		r[i] = AddSat(r[i], h.limit((lpR*g)>>7+((rumR>>8)*rg)>>7))
	}
	h.lp[0], h.lp[1] = lpL, lpR
	h.rum[0], h.rum[1] = rumL, rumR
}
