package noise

import "math"

// Run-time settings for the effects, split the way a two-core pedal needs: the New...Params functions do the float work (logs,
// exponentials, rounding) and return plain integers; the Apply methods take those integers and only store them, so the core that runs
// the audio can apply a setting without calling math or allocating. Every Apply is add-only next to the Set methods, and a test
// checks that Apply(New...Params(x)) leaves an effect exactly as Set(x) does.

// EventParams are the integers behind the Rate, Care, strength and stereo Width of an effect of random events.
type EventParams struct {
	MeanQ uint32 // mean gap between events, in samples at the effect's rate
	Care  int32  // Weibull table row, 0 to careSteps-1
	Scale int32  // Weibull scale, Q15 (a share of full scale)
	Width int32  // stereo width, Q15, 0 (mono) to Q15One
	// Clustering (cluster.go): the Cluster step and the window the children spread over, in samples. MeanQ above is already the
	// PARENTS' mean gap; WithCluster sets all three.
	Cluster int32
	Win     int32
}

// NewEventParams converts rate (events per second, at least 0.01), care (the Weibull shape, 0.5 to 5), scale (0 to 1, a share of
// full scale) and width (0 to 1) at sampleRate Hz, with the same limits as the Set methods.
func NewEventParams(sampleRate, rate, care, scale, width float64) EventParams {
	rate = math.Max(rate, 0.01)
	c := int((care-0.5)/0.1 + 0.5)
	return EventParams{
		MeanQ: uint32(math.Min(sampleRate/rate, maxMeanQ)),
		Care:  int32(min(max(c, 0), careSteps-1)),
		Scale: int32(math.Min(math.Max(scale, 0), 1) * Q15One),
		Width: int32(math.Min(math.Max(width, 0), 1) * Q15One),
	}
}

// WithCluster returns p for clustered onsets (cluster.go): Cluster step level (0 to ClusterMax; 0 is plain Poisson), children spread
// over windowSec seconds after their parent. The parents' mean gap is made (1 + mean children) times longer, so the mean event rate
// is the one NewEventParams was given. Core 0 (floating point).
func (p EventParams) WithCluster(sampleRate float64, level int, windowSec float64) EventParams {
	level = min(max(level, 0), ClusterMax)
	p.Cluster = int32(level)
	p.Win = int32(math.Min(math.Max(windowSec, 0)*sampleRate, 1<<30))
	p.MeanQ = uint32(math.Min(float64(p.MeanQ)*(1+ClusterMeanKids(level)), maxMeanQ))
	return p
}

// Limits on what a parameter block may say, so a corrupt word cannot flood the effect with an event a sample or make the gap absurd: the
// mean gap between parents is 100 samples (480 /s) to 2^26 (23 minutes at 48 kHz; the slowest Rate of 0.01 /s with Cluster 10, whose
// parents are 7 times rarer, is 33.6 million), and a cluster window is at most 2^20 samples (22 s). The gap multiply is 64-bit:
// 2^26 x 6388 (expTab's largest) = 4.3e11 does not fit 32 bits.
const (
	minMeanQ = 100
	maxMeanQ = 1 << 26
	maxWin   = 1 << 20
)

// apply stores p. A changed rate draws the first gap again, as setRate does; the other fields leave the running gap alone.
func (e *events) apply(p EventParams) {
	if m := min(max(p.MeanQ, minMeanQ), maxMeanQ); m != e.meanQ {
		e.meanQ = m
		e.until = e.gap()
	}
	e.care = int(min(max(p.Care, 0), careSteps-1))
	e.scale = min(max(p.Scale, 0), Q15One)
	e.width = min(max(p.Width, 0), Q15One)
	e.cluster = int(min(max(p.Cluster, 0), ClusterMax))
	e.clWin = min(max(p.Win, 0), maxWin)
}

// Apply stores p. It calls no math and allocates nothing.
func (p *Pops) Apply(e EventParams) { p.events.apply(e) }

// Apply stores p. It calls no math and allocates nothing.
func (d *Dust) Apply(e EventParams) { d.events.apply(e) }

// The scratch's length is drawn from scratchRevs by a 6-bit quantile; ScratchParams narrows or moves the window of the table it
// draws from, so a scratch is always random and the setting only shapes its distribution. A span under MinLenSpan is raised to it:
// the length never becomes one fixed number.
const (
	MinLenSpan = 8
	MaxLenSpan = quantiles
)

// ScratchParams are the integers behind a scratch's own settings, next to its EventParams.
type ScratchParams struct {
	Events    EventParams
	Period    int32    // samples per revolution
	LenLo     int32    // first scratchRevs index the length is drawn from
	LenSpan   int32    // how many indices from LenLo, MinLenSpan to MaxLenSpan
	ProfMap   [4]uint8 // the profile a draw of 0 to 3 picks: {0,1,2,3} is random over all four
	DepthVary int32    // Q15: each scratch's depth is cut by up to this share, at random, on top of its Weibull draw
}

// NewScratchParams converts rate, care, scale, width, rpm and the length window. lenCentre (0 to 1) places the window on the
// log-spaced table of 2 to 40 revolutions, lenSpread (0 to 1) widens it from MinLenSpan to the whole table; profiles is a mask
// of the allowed depth profiles (bit k for profile k; 0 or an empty mask means all four); depthVary is 0 to 1.
func NewScratchParams(sampleRate, rate, care, scale, width float64, rpm RPM, lenCentre, lenSpread float64, profiles uint8, depthVary float64) ScratchParams {
	span := int32(math.Round(MinLenSpan + (MaxLenSpan-MinLenSpan)*math.Min(math.Max(lenSpread, 0), 1)))
	lo := int32(math.Round(math.Min(math.Max(lenCentre, 0), 1)*(quantiles-1))) - span/2
	p := ScratchParams{
		Events:    NewEventParams(sampleRate, rate, care, scale, width),
		Period:    int32(math.Round(sampleRate * 60 / rpm.value())),
		LenLo:     min(max(lo, 0), quantiles-span),
		LenSpan:   span,
		ProfMap:   profileMap(profiles),
		DepthVary: int32(math.Min(math.Max(depthVary, 0), 1) * Q15One),
	}
	return p
}

// profileMap spreads the allowed profiles over the four values of a 2-bit draw, in order and repeating: {1,3} gives {1,3,1,3}.
func profileMap(mask uint8) (m [4]uint8) {
	var allowed [4]uint8
	n := 0
	for k := range uint8(4) {
		if mask>>k&1 == 1 {
			allowed[n] = k
			n++
		}
	}
	if n == 0 {
		return [4]uint8{0, 1, 2, 3}
	}
	for i := range m {
		m[i] = allowed[i%n]
	}
	return m
}

// Apply stores p. It calls no math and allocates nothing.
func (s *Scratch) Apply(p ScratchParams) {
	s.events.apply(p.Events)
	s.period = max(p.Period, 1)
	s.lenSpan = min(max(p.LenSpan, MinLenSpan), MaxLenSpan)
	s.lenLo = min(max(p.LenLo, 0), quantiles-s.lenSpan)
	for i, v := range p.ProfMap {
		s.profMap[i] = min(v, profiles-1)
	}
	s.depthVary = min(max(p.DepthVary, 0), Q15One)
}

// HissParams are the integers behind the hiss's tone, kind and level.
type HissParams struct {
	A       int32    // tape low-pass coefficient, Q14
	RumA    int32    // rumble low-pass coefficient, Q14
	Gain    int32    // out = (lp * Gain) >> 7
	RumGain int32    // the rumble's gain
	Kind    HissKind // HissTape or HissVinyl
}

// NewHissParams converts the low-pass cutoff toneHz (the hiss's tone: higher is brighter), the kind and the RMS (a share of full
// scale) at sampleRate Hz. The gains come from the one-pole's variance, so the RMS holds as the tone moves.
func NewHissParams(sampleRate, toneHz float64, kind HissKind, rms float64) HissParams {
	h := Hiss{sr: sampleRate, kind: kind}
	h.a = coeffQ14(toneHz, sampleRate)
	h.rumA = coeffQ14(rumbleCutoff, sampleRate)
	h.SetLevel(rms)
	return HissParams{A: h.a, RumA: h.rumA, Gain: h.gain, RumGain: h.rumGain, Kind: kind}
}

// Apply stores p. It calls no math and allocates nothing. The filter state carries on, so a tone change has no click.
func (h *Hiss) Apply(p HissParams) {
	h.a = min(max(p.A, 1), 1<<14)
	h.rumA = min(max(p.RumA, 1), 1<<14)
	h.gain = min(max(p.Gain, 0), maxHissGain)
	h.rumGain = min(max(p.RumGain, 0), maxHissGain)
	h.kind = p.Kind
}
