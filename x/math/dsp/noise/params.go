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

// Limits that keep the arithmetic of an event effect safe whatever a parameter block says, so a corrupt word cannot flood the effect with an event a sample or make the gap absurd: the
// mean gap between parents is 100 samples (480 /s) to 2^26 (23 minutes at 48 kHz; the slowest Rate of 0.01 /s with Cluster 10, whose
// parents are 7 times rarer, is 33.6 million), and a cluster window is at most 2^20 samples (22 s). The gap multiply is 64-bit:
// 2^26 x 6388 (expTab's largest) = 4.3e11 does not fit 32 bits.
const (
	minMeanQ = 100
	maxMeanQ = 1 << 26
	maxWin   = 1 << 20
)

// apply stores p. A changed rate draws the first gap again; the other fields leave the running gap alone.
//
// A settings block that is wrong (a corrupt flash record, a bad word) is the LOADER's to reject (a version and a CRC, defaults on
// failure, in ctl): these clamps are not validation, they only keep the arithmetic safe whatever arrives. Each stays because one
// out-of-range value would be unsafe: care and cluster index tables (an out-of-range row reads past the table); scale and width are
// multiplied by Q15 and Q10 numbers (a value over Q15One overflows 32 bits); MeanQ under 100 floods the effect with an event a sample
// and over 2^26 breaks the gap's range; the window is multiplied by a Q15 offset (an absurd window overflows).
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

// maxSide is the longest record side or scratch the integers allow: 2^30 samples is 6.2 hours at 48 kHz, and the planning arithmetic
// (a start, a duration, their sum) stays inside int32.
const maxSide = 1 << 30

// ScratchParams are the integers behind the scratch's settings: its strength and width, the record's speed and the record side.
type ScratchParams struct {
	Scale     int32    // the definitive scratch's depth, Q15 (a share of full scale)
	Width     int32    // stereo width, Q15
	Period    int32    // samples per revolution
	InvPeriod int32    // 2^32 / Period: a scratch's revolutions are its duration times this >> 32
	ProfMap   [4]uint8 // the profile a draw of 0 to 3 picks: {0,1,2,3} is random over all four
	DepthVary int32    // Q15: each scratch's depth is cut by up to this share, at random
	Max       int32    // the most scratches a side holds, 0 to MaxScratches
	LenMean   int32    // the median scratch duration, samples
	MinDur    int32    // the shortest, samples (a minute)
	Side      int32    // samples per record side
	Decay     int32    // Q15: each later scratch is this much of the one before
	AmpJitter int32    // Q15: each scratch's amplitude varies by up to this share (+-), at random
}

// NewScratchParams converts the settings at sampleRate Hz: max scratches a side (the count is random up to it), the median scratch
// length and the side's length in minutes, the decay in dB per further scratch (0 is all equal), scale (the definitive scratch's depth
// as a share of full scale), width, rpm, profiles (a mask of the allowed depth profiles, bit k for profile k; 0 means all four) and
// depthVary (0 to 1). A scratch lasts at least a minute.
func NewScratchParams(sampleRate float64, maxCount int, lengthMin, sideMin, decayDB, scale, width float64, rpm RPM, profiles uint8, depthVary float64) ScratchParams {
	period := int32(math.Round(sampleRate * 60 / rpm.value()))
	return ScratchParams{
		Scale:     int32(math.Min(math.Max(scale, 0), 1) * Q15One),
		Width:     int32(math.Min(math.Max(width, 0), 1) * Q15One),
		Period:    period,
		InvPeriod: int32(uint32(math.Round(float64(1<<32) / float64(period)))),
		ProfMap:   profileMap(profiles),
		DepthVary: int32(math.Min(math.Max(depthVary, 0), 1) * Q15One),
		Max:       int32(min(maxCount, MaxScratches)),
		LenMean:   int32(math.Min(math.Max(lengthMin, 0)*60*sampleRate, maxSide)),
		MinDur:    int32(60 * sampleRate),
		Side:      int32(math.Min(math.Max(sideMin, 0)*60*sampleRate, maxSide)),
		Decay:     int32(math.Round(math.Pow(10, -math.Max(decayDB, 0)/20) * Q15One)),
	}
}

// WithJitter sets the share (0 to 1) each scratch's amplitude varies by at random, on top of the decay order: 0.2 is +-20 %.
func (p ScratchParams) WithJitter(share float64) ScratchParams {
	p.AmpJitter = int32(math.Min(math.Max(share, 0), 1) * Q15One)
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

// Apply stores p. It calls no math and allocates nothing. A change of the count, the lengths, the side or the decay begins a new
// record side at once (the scratches already sounding play out), so a turned control is heard without waiting out the side.
func (s *Scratch) Apply(p ScratchParams) {
	s.scale = min(max(p.Scale, 0), Q15One)
	s.width = min(max(p.Width, 0), Q15One)
	s.period = max(p.Period, 1)
	s.invPeriod = max(p.InvPeriod, 1)
	for i, v := range p.ProfMap {
		s.profMap[i] = min(v, profiles-1)
	}
	s.depthVary = min(max(p.DepthVary, 0), Q15One)
	s.ampJitter = min(max(p.AmpJitter, 0), Q15One)
	maxN := min(max(p.Max, 0), MaxScratches)
	minDur := min(max(p.MinDur, 1), maxSide)
	lenMean := min(max(p.LenMean, 1), maxSide)
	side := min(max(p.Side, minDur), maxSide)
	decay := min(max(p.Decay, 0), Q15One)
	if maxN != s.maxN || minDur != s.minDur || lenMean != s.lenMean || side != s.side || decay != s.decay {
		s.maxN, s.minDur, s.lenMean, s.side, s.decay = maxN, minDur, lenMean, side, decay
		s.replan = true
		s.until = 1
	}
}

// HissParams are the integers behind the hiss's tone, kind and level.
type HissParams struct {
	A       int32    // tape low-pass coefficient, Q14
	RumA    int32    // rumble low-pass coefficient, Q14
	Gain    int32    // out = (lp * Gain) >> 7
	RumGain int32    // the rumble's gain
	Kind    int32 // HissTape or HissVinyl (a whole word, so a parameter block is a plain run of 32-bit words)
}

// NewHissParams converts the low-pass cutoff toneHz (the hiss's tone: higher is brighter), the kind and the RMS (a share of full
// scale) at sampleRate Hz. The gains come from the one-pole's variance, so the RMS holds as the tone moves.
func NewHissParams(sampleRate, toneHz float64, kind HissKind, rms float64) HissParams {
	h := Hiss{kind: kind}
	h.a = coeffQ14(toneHz, sampleRate)
	h.rumA = coeffQ14(rumbleCutoff, sampleRate)
	h.SetLevel(rms)
	return HissParams{A: h.a, RumA: h.rumA, Gain: h.gain, RumGain: h.rumGain, Kind: int32(kind)}
}

// Apply stores p. It calls no math and allocates nothing. The filter state carries on, so a tone change has no click.
func (h *Hiss) Apply(p HissParams) {
	h.a = min(max(p.A, 1), 1<<14)
	h.rumA = min(max(p.RumA, 1), 1<<14)
	h.gain = min(max(p.Gain, 0), maxHissGain)
	h.rumGain = min(max(p.RumGain, 0), maxHissGain)
	h.kind = HissKind(min(max(p.Kind, 0), int32(HissVinyl))) // a kind is an index: anything else is the nearest
}
