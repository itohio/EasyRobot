package noise

import "math"

// Run-time settings for the effects, split the way a two-core pedal needs: the New...Params functions do the float work (logs,
// exponentials, rounding) and return plain integers; the Apply methods take those integers and only store them, so the core that runs
// the audio can apply a setting without calling math or allocating. Apply is the only way to change an effect's distribution after
// New (which itself calls New...Params and Apply).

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

// ScratchParams are the integers behind the scratch's settings: its depth, width, the record's speed, how long a scratch lasts, how many
// there are, how much of their life fades and how much the depth varies from hit to hit.
type ScratchParams struct {
	Scale  int32 // the scratch's depth, Q15 (a share of full scale)
	Width  int32 // stereo width, Q15
	Period int32 // samples per revolution
	Revs   int32 // revolutions a scratch lasts (the Length), 1 to MaxScratchRevs
	Count  int32 // scratches on the record, 0 to MaxScratches
	Decay  int32 // the share of a scratch's revolutions that fades, Q15; 0 cuts it off
	Vary   int32 // the hit-to-hit depth variation, Q15: the depth is spread by +-Vary/2 around Scale
}

// NewScratchParams converts the settings at sampleRate Hz: scale (the scratch's depth as a share of full scale), width, rpm, revs (how many
// revolutions a scratch lasts before the next one takes over), count (how many scratches, 0 to MaxScratches), decay (the share of a
// scratch's revolutions that fades, 0 to 1; 0 cuts it off) and vary (the hit-to-hit depth variation, 0 to 1: at 1 the depth is spread
// by +-50 %, so between -6 and +3.5 dB).
func NewScratchParams(sampleRate, scale, width float64, rpm RPM, revs, count int, decay, vary float64) ScratchParams {
	q15 := func(v float64) int32 { return int32(math.Min(math.Max(v, 0), 1) * Q15One) }
	return ScratchParams{
		Scale:  q15(scale),
		Width:  q15(width),
		Period: int32(math.Round(sampleRate * 60 / rpm.value())),
		Revs:   int32(min(max(revs, 1), MaxScratchRevs)),
		Count:  int32(min(max(count, 0), MaxScratches)),
		Decay:  q15(decay),
		Vary:   q15(vary),
	}
}

// Apply stores p. It calls no math and allocates nothing. It never restarts anything: a changed depth, variation or width is heard at the
// next hit, a changed period or Length from the next hit too (a scratch lasts the new number of revolutions in all), a lowered Count when
// the scratches above it are next due (they end there), a raised one by the new scratches starting at once at their own angles.
func (s *Scratch) Apply(p ScratchParams) {
	s.scale = min(max(p.Scale, 0), Q15One)
	s.width = min(max(p.Width, 0), Q15One)
	s.period = max(p.Period, 1)
	s.revs = min(max(p.Revs, 1), MaxScratchRevs)
	s.count = min(max(p.Count, 0), MaxScratches)
	s.decay = min(max(p.Decay, 0), Q15One)
	s.vary = min(max(p.Vary, 0), Q15One)
	for j := range s.count {
		if q := &s.sl[j]; !q.live {
			s.start(q)
		}
	}
}

// HissParams are the integers behind the hiss's tone, kind and level.
type HissParams struct {
	A       int32 // tape low-pass coefficient, Q14
	RumA    int32 // rumble low-pass coefficient, Q14
	Gain    int32 // out = (lp * Gain) >> 7
	RumGain int32 // the rumble's gain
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
