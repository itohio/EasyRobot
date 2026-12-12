package noise

// The dust of the pedal image E4, with a stereo pan per particle (accepted by the owner).
//
// The SOUND is Dust's, unchanged: its banks, its random stream, its gaps, clusters and severities, its brightness. A wrapper adds one thing,
// a pan per particle, so that the left and right ears differ without the sound changing: with S = l + r of Dust's own output, the wrapper
// writes L = S x p and R = S - L, so L + R = S sample for sample (bit for bit), and the mono sum is exactly Dust's. The pan p (the left share
// of the particle, Q15, 0.5 is the middle) is drawn once per particle from the wrapper's own random stream (Dust's is not touched) and spread
// by the Width: width 0 is the middle (mono, L = R up to a bit), full width puts a particle between 0.12 and 0.26 away from the middle on
// either side (L:R up to 3.2:1). Dust's own left/right spread (events.spread, at most 25 % of the particle's depth) is folded into S, which
// is nearly independent of it, and is not heard separately.
//
// Dust says how many particles have started (Events) but not at which frame, so the pan changes at the 64-frame block a particle starts in
// (1.3 ms; the tick is dustLen frames, 3.3 ms, long): the last frames of a tick that is still sounding when the next one starts in the same
// block take the next one's pan. A block with two starts takes one new pan. The sum is not affected by this, only which ear it goes to. An
// exact start frame would move that share of the energy (6.5 % at the defaults) to the old pan: a change of sound, not made here.
// No heap, no copy, integers only; it is what the pedal's core 1 runs.

const (
	stereoPanMin = 3932 // Q15 of 0.12: at full width a particle's pan is at least this far from the middle; at width 5 it is half of it
	stereoPanVar = 4588 // Q15 of 0.14: the added spread at full width: the pan is at most 0.76 (the louder ear 0.76 S, 4.0 dB above the middle)
	stereoSub    = 64   // the frames Dust runs at a time: the pan changes at the sub-block a particle starts in
)

// StereoDust is the dust effect with a pan per particle: an Effect.
type StereoDust struct {
	d      Dust  // Dust, as it is
	rng    Rand  // the pan's stream, not Dust's
	width  int32 // the Width, Q15
	pan    int32 // the left share of the particle sounding now, Q15
	events uint32
	tail   int32 // frames after the last block a particle that started in it may still sound
	bright int32 // the brightness the controls set, 0..DustBrightnessMax
	bmod   int32 // the steps the warp takes off
	capv   int32 // the cap on what the dust adds, per ear
}

// NewStereoDust returns the dust at sampleRate Hz, drawing from seed: Dust's own stream is seeded with seed, the pan's with seed ^ 0x9E3779B9.
// It is born with the settings E4's dust started from (rate 25, care 2, scale 0.15: Apply replaces them), the brightest tone, and the cap
// at full scale.
func NewStereoDust(seed uint32, sampleRate float64) *StereoDust {
	s := &StereoDust{rng: NewRand(seed ^ 0x9E3779B9), pan: 1 << 14, bright: DustBrightnessDefault, capv: FullScale - 1}
	s.d = *NewDust(sampleRate, seed, 25, 2, 0.15)
	return s
}

// SetMute mutes the dust.
func (s *StereoDust) SetMute(m bool) { s.d.SetMute(m) }

// SetCap sets the cap on what the dust adds: neither ear passes it.
func (s *StereoDust) SetCap(v int32) { s.capv = v; s.d.SetCap(v) }

// Events is the number of particles started so far.
func (s *StereoDust) Events() uint32 { return s.d.Events() }

// Apply stores the settings; Width is also the pan's spread.
func (s *StereoDust) Apply(p EventParams) {
	s.width = min(max(p.Width, 0), Q15One)
	s.d.Apply(p)
}

// SetBrightness is the dust's tone, 0 dull to DustBrightnessMax bright, less the warp's steps.
func (s *StereoDust) SetBrightness(b int) {
	s.bright = int32(min(max(b, 0), DustBrightnessMax))
	s.d.SetBrightness(int(max(s.bright-s.bmod, 0)))
}

// SetBrightMod takes m steps off the tone (the warp's loss of contact at the top of a swell); 0 is no change at all.
func (s *StereoDust) SetBrightMod(m int32) {
	if m != s.bmod {
		s.bmod = m
		s.d.SetBrightness(int(max(s.bright-m, 0)))
	}
}

// newPan draws the pan of the next particle.
func (s *StereoDust) newPan() {
	u := int32(s.rng.Next() >> 17) // 0..32767
	dev := s.width * (stereoPanMin + u*stereoPanVar>>15) >> 15
	if s.rng.Next()&1 == 0 {
		dev = -dev
	}
	s.pan = 1<<14 + dev
}

// splitPan returns the left part of v at pan p, Q15 (v up to 2^25 in size: v x p would overflow 32 bits, so the low 12 bits go separately).
func splitPan(v, p int32) int32 {
	hi, lo := v>>12, v&0xFFF
	return (hi*p + lo*p>>12) >> 3
}

// panBlock pans the block's dust at the current pan: for every sample with a sum, L is its share at the pan and R the rest. Neither ear goes
// past the cap: a sample that would is held at the cap and the other ear takes the rest, so L + R = S still (S is at most twice the cap, as it
// is the sum of two samples each held to it).
func (s *StereoDust) panBlock(l, r []int32) {
	c := s.capv
	for i := range l {
		if v := l[i] + r[i]; v != 0 {
			a := splitPan(v, s.pan)
			b := v - a
			switch {
			case a > c:
				a, b = c, v-c
			case a < -c:
				a, b = -c, v+c
			case b > c:
				a, b = v-c, c
			case b < -c:
				a, b = v+c, -c
			}
			l[i], r[i] = a, b
		}
	}
}

// Process adds the dust to l and r, which must be silent (the caller clears them before each effect). A sub-block in which a particle started
// gets a new pan; the sub-blocks its tail runs into (while dustLen frames are not over) keep it; an idle one costs Dust's own work and one
// compare.
func (s *StereoDust) Process(l, r []int32) {
	n := min(len(l), len(r))
	for off := 0; off < n; off += stereoSub {
		end := min(off+stereoSub, n)
		sl, sr := l[off:end], r[off:end]
		s.d.Process(sl, sr)
		if ev := s.d.Events(); ev != s.events {
			s.events = ev
			s.newPan()
			s.tail = dustLen
		} else if s.tail > 0 {
			s.tail -= int32(end - off)
		} else {
			continue
		}
		s.panBlock(sl, sr)
	}
}
