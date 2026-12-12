package i2s

import "testing"

// passModel is the pass loop's arithmetic in 64 bits, with no wrap possible: the sample is cut to 16 bits (its top 16, rounded down), scaled by
// the Q14 gain, shifted right 14 (rounded down), and saturated at the 24-bit limits, the 16-bit result being a 24-bit sample whose low byte is 0.
func passModel(sample int32, gain int64) int32 {
	s16 := int64(sample) >> 8
	v := s16 * gain >> 14
	switch {
	case v > 1<<15-1:
		return sampleMax
	case v < -1<<15:
		return sampleMin
	}
	return int32(v << 8)
}

// The gains the pedal can ask for: the top of the documented range (0 to 65535 is x0 to x4), its +12 dB input gain (65,226, x3.98) and a small one.
var passGains = []int32{65535, 65226, 1033}

// At each of those gains the loop is the 64-bit arithmetic for every 16-bit input (the loop sees only the top 16 bits; the 8 below them are
// run as 0x00 and 0xFF, and must not matter), full-scale ends included: no wrap anywhere in the range, and saturation exactly where the model
// puts it.
func TestPassHighGainsAreExactOverTheWholeRange(t *testing.T) {
	for _, g := range passGains {
		saturated := 0
		for s16 := int32(-1 << 15); s16 < 1<<15; s16++ {
			for _, low := range []int32{0, 0xFF} {
				in := s16<<8 | low
				want := passModel(in, int64(g))
				if want == sampleMax || want == sampleMin {
					saturated++
				}
				if got := passOne(in, g); got != want {
					t.Fatalf("gain %d: %d (%#x) came out as %d, want %d", g, in, in&0xFFFFFF, got, want)
				}
			}
		}
		t.Logf("gain %d: all 65536 16-bit inputs exact, %d of 131072 runs saturated", g, saturated)
	}
}

// Full scale at x4 and x3.98 clips to the 24-bit limits, and the knee is where the arithmetic says: the last input that does not clip and the
// ones either side of it, plus the neighbours of the full-scale ends, come out as the model says and in the right direction.
func TestPassHighGainsSaturateAtTheLimitsAndAtTheKnee(t *testing.T) {
	for _, g := range passGains {
		if got := passOne(sampleMax, g); g > passUnity && got != sampleMax {
			t.Errorf("gain %d: +full scale came out as %d, want %d", g, got, sampleMax)
		}
		if got := passOne(sampleMin, g); g > passUnity && got != sampleMin {
			t.Errorf("gain %d: -full scale came out as %d, want %d", g, got, sampleMin)
		}
		// the first positive 16-bit input that clips: s16*g>>14 > 32767, i.e. s16 >= ceil(32768*2^14/g) when above unity
		knee := int32(-1)
		for s16 := int32(0); s16 < 1<<15; s16++ {
			if int64(s16)*int64(g)>>14 > 1<<15-1 {
				knee = s16
				break
			}
		}
		if g > passUnity {
			if knee < 0 {
				t.Fatalf("gain %d: no positive clipping found", g)
			}
			for d := int32(-2); d <= 1; d++ {
				for _, low := range []int32{0, 0xFF} {
					in := (knee+d)<<8 | low
					want := passModel(in, int64(g))
					if got := passOne(in, g); got != want {
						t.Errorf("gain %d, %d from the positive knee (input %d): came out as %d, want %d", g, d, in, got, want)
					}
					if clipped := want == sampleMax; clipped != (d >= 0) {
						t.Errorf("gain %d: the model's knee is not at %d (input %d clipped = %v)", g, knee, in, clipped)
					}
				}
			}
		}
		// the negative end: the first input that clips, s16*g>>14 < -32768
		nknee := int32(1)
		for s16 := int32(0); s16 > -1<<15-1; s16-- {
			if int64(s16)*int64(g)>>14 < -1<<15 {
				nknee = s16
				break
			}
		}
		if g > passUnity {
			if nknee > 0 {
				t.Fatalf("gain %d: no negative clipping found", g)
			}
			for d := int32(-1); d <= 2; d++ {
				in := (nknee+d)<<8 | 0xFF
				if got, want := passOne(in, g), passModel(in, int64(g)); got != want {
					t.Errorf("gain %d, %d from the negative knee (input %d): came out as %d, want %d", g, d, in, got, want)
				}
			}
		}
	}
}
