package i2sloop

import (
	"math/rand/v2"
	"testing"
)

// The meter treats left and right alike: the same words on both channels read the same level, noise of one size on one channel and
// 5.6 times that (15 dB) on the other reads 15 dB apart, whichever channel carries it. So a 15 dB difference in a REPORT is in the words,
// not in how the port or the meter looks at the channel.
func TestMeterReadsBothChannelsAlike(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 7))
	const frames = 4096
	words := func(left, right float64) []uint32 {
		w := make([]uint32, 2*frames)
		for i := 0; i < frames; i++ {
			l, r := int32(rng.NormFloat64()*left), int32(rng.NormFloat64()*right)
			w[2*i], w[2*i+1] = uint32(l)<<8, uint32(r)<<8
		}
		return w
	}
	level := func(w []uint32) (l, r float64) {
		var m Meter
		m.Block(w, w)
		l, _ = m.Level(0, 0)
		r, _ = m.Level(0, 1)
		return l, r
	}
	same := make([]uint32, 2*frames)
	for i := 0; i < frames; i++ {
		v := uint32(int32(rng.NormFloat64()*100)) << 8
		same[2*i], same[2*i+1] = v, v
	}
	if l, r := level(same); l != r {
		t.Errorf("identical words on both channels read %.3f and %.3f dBFS", l, r)
	}
	for _, c := range []struct {
		name        string
		left, right float64
	}{{"loud right", 100, 560}, {"loud left", 560, 100}} {
		l, r := level(words(c.left, c.right))
		if d := r - l; (c.right > c.left && (d < 14.5 || d > 15.5)) || (c.right < c.left && (d > -14.5 || d < -15.5)) {
			t.Errorf("%s: right minus left = %.2f dB, want +-15", c.name, d)
		}
	}
}
