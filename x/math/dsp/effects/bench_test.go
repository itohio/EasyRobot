package effects

import "testing"

func BenchmarkChain64Stereo(b *testing.B) {
	c := Chain{
		NewHiss(48000, 1, HissVinyl, 0.01),
		NewDust(48000, 2, DustDefaults()),
		NewPops(48000, 3, PopsDefaults()),
	}
	l := make([]float32, 64)
	r := make([]float32, 64)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		c.Process(l, r)
	}
}
