package zupt

import "testing"

// BenchmarkUpdate times one sample of a Filter around an eskf, at rest (the detector's work and the held output) and
// in motion (a 1.5 m/s² push and pull of 0.64 s each, so that the velocity stays small: the offsets applied to the
// wrapped output), cycling over 256 samples drawn beforehand.
func BenchmarkUpdate(b *testing.B) {
	for _, moving := range []bool{false, true} {
		name := "rest"
		if moving {
			name = "motion"
		}
		b.Run(name, func(b *testing.B) {
			h := newHand(5, 0.016, 0.0006, 0.031, 0.016, [3]float64{0.01, -0.006, 0.008})
			r := newRig(b, true)
			r.held(h, 12)
			const n = 256
			var acc, gyro [n][3]float32
			for i := range n {
				var wa [3]float64
				if moving {
					wa[0] = 1.5 * float64(1-2*(i/64%2))
				}
				acc[i], gyro[i] = h.sample(wa)
			}
			for range 4 {
				for i := range n {
					r.z.Update(dt, acc[i], gyro[i])
				}
			}
			if r.z.Resting() == moving {
				b.Fatalf("Resting() = %v after the warm-up of the %s case", r.z.Resting(), name)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				r.z.Update(dt, acc[i%n], gyro[i%n])
			}
		})
	}
}
