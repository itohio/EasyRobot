// Command corridor1d localises a robot in a 10 m corridor with one forward VL53L0X, as SPEC.md item 16 asks: a simulated robot
// drives back and forth at 0.25 m/s for 30 s at 30 Hz, and ParticlesCorridor1D particles find where it is from the odometer
// speed and the range to the next obstacle. The filter is made once, before the loop; nothing allocates after that.
// The weight model comes from model_rp2040.go (WeightBell: no exp, for a soft-float chip) or model_other.go (WeightGaussian).
package main

import (
	"math/rand/v2"

	"github.com/itohio/EasyRobot/x/math/filter/particle"
)

const (
	corridorLen = 10.0
	cell        = 0.05 // map cell, metres
	maxRange    = 2.0
	tofNoise    = 0.049
	hz          = 30.0
	speed       = 0.25
	seconds     = 30
)

// features are the obstacles the beam reads (map A of SPEC.md); the robot passes through them.
var features = [...]float32{2.0, 5.5, 8.0, 10.0}

// rangeMap is the expected range ahead from each map cell, filled once in main before New.
var rangeMap [int(corridorLen/cell) + 1]float32

func trueRange(x float32) float32 {
	for _, o := range features {
		if o >= x {
			return min(o-x, maxRange)
		}
	}
	return maxRange
}

func clamp(x float32) float32 { return max(0, min(corridorLen, x)) }

func expect(s *float32) float32 { return rangeMap[int(*s*(1/cell)+0.5)] }

type motion struct{}

func (motion) Move(dst, src *float32, u, dt float32, r *rand.Rand) {
	*dst = clamp(*src + u*dt + particle.MotionSigma1D*float32(r.NormFloat64()))
}

func initUniform(s *float32, r *rand.Rand) { *s = r.Float32() * corridorLen }

func weightedMean(out *float32, ps, w []float32) {
	var m float32
	for i := range ps {
		m += ps[i] * w[i]
	}
	*out = m
}

func main() {
	for i := range rangeMap {
		rangeMap[i] = trueRange(float32(i) * cell)
	}
	f := particle.New[float32, float32, float32](particle.Config[float32]{
		N:      particle.ParticlesCorridor1D,
		Rand:   rand.New(rand.NewPCG(1, 0)),
		Init:   initUniform,
		Mean:   weightedMean,
		Weight: model,
		Expect: expect,
	}, motion{}, nil)

	sim := rand.New(rand.NewPCG(1000, 0))
	x, v := float32(0.3), float32(speed)
	dt := float32(1 / hz)
	for i := 0; i < seconds*hz; i++ {
		x = clamp(x + v*dt*(1+0.03*float32(sim.NormFloat64())))
		u := v + 0.01*float32(sim.NormFloat64())
		z := trueRange(x) + tofNoise*float32(sim.NormFloat64())
		if x >= 9.9 {
			v = -speed
		}
		if x <= 0.1 {
			v = speed
		}
		f.Update(dt, particle.Input[float32, float32]{Control: u, Meas: z, HasMeas: true})
		if i%hz == 0 {
			e := f.Output()
			println("t", i/hz, "truth mm", int(x*1000), "estimate mm", int(e.Mean*1000), "ess", int(e.ESS))
		}
	}
}
