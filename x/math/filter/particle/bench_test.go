package particle

import (
	"fmt"
	"testing"
)

// The benchmarks time one Update (Predict and Correct, resampling included when the rule says so) of the 1-D corridor and of a 2-D room, for
// each weight model and for the two ends of the resampling rule. They measure the filter and the model code the example maps give it, on the
// host. The same rows run on a board in example/bench.

const (
	// benchInputs is how many (control, measurement) pairs a benchmark cycles through: enough that the weights do not see one reading
	// forever, a power of two so the index is a mask. They are made before the timer starts, so the simulation is not in the number.
	benchInputs = 64
	// benchWarm is the updates a filter runs before timing, so the particles have settled onto the map and the ring of inputs has run once.
	benchWarm = 200
	// resampleNever is a ResampleAt no ESS reaches (ESS >= 1 always), so no update resamples: the cheapest the rule can be.
	resampleNever float32 = 1e-9
	// resampleAlways is a ResampleAt of 1: ESS < N holds on almost every update, so nearly every update resamples: the dearest.
	resampleAlways float32 = 1
)

// resampleRules are the two ends of the resampling rule, by name.
var resampleRules = [...]struct {
	name string
	at   float32
}{{"never", resampleNever}, {"always", resampleAlways}}

// modelNames names the weight models a row can use.
var modelNames = map[WeightModel]string{WeightBell: "bell", WeightGaussian: "gaussian"}

// benchFilter is what a benchmark drives: one Update step over a fixed ring of inputs.
type benchFilter interface{ step(i int) }

// run times b.N updates of f, after benchWarm updates untimed, and reports allocations.
func run(b *testing.B, f benchFilter) {
	for i := 0; i < benchWarm; i++ {
		f.step(i)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		f.step(i)
	}
}

// corridor is the 1-D filter and its inputs.
type corridor struct {
	f  *Filter[float32, float32, float32]
	in [benchInputs]Input[float32, float32]
}

func (c *corridor) step(i int) { c.f.Update(1/hz, c.in[i&(benchInputs-1)]) }

func newCorridor(n int, model WeightModel, at float32) *corridor {
	w := newWorld(mapA)
	cfg := filterCfg(w, 1, n, 0, 0)
	cfg.Weight, cfg.ResampleAt = model, at
	c := &corridor{f: New[float32, float32, float32](cfg, motion1D{}, nil)}
	s := newSim(w, 1, 0.3, speed)
	for i := range c.in {
		u, z := s.step()
		c.in[i] = in1D(u, z)
	}
	return c
}

func BenchmarkUpdate1D(b *testing.B) {
	for _, n := range [...]int{100, 500, 1000} {
		for _, model := range [...]WeightModel{WeightBell, WeightGaussian} {
			for _, rule := range resampleRules {
				b.Run(fmt.Sprintf("N=%d/%s/resample=%s", n, modelNames[model], rule.name), func(b *testing.B) {
					run(b, newCorridor(n, model, rule.at))
				})
			}
		}
	}
}

func BenchmarkUpdate2D(b *testing.B) {
	for _, n := range [...]int{500, 1000} {
		for _, model := range [...]room2DModel{room2DBell, room2DGaussian, room2DLidar} {
			for _, rule := range resampleRules {
				b.Run(fmt.Sprintf("N=%d/%s/resample=%s", n, model, rule.name), func(b *testing.B) {
					run(b, newRoom(n, model, rule.at))
				})
			}
		}
	}
}

