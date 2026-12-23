package particle

import (
	"fmt"
	"math/rand/v2"
	"strings"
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
	// benchStandX is where the 1-D robot stands, in metres: 3.5 m, between the features at 2.0 and 5.5, so the range is not at the sensor's maximum.
	benchStandX = 3.5
	// resampleNever is a ResampleAt no ESS reaches (ESS >= 1 always), so no update resamples: the cheapest the rule can be.
	resampleNever float32 = 1e-9
	// resampleEager is a ResampleAt of 1, the largest the filter takes: it resamples whenever ESS < N, which is on every update where the weights are
	// not all equal. Once the filter has converged the weights are nearly equal and ESS rounds to N on some updates, so a row reports the share of
	// updates that resampled (resamples/op) and does not assume it.
	resampleEager float32 = 1
)

// resampleRules are the two ends of the resampling rule, by name.
var resampleRules = [...]struct {
	name string
	at   float32
}{{"never", resampleNever}, {"eager", resampleEager}}

// modelNames names the weight models a row can use.
var modelNames = map[WeightModel]string{WeightBell: "bell", WeightGaussian: "gaussian"}

// benchFilter is what a benchmark drives: one Update step over a fixed ring of inputs; it reports whether the update resampled.
type benchFilter interface{ step(i int) bool }

// run times b.N updates of f, after benchWarm updates untimed, and reports allocations and the share of updates that resampled.
func run(b *testing.B, f benchFilter) {
	for i := 0; i < benchWarm; i++ {
		f.step(i)
	}
	b.ReportAllocs()
	b.ResetTimer()
	resampled := 0
	for i := 0; i < b.N; i++ {
		if f.step(i) {
			resampled++
		}
	}
	b.ReportMetric(float64(resampled)/float64(b.N), "resamples/op")
}

// corridor is the 1-D filter and its inputs.
type corridor struct {
	f  *Filter[float32, float32, float32]
	in [benchInputs]Input[float32, float32]
}

func (c *corridor) step(i int) bool {
	c.f.Update(1/hz, c.in[i&(benchInputs-1)])
	return c.f.Output().Resampled
}

func newCorridor(n int, model WeightModel, at float32) *corridor {
	w := newWorld(mapA)
	cfg := filterCfg(w, 1, n, 0, 0)
	cfg.Weight, cfg.ResampleAt = model, at
	c := &corridor{f: New[float32, float32, float32](cfg, motion1D{}, nil)}
	// the robot stands still at benchStandX: every reading is the same range plus noise, so the ring is consistent however often it wraps
	r := rand.New(rand.NewPCG(1001, 0))
	for i := range c.in {
		c.in[i] = in1D(0.01*float32(r.NormFloat64()), w.trueRange(benchStandX)+tofNoise*float32(r.NormFloat64()))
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

// A row must time what its name says: the "never" rows resample on no update, the "eager" rows on some, and no row allocates.
func TestBenchRowsAreWhatTheyAreCalled(t *testing.T) {
	rows := map[string]benchFilter{
		"1D eager":  newCorridor(500, WeightGaussian, resampleEager),
		"1D never":  newCorridor(500, WeightGaussian, resampleNever),
		"2D eager":  newRoom(500, room2DLidar, resampleEager),
		"2D never":  newRoom(500, room2DBell, resampleNever),
		"2D eager2": newRoom(500, room2DGaussian, resampleEager),
	}
	for name, f := range rows {
		for i := 0; i < benchWarm; i++ {
			f.step(i)
		}
		resampled := 0
		const updates = 400
		for i := 0; i < updates; i++ {
			if f.step(benchWarm + i) {
				resampled++
			}
		}
		if strings.Contains(name, "eager") && resampled == 0 {
			t.Errorf("%s: no update of %d resampled", name, updates)
		}
		if strings.Contains(name, "never") && resampled != 0 {
			t.Errorf("%s: %d of %d updates resampled, want none", name, resampled, updates)
		}
		i := 0
		if a := testing.AllocsPerRun(500, func() { f.step(i); i++ }); a != 0 {
			t.Errorf("%s: Update allocates %v times per call", name, a)
		}
	}
}

// The room's wall distance, from poses whose answer is known.
func TestRoomRay(t *testing.T) {
	const pi = 3.1415927
	for _, c := range []struct {
		name     string
		x, y, th float32
		want     float32
	}{
		{"east", 2, 3, 0, roomW - 2},
		{"west", 2, 3, pi, 2},
		{"north", 2, 3, pi / 2, roomH - 3},
		{"south", 2, 3, -pi / 2, 3},
		{"diagonal to the north wall", 1, 1, pi / 4, 5 * 1.4142135},
	} {
		if got := ray(c.x, c.y, c.th); got < c.want-1e-3 || got > c.want+1e-3 {
			t.Errorf("%s: ray = %v, want %v", c.name, got, c.want)
		}
	}
}

// The 2-D filter must find the robot, or its row would time a filter that is lost. A rectangle looks the same from its mirror pose (the room turned
// half a turn), so the weight must sit near the truth or its mirror: at least 90% of it after the warm-up.
func TestRoomFilterLocalises(t *testing.T) {
	r := newRoom(1000, room2DLidar, 0)
	for i := 0; i < 600; i++ {
		r.step(i)
	}
	ps, ws := r.parts()
	var near float32
	for i, p := range ps {
		for _, c := range [...]pose{roomTruth, {roomW - roomTruth.x, roomH - roomTruth.y, 0}} {
			if dx, dy := p.x-c.x, p.y-c.y; dx*dx+dy*dy < 0.25 {
				near += ws[i]
				break
			}
		}
	}
	if near < 0.9 {
		t.Fatalf("only %.0f%% of the weight is within 0.5 m of the truth or its mirror pose", 100*near)
	}
}
