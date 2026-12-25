package zupt

import "testing"

// spy is a wrapped estimator that records everything the Filter does to it.
type spy struct {
	samples []sample
	resets  int
}

type sample struct {
	dt        float32
	acc, gyro [3]float32
}

func (s *spy) Update(dt float32, acc, gyro [3]float32) error {
	s.samples = append(s.samples, sample{dt, acc, gyro})
	return nil
}
func (s *spy) Attitude() [4]float32 { return [4]float32{1, 0, 0, 0} }
func (s *spy) Ready() bool          { return true }
func (s *spy) Velocity() [3]float32 { return [3]float32{} }
func (s *spy) Position() [3]float32 { return [3]float32{} }
func (s *spy) Reset()               { s.resets++ }

// The Filter changes the wrapped estimator in two ways only: Update hands it each sample unchanged (the caller's, not
// the Filter's gyro less bias), and Reset restarts it, once.
func TestFilterTouchesTheWrappedEstimatorOnlyThroughUpdateAndReset(t *testing.T) {
	c := DefaultConfig()
	c.GyroBias = [3]float32{0.01, -0.02, 0.03}
	in := &spy{}
	z, err := New(in, c)
	if err != nil {
		t.Fatal(err)
	}
	var want []sample
	for i := 0; i < 20; i++ {
		s := sample{0.01, [3]float32{0.1 * float32(i), 0.2, 9.8}, [3]float32{0.5, 0.25 + float32(i)*0.01, 0.125}}
		want = append(want, s)
		if err := z.Update(s.dt, s.acc, s.gyro); err != nil {
			t.Fatal(err)
		}
	}
	if in.resets != 0 {
		t.Errorf("Update reset the wrapped estimator %d times", in.resets)
	}
	if len(in.samples) != len(want) {
		t.Fatalf("the wrapped estimator got %d samples, want %d", len(in.samples), len(want))
	}
	for i := range want {
		if in.samples[i] != want[i] {
			t.Fatalf("sample %d reached the wrapped estimator as %+v, want the caller's %+v", i, in.samples[i], want[i])
		}
	}
	z.Reset()
	if in.resets != 1 || len(in.samples) != len(want) {
		t.Errorf("after Reset: %d resets and %d samples, want 1 and %d", in.resets, len(in.samples), len(want))
	}
}
