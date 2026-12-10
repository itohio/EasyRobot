package noise

import "testing"

func TestDustTicksHaveTheirOwnPitchWithinFifteenPercent(t *testing.T) {
	d := NewDust(sr, 91, 50, 2, 0.1)
	lo, hi := uint32(1<<31), uint32(0)
	var slow, fast int
	for range 2000 {
		d.start()
		if d.step < 65536*85/100 || d.step > 65536*115/100 {
			t.Fatalf("a tick's read rate %d is outside +-15 %% of 65536", d.step)
		}
		lo, hi = min(lo, d.step), max(hi, d.step)
		if d.step < 65536 {
			slow++
		} else {
			fast++
		}
	}
	if lo > 65536*90/100 || hi < 65536*110/100 {
		t.Errorf("read rates only span %d to %d: the pitch does not vary enough", lo, hi)
	}
	if slow < 800 || fast < 800 {
		t.Errorf("slower %d, faster %d: the pitch is biased", slow, fast)
	}
}

func TestADustTickEndsWithinItsBankAtAnyPitch(t *testing.T) {
	d := NewDust(sr, 92, 200, 2, 0.5)
	l, r := make([]int32, 64), make([]int32, 64)
	for range 4000 {
		d.Process(l, r) // an out-of-range read would panic
	}
}
