package kmodel

import "testing"

// TestPadValueRoundTrip: pad_value reads back as set, whatever the fields
// around it hold.
func TestPadValueRoundTrip(t *testing.T) {
	a := NewArgs()
	if err := a.SetPool(5); err != nil {
		t.Fatal(err)
	}
	for _, v := range []uint8{0, 1, 125, 128, 255} {
		a.SetPadValue(v)
		if got := a.PadValue(); got != v {
			t.Errorf("PadValue after SetPadValue(%d): %d", v, got)
		}
	}
}
