package fir

import (
	"fmt"
	"testing"
)

const wantOddOrderMessage = "odd-order FIR high-pass/band-stop has a forced zero at Nyquist; use an even order"

// panicMessage returns what f panicked with, or nil.
func panicMessage(f func()) (msg any) {
	defer func() { msg = recover() }()
	f()
	return nil
}

// TestOddOrderHighPassBandStopRefused: a linear-phase FIR of odd order has an even number of taps (type II), whose
// response is zero at Nyquist, so a high-pass or band-stop of odd order cannot pass Nyquist. scipy.signal.firwin refuses
// it for the same reason. The constructors panic, at setup, with a message that says what to do.
func TestOddOrderHighPassBandStopRefused(t *testing.T) {
	defer deadline(t)()
	for _, order := range []int{1, 3, 5, 17, 33} {
		for name, build := range map[string]func(){
			"NewHighPass": func() { NewHighPass(order, 100, 1000) },
			"NewBandStop": func() { NewBandStop(order, 100, 200, 1000) },
		} {
			t.Run(fmt.Sprintf("%s/order=%d", name, order), func(t *testing.T) {
				if got := panicMessage(build); got != wantOddOrderMessage {
					t.Fatalf("panic = %v, want %q", got, wantOddOrderMessage)
				}
			})
		}
	}
}

// TestOddOrderStillBuilds: the designs that do not need gain at Nyquist keep accepting an odd order, and every even
// order of the refused ones is still built.
func TestOddOrderStillBuilds(t *testing.T) {
	defer deadline(t)()
	for _, order := range []int{1, 3, 17} {
		if got := panicMessage(func() { NewLowPass(order, 100, 1000) }); got != nil {
			t.Errorf("NewLowPass(order %d) panicked: %v", order, got)
		}
		if got := panicMessage(func() { NewBandPass(order, 100, 200, 1000) }); got != nil {
			t.Errorf("NewBandPass(order %d) panicked: %v", order, got)
		}
	}
	for _, order := range []int{2, 4, 16, 32} {
		if got := panicMessage(func() { NewHighPass(order, 100, 1000) }); got != nil {
			t.Errorf("NewHighPass(order %d) panicked: %v", order, got)
		}
		if got := panicMessage(func() { NewBandStop(order, 100, 200, 1000) }); got != nil {
			t.Errorf("NewBandStop(order %d) panicked: %v", order, got)
		}
	}
}
