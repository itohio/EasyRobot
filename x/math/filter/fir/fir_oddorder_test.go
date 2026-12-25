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

const wantOddOrderNyquistMessage = "odd-order FIR with gain at Nyquist has a forced zero there; use an even order"

// TestOddOrderGeneralBandNyquist: NewGeneralBand with an odd order is refused when the bands ask for non-zero gain at
// Nyquist (a band with Start <= fs/2 <= End whose gains sum to non-zero), because an odd-order FIR is zero there.
// Odd orders whose bands leave Nyquist at zero gain still build, as do all even orders.
func TestOddOrderGeneralBandNyquist(t *testing.T) {
	defer deadline(t)()
	const fs = 1000.0
	for _, c := range []struct {
		name    string
		bands   []BandSpec
		refused bool
	}{
		{"band ends at Nyquist, gain 1", []BandSpec{{StartFreq: 100, EndFreq: fs / 2, Gain: 1}}, true},
		{"whole spectrum, gain 1", []BandSpec{{StartFreq: 0, EndFreq: fs / 2, Gain: 1}}, true},
		{"band reaches past Nyquist", []BandSpec{{StartFreq: 100, EndFreq: 600, Gain: 0.5}}, true},
		{"low band ok, high band at Nyquist", []BandSpec{{StartFreq: 0, EndFreq: 100, Gain: 1}, {StartFreq: 300, EndFreq: fs / 2, Gain: 1}}, true},
		{"band below Nyquist", []BandSpec{{StartFreq: 100, EndFreq: 200, Gain: 1}}, false},
		{"band at Nyquist with gain 0", []BandSpec{{StartFreq: 100, EndFreq: 200, Gain: 1}, {StartFreq: 300, EndFreq: fs / 2, Gain: 0}}, false},
		{"gains at Nyquist cancel", []BandSpec{{StartFreq: 100, EndFreq: fs / 2, Gain: 1}, {StartFreq: 200, EndFreq: fs / 2, Gain: -1}}, false},
		{"empty band at Nyquist is ignored", []BandSpec{{StartFreq: fs / 2, EndFreq: fs / 2, Gain: 1}, {StartFreq: 100, EndFreq: 200, Gain: 1}}, false},
	} {
		for _, order := range []int{3, 17, 33} {
			t.Run(fmt.Sprintf("%s/order=%d", c.name, order), func(t *testing.T) {
				got := panicMessage(func() { NewGeneralBand(order, c.bands, fs) })
				switch {
				case c.refused && got != wantOddOrderNyquistMessage:
					t.Fatalf("panic = %v, want %q", got, wantOddOrderNyquistMessage)
				case !c.refused && got != nil:
					t.Fatalf("panicked: %v", got)
				}
			})
		}
		for _, order := range []int{4, 16, 32} {
			t.Run(fmt.Sprintf("%s/even order=%d", c.name, order), func(t *testing.T) {
				if got := panicMessage(func() { NewGeneralBand(order, c.bands, fs) }); got != nil {
					t.Fatalf("even order panicked: %v", got)
				}
			})
		}
	}
}
