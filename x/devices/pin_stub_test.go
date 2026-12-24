//go:build !tinygo && !linux

package devices

import (
	"errors"
	"testing"
)

// The stub is a Pin, so host code on a platform without GPIO can hold one where
// a Pin is wanted. The assertion is the compile-time part of that promise.
var _ Pin = NewPin(0)

func TestStubPinIsAnInertPin(t *testing.T) {
	var p Pin = NewPin(7)
	p.High()
	p.Low()
	p.Set(true)
	if p.Get() {
		t.Error("Get = true on a pin that drives nothing; want false")
	}
}

func TestStubPinInterruptIsNotSupported(t *testing.T) {
	var p Pin = NewPin(7)
	called := false
	err := p.SetInterrupt(PinToggle, func(Pin) { called = true })
	if !errors.Is(err, ErrNotSupported) {
		t.Errorf("SetInterrupt = %v, want ErrNotSupported", err)
	}
	if called {
		t.Error("the callback ran on a stub that has no interrupts")
	}
}
