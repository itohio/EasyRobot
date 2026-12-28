//go:build !tinygo && !linux

package devices

import (
	"errors"
	"testing"
)

// The stub is a Pin: NewPin does not return one (it reports ErrNotSupported, see
// TestStubConstructorsReportNotSupported), but the type keeps every method of Pin,
// and the assertion is the compile-time part of that.
var _ Pin = &stubPin{}

func TestStubPinIsAnInertPin(t *testing.T) {
	var p Pin = &stubPin{}
	p.High()
	p.Low()
	p.Set(true)
	if p.Get() {
		t.Error("Get = true on a pin that drives nothing; want false")
	}
}

func TestStubPinInterruptIsNotSupported(t *testing.T) {
	var p Pin = &stubPin{}
	called := false
	err := p.SetInterrupt(PinToggle, func(Pin) { called = true })
	if !errors.Is(err, ErrNotSupported) {
		t.Errorf("SetInterrupt = %v, want ErrNotSupported", err)
	}
	if called {
		t.Error("the callback ran on a stub that has no interrupts")
	}
}
