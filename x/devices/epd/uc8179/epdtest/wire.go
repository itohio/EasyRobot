// Package epdtest holds fakes for testing e-paper devices on a host: a recording
// SPI wire with CS and D/C tracking and BUSY models, pin adapters, a fake panel
// power board and a bus timing model. It imports no device package, so a
// device's own internal tests may use it without an import cycle.
package epdtest

import "time"

// TB is the part of testing.TB the fakes use, so a test can also pass a
// recorder and check what a fake does when it is misused.
type TB interface {
	Helper()
	Fatalf(format string, args ...any)
}

// SPI is the bus a fake wraps: the one method every e-paper device needs.
type SPI interface{ Tx(w, r []byte) error }

// Wire records what the controller would see: each command with the data bytes
// that follow it, and fails the test when a byte goes out with CS high.
type Wire struct {
	T        TB
	DC, CS   bool // levels: true = high
	Cmds     []byte
	Data     [][]byte
	ResetLow bool         // RES was driven low at some point
	BusyFor  int          // BUSY reads high this many more times; -1 = forever
	BusyFn   func() bool  // when set, decides BUSY instead of BusyFor
	LowAfter map[byte]int // when set, BUSY is active low: a command holds it low this many reads
	LowLeft  int          // reads BUSY stays low for the last command
}

// NewWire returns a wire with CS high and BUSY high for busyFor reads.
func NewWire(t TB, busyFor int) *Wire { return &Wire{T: t, CS: true, BusyFor: busyFor} }

// Tx is the SPI write: a command byte when D/C is low, data when it is high.
func (w *Wire) Tx(p, _ []byte) error {
	if w.CS {
		w.T.Fatalf("SPI write with CS high")
		return nil // a TB that records does not stop the test
	}
	if !w.DC {
		for _, c := range p {
			w.Cmds = append(w.Cmds, c)
			w.Data = append(w.Data, nil)
			if n, ok := w.LowAfter[c]; ok {
				w.LowLeft = n
			}
		}
		return nil
	}
	if len(w.Cmds) == 0 {
		w.T.Fatalf("data before any command")
		return nil
	}
	last := len(w.Data) - 1
	w.Data[last] = append(w.Data[last], p...)
	return nil
}

// Pin adapts a function to an output pin.
type Pin struct{ Set func(bool) }

// High calls Set(true).
func (p Pin) High() { p.Set(true) }

// Low calls Set(false).
func (p Pin) Low() { p.Set(false) }

// BusyPin reads a wire's BUSY: by BusyFn, or active low by LowAfter (high when
// idle, low for LowLeft reads after a command), or high for BusyFor reads.
type BusyPin struct{ W *Wire }

// Get reads BUSY from the wire: BusyFn if it is set; else, if LowAfter is set, high when idle and low for LowLeft reads
// after a command (LowLeft counts down); else high for BusyFor more reads (every read when BusyFor is negative) and
// then low. It changes the wire's counters.
func (b BusyPin) Get() bool {
	if b.W.BusyFn != nil {
		return b.W.BusyFn()
	}
	if b.W.LowAfter != nil {
		if b.W.LowLeft > 0 {
			b.W.LowLeft--
			return false
		}
		return true
	}
	if b.W.BusyFor < 0 {
		return true
	}
	if b.W.BusyFor > 0 {
		b.W.BusyFor--
		return true
	}
	return false
}

// Getter adapts a function to an input pin.
type Getter func() bool

// Get calls g.
func (g Getter) Get() bool { return g() }

// TxHook runs Before ahead of every SPI write, then passes it on.
type TxHook struct {
	SPI    SPI
	Before func()
}

// Tx calls Before, then passes the write to SPI and returns its error.
func (h TxHook) Tx(w, r []byte) error {
	h.Before()
	return h.SPI.Tx(w, r)
}

// NoDelay is a Delay function for tests that do not model time.
func NoDelay(time.Duration) {}
