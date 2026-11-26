package panel

import (
	"bytes"
	"errors"
	"testing"
)

// The exported seam is the unexported primitives, unchanged: SendCommand is a
// command byte with D/C low and up to five parameters with D/C high, SendData
// is data with D/C high, and the waits poll BUSY every millisecond.
func TestSendCommandAndSendDataPutBytesOnTheWire(t *testing.T) {
	d, w := newDisplay(t, 0)
	d.SendCommand(0x61, 0x01, 0x90, 0x01, 0x2C)
	d.SendCommand(0x12)
	d.SendCommand(0x10)
	d.SendData([]byte{0xAA, 0x55})
	if !bytes.Equal(w.cmds, []byte{0x61, 0x12, 0x10}) {
		t.Fatalf("commands % X, want 61 12 10", w.cmds)
	}
	if !bytes.Equal(w.data[0], []byte{0x01, 0x90, 0x01, 0x2C}) || len(w.data[1]) != 0 || !bytes.Equal(w.data[2], []byte{0xAA, 0x55}) {
		t.Fatalf("data %v, want 61's four parameters, nothing for 12, AA 55 for 10", w.data)
	}
	if !w.cs {
		t.Fatal("CS left low")
	}
}

// What SendCommand sends is what the unexported command sends, byte for byte.
func TestSendCommandIsTheUnexportedCommand(t *testing.T) {
	a, wa := newDisplay(t, 0)
	b, wb := newDisplay(t, 0)
	a.command(cmdResolution, Width>>8, Width&0xFF, Height>>8, Height&0xFF)
	b.SendCommand(cmdResolution, Width>>8, Width&0xFF, Height>>8, Height&0xFF)
	if !bytes.Equal(wa.cmds, wb.cmds) || len(wa.data) != len(wb.data) || !bytes.Equal(wa.data[0], wb.data[0]) {
		t.Fatalf("SendCommand differs from command: % X %v against % X %v", wb.cmds, wb.data, wa.cmds, wa.data)
	}
}

func TestWaitHighLowAndPulseAreTheUnexportedWaits(t *testing.T) {
	// BUSY high from the start: WaitHigh returns at once, WaitLow times out
	d, _ := newDisplay(t, -1)
	if err := d.WaitHigh(3); err != nil {
		t.Fatalf("WaitHigh with BUSY high = %v, want nil", err)
	}
	if err := d.WaitLow(3); !errors.Is(err, ErrBusy) {
		t.Fatalf("WaitLow with BUSY high = %v, want ErrBusy", err)
	}
	// BUSY low for good: WaitHigh times out, WaitLow returns
	d, _ = newDisplay(t, 0)
	if err := d.WaitLow(3); err != nil {
		t.Fatalf("WaitLow with BUSY low = %v, want nil", err)
	}
	if err := d.WaitHigh(3); !errors.Is(err, ErrBusy) {
		t.Fatalf("WaitHigh with BUSY low = %v, want ErrBusy", err)
	}
	// a command that holds BUSY low for 5 reads: the pulse counts them
	d, w := newDisplay(t, 0)
	w.lowAfter = map[byte]int{0x12: 5}
	d.SendCommand(0x12)
	low, err := d.WaitPulse(100)
	if err != nil || low != 5 {
		t.Fatalf("WaitPulse = %d, %v, want 5 low reads and nil", low, err)
	}
	// a pulse that never comes is ErrBusy
	d, w = newDisplay(t, 0)
	w.lowAfter = map[byte]int{}
	if _, err := d.WaitPulse(4); !errors.Is(err, ErrBusy) {
		t.Fatalf("WaitPulse with no pulse = %v, want ErrBusy", err)
	}
}
