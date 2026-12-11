package sysfreq

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// tinyGoRegs is the shape of the state TinyGo 0.43.0 leaves the chip in at start-up for its 200 MHz (machine_rp2_clocks.go:180-198): clk_ref
// from the crystal divided by 1, clk_sys from the auxiliary mux (the system PLL) divided by 1, the PLL on the 12 MHz crystal with reference
// divider 1. The feedback and post dividers are one choice that makes 200 MHz (12 MHz x 100 / 6 / 1): TinyGo's own search picks them at build
// time and they were not read from a board.
func tinyGoRegs() Regs {
	return Regs{RefCtrl: 2, RefDiv: 1 << 8, SysCtrl: 1, SysDiv: 1 << 8, PLLCS: 1 | 1<<31, PLLFB: 100, PLLP: 6<<16 | 1<<12}
}

func TestDecodeReadsTheClockTheRegistersMake(t *testing.T) {
	r := tinyGoRegs()
	if got, err := Decode(r); err != nil || got != 200_000_000 {
		t.Errorf("TinyGo's start-up state: %d Hz, %v; want 200000000", got, err)
	}
	r.PLLFB, r.PLLP = 82, 5<<16|1<<12 // 12 MHz x 82 / 5 / 1
	if got, err := Decode(r); err != nil || got != 196_800_000 {
		t.Errorf("196.8 MHz state: %d Hz, %v", got, err)
	}
	r.PLLFB, r.PLLP = 128, 5<<16|5<<12 // 12 MHz x 128 / 5 / 5
	if got, err := Decode(r); err != nil || got != 61_440_000 {
		t.Errorf("61.44 MHz state: %d Hz, %v", got, err)
	}
	r = tinyGoRegs()
	r.PLLCS = 2 | 1<<31 // reference divider 2 halves the VCO input
	r.PLLFB = 200
	if got, err := Decode(r); err != nil || got != 200_000_000 {
		t.Errorf("reference divider 2, feedback 200: %d Hz, %v; want 200000000", got, err)
	}
	r = tinyGoRegs()
	r.SysCtrl = 0 // clk_sys from clk_ref: the crystal itself, while the PLL is re-programmed
	if got, err := Decode(r); err != nil || got != CrystalHz {
		t.Errorf("clk_sys from clk_ref: %d Hz, %v; want %d", got, err, CrystalHz)
	}
}

// A clock this package does not decode is an error, never a guess: a program that reads it refuses to start on a wrong number.
func TestDecodeRefusesWhatItDoesNotKnow(t *testing.T) {
	for _, c := range []struct {
		name string
		edit func(*Regs)
	}{
		{"clk_ref from the ring oscillator", func(r *Regs) { r.RefCtrl = 0 }},
		{"clk_ref from its auxiliary source", func(r *Regs) { r.RefCtrl = 1 }},
		{"clk_ref divided by 2", func(r *Regs) { r.RefDiv = 2 << 8 }},
		{"clk_sys divided by 2", func(r *Regs) { r.SysDiv = 2 << 8 }},
		{"clk_sys with a fraction", func(r *Regs) { r.SysDiv = 1<<8 | 0x80 }},
		{"clk_sys divider 0 (2^16)", func(r *Regs) { r.SysDiv = 0 }},
		{"clk_sys auxiliary source not the system PLL", func(r *Regs) { r.SysCtrl = 1 | 1<<5 }},
		{"PLL not locked", func(r *Regs) { r.PLLCS = 1 }},
		{"PLL reference divider 0", func(r *Regs) { r.PLLCS = 1 << 31 }},
		{"PLL feedback 0", func(r *Regs) { r.PLLFB = 0 }},
		{"PLL post divider 1 of 0", func(r *Regs) { r.PLLP = 1 << 12 }},
		{"PLL post divider 2 of 0", func(r *Regs) { r.PLLP = 6 << 16 }},
	} {
		r := tinyGoRegs()
		c.edit(&r)
		if got, err := Decode(r); !errors.Is(err, devices.ErrInvalidState) {
			t.Errorf("%s: %d Hz, %v; want ErrInvalidState", c.name, got, err)
		}
	}
}
