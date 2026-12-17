package main

import "testing"

// The host names pads; a raw chip number would reach different pads on each board.
func TestTheHostConfigNamesThePadsAndSendsNoRawPin(t *testing.T) {
	for _, mode := range []string{"raw", "planar", "dh"} {
		cfg := armConfig(mode)
		wantPads := []string{"D8", "D9", "D10"}
		if len(cfg.Motors) != len(wantPads) {
			t.Fatalf("%s: %d motors, want %d", mode, len(cfg.Motors), len(wantPads))
		}
		for i, m := range cfg.Motors {
			if m.Pad != wantPads[i] {
				t.Errorf("%s motor %d pad = %q, want %q", mode, i, m.Pad, wantPads[i])
			}
			if m.Pin != 0 {
				t.Errorf("%s motor %d sends raw pin %d, want none", mode, i, m.Pin)
			}
		}
	}
}
