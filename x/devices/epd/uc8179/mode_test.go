package uc8179

import (
	"bytes"
	"testing"
	"time"
)

// phases returns the second byte (the frame count with the phase's drive
// bits) of the five tables a recorder holds after an update.
func phases(t *testing.T, mb *modelBoard) []byte {
	t.Helper()
	out := make([]byte, 5)
	for i := range out {
		got := mb.w.data[idxOf(t, mb.w.cmds, 0x20+byte(i))]
		if len(got) != 42 || got[0] != 0x01 || got[2] != 0 || got[3] != 0 || got[4] != 0 || got[5] != 0x01 {
			t.Fatalf("table %#x = % X, want 01 <phase> 00 00 00 01 then zeros", 0x20+i, got)
		}
		out[i] = got[1]
	}
	return out
}

// modeUpdate runs one steady-state changed update of a 40×24 mark in mode m on
// a powered controller, at the given clock, and returns the recorder and the
// modelled time it took.
func modeUpdate(t *testing.T, m Mode, hz uint32) (*modelBoard, time.Duration) {
	t.Helper()
	mb := newModelBoard(t)
	if err := mb.d.SetSPIHz(hz); err != nil {
		t.Fatal(err)
	}
	blank, mark := boxRows(0, 0, 0, 0), boxRows(40, 100, 40, 24)
	u := &FastUpdater{}
	if err := u.Configure(mb.d, Config{Mode: m, SPIHz: hz}); err != nil {
		t.Fatal(err)
	}
	if _, err := u.UpdateChanged(mb.boot, mb.d, blank, mark); err != nil {
		t.Fatal(err)
	}
	mb.w.cmds, mb.w.data = nil, nil
	t0 := mb.elapsed()
	if _, err := u.UpdateChanged(mb.boot, mb.d, mark, blank); err != nil {
		t.Fatal(err)
	}
	return mb, mb.elapsed() - t0
}

// The tables of each mode, written out. VCOM, WW and BB run n frames; BW (the
// clearing drive, bit 7 set) and WB (the black drive, bit 6 set) run the
// mode's clearing and black frames. The default is the e99beb3e step table.
func TestModesSendTheirTables(t *testing.T) {
	for _, c := range []struct {
		mode Mode
		want []byte
	}{
		{ModeDefault, []byte{0x03, 0x03, 0x8C, 0x43, 0x03}}, // 12 clearing, 3 black
		{ModeFast3, []byte{0x03, 0x03, 0x83, 0x43, 0x03}},
		{ModeFast2, []byte{0x02, 0x02, 0x82, 0x42, 0x02}},
		{ModeFast1, []byte{0x01, 0x01, 0x81, 0x41, 0x01}},
	} {
		mb, _ := modeUpdate(t, c.mode, SPIHzDefault)
		if got := phases(t, mb); !bytes.Equal(got, c.want) {
			t.Fatalf("mode %d phases % X, want % X", c.mode, got, c.want)
		}
	}
}

// The zero value is today's accepted path: a FastUpdater nobody configured
// sends the 12-frame clearing and 3-frame black tables of e99beb3e.
func TestZeroUpdaterKeepsTodaysTables(t *testing.T) {
	mb := newModelBoard(t)
	mb.w.lowAfter[0x04] = 300
	var u FastUpdater
	if _, err := u.Update(mb.boot, mb.d, boxRows(0, 0, 0, 0), boxRows(40, 100, 40, 24)); err != nil {
		t.Fatal(err)
	}
	for i, phase := range []byte{0x03, 0x03, 0x8C, 0x43, 0x03} {
		want := make([]byte, 42)
		copy(want, []byte{0x01, phase, 0x00, 0x00, 0x00, 0x01})
		if got := mb.w.data[idxOf(t, mb.w.cmds, 0x20+byte(i))]; !bytes.Equal(got, want) {
			t.Fatalf("table %#x = % X, want % X", 0x20+i, got, want)
		}
	}
}

// Modelled time of one steady-state 40×24 update at 10 MHz (model, not
// measurement: 43 ms fixed plus 19.8 ms a frame, PANEL-GRAY-2). The note's
// 3-frame figure is 103 ms, so 3 frames is 9.7 updates a second and does not
// get under 100 ms; 2 frames (83 ms, 12/s) and 1 frame (63 ms, 16/s) do.
func TestModelledUpdateTimeByMode(t *testing.T) {
	ms := func(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }
	for _, c := range []struct {
		mode   Mode
		lo, hi float64
	}{
		{ModeFast1, 62, 66},
		{ModeFast2, 82, 86},
		{ModeFast3, 102, 106},
		{ModeDefault, 280, 286},
	} {
		_, d := modeUpdate(t, c.mode, SPIHzMax)
		if got := ms(d); got < c.lo || got > c.hi {
			t.Fatalf("mode %d: modelled update %.1f ms, want %.0f–%.0f", c.mode, got, c.lo, c.hi)
		}
	}
	// and the clock matters for whole planes, not for a small window
	_, slow := modeUpdate(t, ModeFast1, SPIHzDefault)
	_, fast := modeUpdate(t, ModeFast1, SPIHzMax)
	if slow-fast > 1500*time.Microsecond || slow <= fast {
		t.Fatalf("a 40×24 window takes %v at 4 MHz and %v at 10 MHz: expected a gain of well under 1.5 ms", slow, fast)
	}
}

func TestModeAllocatesNothing(t *testing.T) {
	for _, m := range []Mode{ModeDefault, ModeFast3, ModeFast2, ModeFast1} {
		d, boot, _ := nullBoard()
		var u FastUpdater
		if err := u.Configure(d, Config{Mode: m}); err != nil {
			t.Fatal(err)
		}
		f, g := boxRows(40, 100, 40, 24), boxRows(60, 150, 40, 24)
		if _, err := u.UpdateChanged(boot, d, f, g); err != nil {
			t.Fatal(err)
		}
		flip := false
		if n := testing.AllocsPerRun(20, func() {
			flip = !flip
			if flip {
				_, _ = u.UpdateChanged(boot, d, g, f)
			} else {
				_, _ = u.UpdateChanged(boot, d, f, g)
			}
		}); n != 0 {
			t.Fatalf("mode %d: UpdateChanged allocates %v times, want 0", m, n)
		}
	}
}

// The tables of a mode are written into the updater's own buffer (not returned
// by value: the returned array was inlined into the demo's closure and cost
// 3.5 KB of flash). The buffer is reused between modes, so a fill must overwrite
// all 210 bytes, padding included.
func TestModeFillWritesAllFiveTablesIntoADirtyBuffer(t *testing.T) {
	for _, c := range []struct {
		mode  Mode
		phase [5]byte
	}{
		{ModeDefault, [5]byte{0x03, 0x03, 0x8C, 0x43, 0x03}},
		{ModeFast3, [5]byte{0x03, 0x03, 0x83, 0x43, 0x03}},
		{ModeFast2, [5]byte{0x02, 0x02, 0x82, 0x42, 0x02}},
		{ModeFast1, [5]byte{0x01, 0x01, 0x81, 0x41, 0x01}},
	} {
		var got [5][42]byte
		for i := range got {
			for j := range got[i] {
				got[i][j] = 0xFF
			}
		}
		c.mode.fill(&got)
		for i := range got {
			want := [42]byte{0x01, c.phase[i], 0, 0, 0, 0x01}
			if got[i] != want {
				t.Fatalf("mode %d table %#x = % X, want % X", c.mode, 0x20+i, got[i], want)
			}
		}
	}
}
