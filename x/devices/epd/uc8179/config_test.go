package uc8179

import (
	"bytes"
	"errors"
	"testing"
)

// The TinyGo epd2in9v2 shape: the mode is a field of Config, Configure puts
// the device in it, SetMode re-runs Configure with the rest of the stored
// Config, and an update is one method per kind (Update: the whole window;
// UpdateChanged: the changed window).
func TestConfigureSetsTheModeAndTheClock(t *testing.T) {
	mb := newModelBoard(t)
	var u FastUpdater
	if err := u.Configure(mb.d, Config{Mode: ModeFast2, SPIHz: SPIHzMax}); err != nil {
		t.Fatal(err)
	}
	if mb.d.SPIHz() != SPIHzMax || len(mb.m.sets) != 1 {
		t.Fatalf("clock %d after Configure, bus sets %v, want 10 MHz once", mb.d.SPIHz(), mb.m.sets)
	}
	blank, mark := boxRows(0, 0, 0, 0), boxRows(40, 100, 40, 24)
	if _, err := u.UpdateChanged(mb.boot, mb.d, blank, mark); err != nil {
		t.Fatal(err)
	}
	mb.w.cmds, mb.w.data = nil, nil
	if _, err := u.UpdateChanged(mb.boot, mb.d, mark, blank); err != nil {
		t.Fatal(err)
	}
	if got := phases(t, mb); !bytes.Equal(got, []byte{0x02, 0x02, 0x82, 0x42, 0x02}) {
		t.Fatalf("phases % X, want the 2-frame tables", got)
	}
}

func TestSetModeReRunsConfigureKeepingTheClock(t *testing.T) {
	mb := newModelBoard(t)
	var u FastUpdater
	if err := u.Configure(mb.d, Config{Mode: ModeFast3, SPIHz: SPIHzMax}); err != nil {
		t.Fatal(err)
	}
	if err := u.SetMode(mb.d, ModeFast1); err != nil {
		t.Fatal(err)
	}
	if got := u.Config(); got != (Config{Mode: ModeFast1, SPIHz: SPIHzMax}) {
		t.Fatalf("Config after SetMode = %+v, want ModeFast1 at 10 MHz", got)
	}
	blank, mark := boxRows(0, 0, 0, 0), boxRows(40, 100, 40, 24)
	if _, err := u.UpdateChanged(mb.boot, mb.d, blank, mark); err != nil {
		t.Fatal(err)
	}
	mb.w.cmds, mb.w.data = nil, nil
	if _, err := u.UpdateChanged(mb.boot, mb.d, mark, blank); err != nil {
		t.Fatal(err)
	}
	if got := phases(t, mb); !bytes.Equal(got, []byte{0x01, 0x01, 0x81, 0x41, 0x01}) {
		t.Fatalf("phases % X, want the 1-frame tables", got)
	}
	if mb.d.SPIHz() != SPIHzMax {
		t.Fatalf("SetMode changed the clock to %d", mb.d.SPIHz())
	}
}

// A Config that is refused changes nothing, whichever of its parts is wrong.
func TestConfigureRefusesAndKeepsTheOldConfig(t *testing.T) {
	mb := newModelBoard(t)
	var u FastUpdater
	good := Config{Mode: ModeFast2, SPIHz: SPIHzMax}
	if err := u.Configure(mb.d, good); err != nil {
		t.Fatal(err)
	}
	sets := len(mb.m.sets)
	if err := u.Configure(mb.d, Config{Mode: ModeFast1, SPIHz: 20_000_000}); !errors.Is(err, ErrSPIClock) {
		t.Fatalf("a 20 MHz Config = %v, want ErrSPIClock", err)
	}
	if err := u.Configure(mb.d, Config{Mode: Mode(200)}); !errors.Is(err, ErrMode) {
		t.Fatalf("an unknown mode = %v, want ErrMode", err)
	}
	if err := u.SetMode(mb.d, Mode(4)); !errors.Is(err, ErrMode) {
		t.Fatalf("SetMode(4) = %v, want ErrMode", err)
	}
	if u.Config() != good || mb.d.SPIHz() != SPIHzMax || len(mb.m.sets) != sets {
		t.Fatalf("a refused Configure changed Config to %+v, clock %d, bus sets %d (was %d)", u.Config(), mb.d.SPIHz(), len(mb.m.sets), sets)
	}
}

// The zero Config, and an updater nobody configured, are the path the demo
// has always used: ModeDefault at 4 MHz.
func TestZeroConfigIsTodaysPath(t *testing.T) {
	mb := newModelBoard(t)
	var u FastUpdater
	if u.Config() != (Config{}) {
		t.Fatalf("an unconfigured updater has Config %+v, want the zero Config", u.Config())
	}
	if err := u.Configure(mb.d, Config{}); err != nil || mb.d.SPIHz() != SPIHzDefault {
		t.Fatalf("Configure(zero) = %v, clock %d, want nil and 4 MHz", err, mb.d.SPIHz())
	}
}
