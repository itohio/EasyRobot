package uc8179

import (
	"bytes"
	"errors"
	"testing"
)

// The methods are the FastUpdater's, with the Device's Boot and Fast: the same
// stream for the same call.
func TestDeviceUpdatesAreTheFastUpdatersWithItsBootAndFast(t *testing.T) {
	run := func(viaDevice bool) (cmds []byte, low int) {
		_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
		w.lowAfter = map[byte]int{0x04: 300, 0x12: 297}
		var u FastUpdater
		d.Boot, d.Fast = &boot, &u
		w.cmds, w.data = nil, nil
		var err error
		if viaDevice {
			if err = d.Configure(Config{Mode: ModeFast2}); err != nil {
				t.Fatal(err)
			}
			low, err = d.Update(planeRow(3, 0, 300), planeRow(4, 100, 110))
			if err == nil {
				_, err = d.UpdateUI(planeRow(4, 100, 110), planeRow(5, 100, 110))
			}
			if err == nil {
				_, err = d.UpdateChanged(planeRow(5, 100, 110), planeRow(5, 100, 112))
			}
		} else {
			if err = u.Configure(d, Config{Mode: ModeFast2}); err != nil {
				t.Fatal(err)
			}
			low, err = u.Update(boot, d, planeRow(3, 0, 300), planeRow(4, 100, 110))
			if err == nil {
				_, err = u.UpdateUI(boot, d, planeRow(4, 100, 110), planeRow(5, 100, 110))
			}
			if err == nil {
				_, err = u.UpdateChanged(boot, d, planeRow(5, 100, 110), planeRow(5, 100, 112))
			}
		}
		if err != nil {
			t.Fatal(err)
		}
		return append([]byte(nil), w.cmds...), low
	}
	got, low := run(true)
	want, wantLow := run(false)
	if !bytes.Equal(got, want) || low != wantLow || len(got) == 0 {
		t.Fatalf("device calls: % X (low %d), FastUpdater calls: % X (low %d)", got, low, want, wantLow)
	}
}

func TestDeviceConfigAndModeAreTheUpdatersAndRefuseWhatItRefuses(t *testing.T) {
	d, _ := newDisplay(t, 0)
	var u FastUpdater
	d.Fast = &u
	if err := d.SetMode(ModeFast1); err != nil || d.Config().Mode != ModeFast1 || u.Config().Mode != ModeFast1 {
		t.Fatalf("SetMode(ModeFast1) = %v, config %+v", err, d.Config())
	}
	if err := d.SetMode(modeCount); !errors.Is(err, ErrMode) || d.Config().Mode != ModeFast1 {
		t.Fatalf("SetMode(unknown) = %v with mode %v, want ErrMode and no change", err, d.Config().Mode)
	}
	if x, y := d.Size(); x != 400 || y != 300 {
		t.Fatalf("Size = %d, %d", x, y)
	}
}

func TestDeviceWithoutBootOrFastRefusesTheUpdateMethods(t *testing.T) {
	d, w := newDisplay(t, 0)
	row := func(int, []byte) {}
	if _, err := d.Update(row, row); !errors.Is(err, ErrNoUpdater) {
		t.Fatalf("Update = %v", err)
	}
	if _, err := d.UpdateUI(row, row); !errors.Is(err, ErrNoUpdater) {
		t.Fatalf("UpdateUI = %v", err)
	}
	if _, err := d.UpdateChanged(row, row); !errors.Is(err, ErrNoUpdater) {
		t.Fatalf("UpdateChanged = %v", err)
	}
	if err := d.Configure(Config{}); !errors.Is(err, ErrNoUpdater) {
		t.Fatalf("Configure = %v", err)
	}
	if err := d.SetMode(ModeFast3); !errors.Is(err, ErrNoUpdater) {
		t.Fatalf("SetMode = %v", err)
	}
	if err := d.GreyRefresh()(nil, row, row); !errors.Is(err, ErrNoUpdater) {
		t.Fatalf("GreyRefresh = %v", err)
	}
	d.ResetUpdates()
	if len(w.cmds) != 0 {
		t.Fatalf("a refused call sent % X", w.cmds)
	}
}
