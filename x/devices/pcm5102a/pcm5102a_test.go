package pcm5102a

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/i2s"
)

type linesFake struct {
	rx    []i2s.RXLine
	tx    []i2s.TXLine
	txErr error
}

func (l *linesFake) SetRX(r i2s.RXLine) error { l.rx = append(l.rx, r); return nil }
func (l *linesFake) SetTX(t i2s.TXLine) error { l.tx = append(l.tx, t); return l.txErr }

// The chip owns its pin and says what it needs: its framing, and no master clock.
func TestNewDeclaresThePinAndTheFormatAndNoMasterClock(t *testing.T) {
	for _, f := range []i2s.Format{i2s.Philips, i2s.LeftJustified} {
		var port linesFake
		dac, err := New(&port, Config{DIN: 12, Format: f})
		if err != nil {
			t.Fatal(err)
		}
		want := i2s.TXLine{Pin: 12, Format: f}
		if len(port.tx) != 1 || port.tx[0] != want || len(port.rx) != 0 {
			t.Errorf("format %v: declared tx %+v rx %+v, want one tx %+v", f, port.tx, port.rx, want)
		}
		if dac.Format() != f {
			t.Errorf("Format() = %v, want %v", dac.Format(), f)
		}
	}
}

// FMT low is I2S, FMT high is left-justified; the other straps are fixed.
func TestStrapsFollowTheFormat(t *testing.T) {
	var port linesFake
	ph, _ := New(&port, Config{DIN: 12})
	lj, _ := New(&port, Config{DIN: 12, Format: i2s.LeftJustified})
	if s := ph.Straps(); s != (Straps{XSMT: true}) {
		t.Errorf("I2S straps %+v", s)
	}
	if s := lj.Straps(); s != (Straps{FMT: true, XSMT: true}) {
		t.Errorf("left-justified straps %+v", s)
	}
	if got, want := ph.Straps().String(), "FMT=0 SCK=0 XSMT=1 FLT=0 DEMP=0"; got != want {
		t.Errorf("String() = %q, want %q", got, want)
	}
}

func TestNewRefusesWhatTheChipCannotDo(t *testing.T) {
	var port linesFake
	if _, err := New(&port, Config{DIN: i2s.NoPin}); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("no pin: %v", err)
	}
	if _, err := New(&port, Config{DIN: 12, Format: 9}); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("unknown format: %v", err)
	}
	if len(port.tx) != 0 {
		t.Errorf("a refused configuration still declared a line: %+v", port.tx)
	}
	port.txErr = devices.ErrInvalidState
	if _, err := New(&port, Config{DIN: 12}); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("peripheral refusal: %v", err)
	}
}
