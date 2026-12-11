package pcm1802

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/i2s"
)

type linesFake struct {
	rx    []i2s.RXLine
	tx    []i2s.TXLine
	rxErr error
}

func (l *linesFake) SetRX(r i2s.RXLine) error { l.rx = append(l.rx, r); return l.rxErr }
func (l *linesFake) SetTX(t i2s.TXLine) error { l.tx = append(l.tx, t); return nil }

// The chip owns its pins and says what it needs: a 256 fs master clock on its pin, and the framing its straps select.
func TestNewDeclaresThePinTheFormatAndTheMasterClock(t *testing.T) {
	for _, f := range []i2s.Format{i2s.LeftJustified, i2s.Philips} {
		var port linesFake
		adc, err := New(&port, Config{DOUT: 13, MCLK: 14, Format: f})
		if err != nil {
			t.Fatal(err)
		}
		want := i2s.RXLine{Pin: 13, Format: f, MCLK: i2s.MCLKRatio, MCLKPin: 14}
		if len(port.rx) != 1 || port.rx[0] != want || len(port.tx) != 0 {
			t.Errorf("format %v: declared rx %+v tx %+v, want one rx %+v", f, port.rx, port.tx, want)
		}
		if adc.Format() != f {
			t.Errorf("Format() = %v, want %v", adc.Format(), f)
		}
	}
}

// The straps follow the format: FMT0 low is left-justified, FMT0 high is I2S; the rest is fixed.
func TestStrapsFollowTheFormat(t *testing.T) {
	var port linesFake
	lj, _ := New(&port, Config{DOUT: 13, MCLK: 14, Format: i2s.LeftJustified})
	ph, _ := New(&port, Config{DOUT: 13, MCLK: 14, Format: i2s.Philips})
	if s := lj.Straps(); s != (Straps{FSYNC: true, PDWN: true}) {
		t.Errorf("left-justified straps %+v", s)
	}
	if s := ph.Straps(); s != (Straps{FMT0: true, FSYNC: true, PDWN: true}) {
		t.Errorf("I2S straps %+v", s)
	}
	if got, want := lj.Straps().String(), "MODE1:0=00 FMT1:0=00 OSR=0 BYPAS=0 FSYNC=1 PDWN=1"; got != want {
		t.Errorf("String() = %q, want %q", got, want)
	}
}

func TestNewRefusesWhatTheChipCannotDo(t *testing.T) {
	var port linesFake
	if _, err := New(&port, Config{DOUT: i2s.NoPin, MCLK: 14}); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("no data pin: %v", err)
	}
	if _, err := New(&port, Config{DOUT: 13, MCLK: i2s.NoPin}); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("no master clock pin: %v", err)
	}
	if _, err := New(&port, Config{DOUT: 13, MCLK: 14, Format: 7}); !errors.Is(err, devices.ErrInvalidValue) {
		t.Errorf("unknown format: %v", err)
	}
	if len(port.rx) != 0 {
		t.Errorf("a refused configuration still declared a line: %+v", port.rx)
	}
	// the peripheral's refusal reaches the caller
	port.rxErr = devices.ErrInvalidState
	if _, err := New(&port, Config{DOUT: 13, MCLK: 14}); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("peripheral refusal: %v", err)
	}
}
