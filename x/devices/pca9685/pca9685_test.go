package pca9685

import (
	"bytes"
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// fakeBus records every write and answers every read with mode.
type fakeBus struct {
	writes [][]byte
	mode   byte
}

func (f *fakeBus) ReadRegister(uint8, uint8, []byte) error  { return nil }
func (f *fakeBus) WriteRegister(uint8, uint8, []byte) error { return nil }
func (f *fakeBus) Tx(_ uint16, w, r []byte) error {
	f.writes = append(f.writes, append([]byte(nil), w...))
	for i := range r {
		r[i] = f.mode
	}
	return nil
}

// The datasheet (PCA9685 Rev. 4, table 7) lays the registers out as LEDn_ON_L, LEDn_ON_H, LEDn_OFF_L, LEDn_OFF_H
// from 0x06 + 4n, with auto-increment: one write of four bytes after the first register address.
func TestSetPWMRawWritesOnThenOff(t *testing.T) {
	cases := []struct {
		channel uint8
		value   uint16
		invert  bool
		want    []byte
	}{
		{0, 2048, false, []byte{0x06, 0x00, 0x00, 0x00, 0x08}}, // ON = 0, OFF = 2048
		{5, 0x0123, false, []byte{0x1A, 0x00, 0x00, 0x23, 0x01}},
		{15, 4095, false, []byte{0x42, 0x00, 0x00, 0xFF, 0x0F}},
		{0, 0, true, []byte{0x06, 0x00, 0x00, 0xFF, 0x0F}}, // inverted: OFF = 4095 - value
	}
	for _, c := range cases {
		bus := &fakeBus{}
		if err := New(bus, 0).SetPWMRaw(c.channel, c.value, c.invert); err != nil {
			t.Fatal(err)
		}
		if len(bus.writes) != 1 || !bytes.Equal(bus.writes[0], c.want) {
			t.Errorf("channel %d value %#x invert %v: wrote % x, want % x", c.channel, c.value, c.invert, bus.writes, c.want)
		}
	}
}

// Datasheet section 7.3.5: prescale = round(25 MHz / (4096 * rate)) - 1; 200 Hz gives 30 (0x1E). The hardware holds
// 3 to 255 (1526 Hz to 24 Hz); a rate outside it must not wrap into a byte.
func TestSetFrequencyPrescale(t *testing.T) {
	bus := &fakeBus{}
	if err := New(bus, 0).SetFrequency(200); err != nil {
		t.Fatal(err)
	}
	var got []byte
	for _, w := range bus.writes {
		if len(w) == 2 && w[0] == Prescale {
			got = append(got, w[1])
		}
	}
	if !bytes.Equal(got, []byte{30}) {
		t.Errorf("prescale writes % x, want 1e", got)
	}
	for _, f := range []float32{0, -5, 1, 23, 2000, 1e6} {
		bus := &fakeBus{}
		if err := New(bus, 0).SetFrequency(f); !errors.Is(err, devices.ErrInvalidValue) || len(bus.writes) != 0 {
			t.Errorf("SetFrequency(%v) = %v with %d writes, want ErrInvalidValue and none", f, err, len(bus.writes))
		}
	}
}
