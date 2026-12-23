package rx5808

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// frame5658 is the frame that tunes 5658 MHz (Raceband 1): address 0x1, write bit, register 0x281D, LSB first.
const frame5658 = 0x1 | 1<<4 | 0x281D<<5 // 0x503B1

func TestSPIFrame(t *testing.T) {
	tests := []struct {
		name     string
		word     uint32
		bits     int
		msbFirst bool
		want     []byte
		bad      bool
	}{
		{"25-bit frame padded with 7 leading bits", frame5658, 25, false, []byte{0x80, 0xD8, 0x81, 0x02}, false},
		{"same frame bit-reversed for MSB-first controllers", frame5658, 25, true, []byte{0x01, 0x1B, 0x81, 0x40}, false},
		{"whole bytes sent as is", 0x1234, 16, false, []byte{0x34, 0x12}, false},
		{"bits above the frame dropped", 0xFFFF_1234, 16, false, []byte{0x34, 0x12}, false},
		{"32 bits", 0x0403_0201, 32, false, []byte{0x01, 0x02, 0x03, 0x04}, false},
		{"1 bit", 1, 1, false, []byte{0x00, 0x00, 0x00, 0x80}, false},
		{"0 bits", 1, 0, false, nil, true},
		{"33 bits", 1, 33, false, nil, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			buf, n, err := spiFrame(tt.word, tt.bits, tt.msbFirst)
			if tt.bad != (err != nil) {
				t.Fatalf("err = %v, want error: %v", err, tt.bad)
			}
			if tt.bad && !errors.Is(err, devices.ErrInvalidSize) {
				t.Fatalf("err = %v, want devices.ErrInvalidSize", err)
			}
			if got := buf[:n]; string(got) != string(tt.want) {
				t.Fatalf("frame = % x, want % x", got, tt.want)
			}
		})
	}
}

// The wire order check, independent of byte packing: unpack the bytes LSB first and the last 25 bits clocked must be the frame.
func TestSPIFrameLastBitsAreTheFrame(t *testing.T) {
	buf, n, _ := spiFrame(frame5658, 25, false)
	var wire []byte
	for i := range n {
		for b := range 8 {
			wire = append(wire, '0'+buf[i]>>b&1)
		}
	}
	if got, want := string(wire), "0000000"+"1000110111000000101000000"; got != want {
		t.Fatalf("wire = %s\n want %s", got, want)
	}
}

// fakeSPI records the bytes of each Tx.
type fakeSPI struct {
	sent [][]byte
	err  error
}

func (s *fakeSPI) Tx(w, r []byte) error {
	if s.err != nil {
		return s.err
	}
	s.sent = append(s.sent, append([]byte(nil), w...))
	return nil
}

func (s *fakeSPI) Transfer(b byte) (byte, error) { return 0, nil }

func TestSPIBusSendsOnePaddedTransfer(t *testing.T) {
	spi := &fakeSPI{}
	if err := NewSPI(spi, false).ShiftOut(frame5658, 25); err != nil {
		t.Fatal(err)
	}
	if len(spi.sent) != 1 || string(spi.sent[0]) != "\x80\xd8\x81\x02" {
		t.Fatalf("sent % x, want one transfer 80 d8 81 02", spi.sent)
	}
	spi = &fakeSPI{}
	if err := NewSPI(spi, true).ShiftOut(frame5658, 25); err != nil {
		t.Fatal(err)
	}
	if string(spi.sent[0]) != "\x01\x1b\x81\x40" {
		t.Fatalf("MSB-first bus sent % x, want 01 1b 81 40", spi.sent[0])
	}
	boom := errors.New("spi failed")
	if err := NewSPI(&fakeSPI{err: boom}, false).ShiftOut(frame5658, 25); !errors.Is(err, boom) {
		t.Fatalf("err = %v, want the bus error", err)
	}
}

func TestSPIAllocatesNothing(t *testing.T) {
	bus := NewSPI(&nullSPI{}, true)
	if n := testing.AllocsPerRun(100, func() { bus.ShiftOut(frame5658, 25) }); n != 0 {
		t.Fatalf("SPI ShiftOut: %v allocs", n)
	}
}

type nullSPI struct{}

func (nullSPI) Tx(w, r []byte) error          { return nil }
func (nullSPI) Transfer(b byte) (byte, error) { return 0, nil }
