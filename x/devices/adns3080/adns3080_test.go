package adns3080

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// scriptSPI answers each Transfer with the next byte of reply (0 once it runs out) and records what was sent.
type scriptSPI struct {
	reply []byte
	sent  []byte
}

func (s *scriptSPI) Tx(w, r []byte) error { return nil }

func (s *scriptSPI) Transfer(b byte) (byte, error) {
	s.sent = append(s.sent, b)
	if len(s.reply) == 0 {
		return 0, nil
	}
	r := s.reply[0]
	s.reply = s.reply[1:]
	return r, nil
}

// constSPI answers every Transfer with the same byte.
type constSPI byte

func (c constSPI) Tx(w, r []byte) error        { return nil }
func (c constSPI) Transfer(byte) (byte, error) { return byte(c), nil }

type nopPin struct{}

func (nopPin) SetInterrupt(devices.PinChange, func(devices.Pin)) error { return nil }
func (nopPin) Get() bool                                               { return false }
func (nopPin) Set(bool)                                                {}
func (nopPin) High()                                                   {}
func (nopPin) Low()                                                    {}

func TestRead8ReturnsTheByteTheBusAnswers(t *testing.T) {
	// The first Transfer sends the address and its answer is not data; the second clocks the value out.
	bus := &scriptSPI{reply: []byte{0xAA, 0x5C}}
	d := New(bus, nopPin{}, nil)
	got, err := d.Read8(RevisionID)
	if err != nil {
		t.Fatalf("Read8: %v", err)
	}
	if got != 0x5C {
		t.Errorf("Read8 = %#x, want 0x5c (the byte the bus answered)", got)
	}
	if len(bus.sent) != 2 || bus.sent[0] != RevisionID {
		t.Errorf("sent %#v, want the address then a dummy byte", bus.sent)
	}
}

func TestConfigureChecksTheProductIDTheBusAnswers(t *testing.T) {
	if err := New(constSPI(ProductIDValue), nopPin{}, nil).Configure(true); err != nil {
		t.Errorf("Configure with a sensor answering %#x: %v", ProductIDValue, err)
	}
	if err := New(constSPI(0x00), nopPin{}, nil).Configure(true); !errors.Is(err, devices.ErrInvalidResponse) {
		t.Errorf("Configure with a sensor answering 0: %v, want ErrInvalidResponse", err)
	}
}

func TestReadMotionReturnsTheBurstBytes(t *testing.T) {
	// One answer for the burst command, then the six bytes ReadMotion clocks out.
	bus := &scriptSPI{reply: []byte{0xEE, 0x81, 0xFE, 0x03, 0x2A, 0x34, 0x12}}
	d := New(bus, nopPin{}, nil)
	d.initialized = true
	m, err := d.ReadMotion()
	if err != nil {
		t.Fatalf("ReadMotion: %v", err)
	}
	want := MotionData{Motion: 0x81, DeltaX: -2, DeltaY: 3, SQUAL: 0x2A, Shutter: 0x1234}
	if *m != want {
		t.Errorf("ReadMotion = %+v, want %+v", *m, want)
	}
}

func TestFrameCaptureReturnsThePixelsTheBusAnswers(t *testing.T) {
	// Two answers for the Write8 of the capture start, one for the burst command, then the flagged pixels:
	// bit 6 marks the first pixel, the low 6 bits are the value.
	reply := []byte{0, 0, 0}
	for i := 0; i < PixelsX*PixelsY; i++ {
		reply = append(reply, 0x40|byte(i%64))
	}
	d := New(&scriptSPI{reply: reply}, nopPin{}, nil)
	d.initialized = true
	data := make([]byte, PixelsX*PixelsY)
	n, err := d.FrameCapture(data)
	if err != nil {
		t.Fatalf("FrameCapture: %v", err)
	}
	if n != PixelsX*PixelsY {
		t.Fatalf("FrameCapture = %d pixels", n)
	}
	for i, got := range data {
		if want := byte(i%64) << 2; got != want {
			t.Fatalf("pixel %d = %#x, want %#x", i, got, want)
		}
	}
}
