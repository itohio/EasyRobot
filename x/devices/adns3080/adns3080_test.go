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
	// One answer for the burst command, then the seven bytes the data sheet gives for Motion_Burst (p. 18, p. 38):
	// Motion, Delta_X, Delta_Y, SQUAL, Shutter_Upper, Shutter_Lower, Maximum_Pixel.
	bus := &scriptSPI{reply: []byte{0xEE, 0x81, 0xFE, 0x03, 0x2A, 0x12, 0x34, 0x3F}}
	d := New(bus, nopPin{}, nil)
	d.initialized = true
	m, err := d.ReadMotion()
	if err != nil {
		t.Fatalf("ReadMotion: %v", err)
	}
	want := MotionData{Motion: 0x81, DeltaX: -2, DeltaY: 3, SQUAL: 0x2A, Shutter: 0x1234, MaxPixel: 0x3F}
	if *m != want {
		t.Errorf("ReadMotion = %+v, want %+v", *m, want)
	}
	if len(bus.sent) != 8 || bus.sent[0] != MotionBurst {
		t.Errorf("sent %#v, want MotionBurst then seven clocked bytes", bus.sent)
	}
}

// The register map of the ADNS-3080 data sheet (Avago AV02-0366EN, 3 Dec 2009), p. 23, "Registers" table.
func TestRegisterAddressesMatchTheDataSheet(t *testing.T) {
	for _, r := range []struct {
		name      string
		got, want int
	}{
		{"Product_ID", ProductID, 0x00},
		{"Revision_ID", RevisionID, 0x01},
		{"Motion", Motion, 0x02},
		{"Delta_X", DeltaX, 0x03},
		{"Delta_Y", DeltaY, 0x04},
		{"SQUAL", SQUAL, 0x05},
		{"Pixel_Sum", PixelSum, 0x06},
		{"Maximum_Pixel", MaximumPixel, 0x07},
		{"Configuration_bits", ConfigurationBits, 0x0A},
		{"Extended_Config", ExtendedConfig, 0x0B},
		{"Data_Out_Lower", DataOutLower, 0x0C},
		{"Data_Out_Upper", DataOutUpper, 0x0D},
		{"Shutter_Lower", ShutterLower, 0x0E},
		{"Shutter_Upper", ShutterUpper, 0x0F},
		{"Frame_Period_Lower", FramePeriodLower, 0x10},
		{"Frame_Period_Upper", FramePeriodUpper, 0x11},
		{"Motion_Clear", MotionClear, 0x12},
		{"Frame_Capture", FrameCapture, 0x13},
		{"SROM_Enable", SROMEnable, 0x14},
		{"Frame_Period_Max_Bound_Lower", FramePeriodMaxBoundLower, 0x19},
		{"Frame_Period_Max_Bound_Upper", FramePeriodMaxBoundUpper, 0x1A},
		{"Frame_Period_Min_Bound_Lower", FramePeriodMinBoundLower, 0x1B},
		{"Frame_Period_Min_Bound_Upper", FramePeriodMinBoundUpper, 0x1C},
		{"Shutter_Max_Bound_Lower", ShutterMaxBoundLower, 0x1D},
		{"Shutter_Max_Bound_Upper", ShutterMaxBoundUpper, 0x1E},
		{"SROM_ID", SROMID, 0x1F},
		{"Observation", Observation, 0x3D},
		{"Inverse_Product_ID", InverseProductID, 0x3F},
		{"Pixel_Burst", PixelBurst, 0x40},
		{"Motion_Burst", MotionBurst, 0x50},
		{"SROM_Load", SROMLoad, 0x60},
		{"Product_ID value", ProductIDValue, 0x17},
	} {
		if r.got != r.want {
			t.Errorf("%s = %#x, data sheet says %#x", r.name, r.got, r.want)
		}
	}
}

func TestShutterMaxBoundRegistersAreAddressedApart(t *testing.T) {
	// The address byte the driver puts on the bus for each of the two registers (data sheet p. 36: 0x1D and 0x1E).
	for _, c := range []struct {
		name  string
		reg   uint8
		write byte
	}{
		{"Lower", ShutterMaxBoundLower, 0x9D},
		{"Upper", ShutterMaxBoundUpper, 0x9E},
	} {
		bus := &scriptSPI{}
		if err := New(bus, nopPin{}, nil).Write8(c.reg, 0x5A); err != nil {
			t.Fatalf("Write8 %s: %v", c.name, err)
		}
		if len(bus.sent) != 2 || bus.sent[0] != c.write || bus.sent[1] != 0x5A {
			t.Errorf("Write8(Shutter_Max_Bound_%s) sent %#v, want [%#x 0x5a]", c.name, bus.sent, c.write)
		}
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
