package rx5808

import (
	"errors"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// frameFor builds the expected write frame from the datasheet formula, not from Register or Frame.
func frameFor(f int) uint32 {
	t := uint32((f - 479) / 2)
	reg := (t/32)<<7 | t%32
	return 0x01 | 1<<4 | reg<<5
}

func TestRegisterAndFrame(t *testing.T) {
	for _, f := range []int{5658, 5800, 5917, 5362, 5945} {
		word, bits := Frame(Register(f))
		if bits != 25 {
			t.Fatalf("%d MHz: bits = %d, want 25", f, bits)
		}
		if want := frameFor(f); word != want {
			t.Errorf("%d MHz: word = %#x, want %#x", f, word, want)
		}
		if word>>25 != 0 {
			t.Errorf("%d MHz: word %#x wider than 25 bits", f, word)
		}
	}
	// Hand-checked: 5658 MHz gives t=2589, N=80, A=29, reg=0x281D; frame=0x281D<<5|0x10|0x01.
	if reg := Register(5658); reg != 0x281D {
		t.Errorf("Register(5658) = %#x, want 0x281d", reg)
	}
	if word, _ := Frame(0x281D); word != 0x503B1 {
		t.Errorf("Frame(0x281d) = %#x, want 0x503b1", word)
	}
}

func TestBandLookup(t *testing.T) {
	tests := []struct {
		band string
		ch   int
		want int
		ok   bool
	}{
		{"R", 1, 5658, true},
		{"R", 8, 5917, true},
		{"F", 4, 5800, true},
		{"A", 1, 5865, true},
		{"L", 1, 5362, true},
		{"E", 8, 5945, true},
		{"R", 0, 0, false},
		{"R", 9, 0, false},
		{"X", 1, 0, false},
		{"r", 1, 0, false},
	}
	for _, tt := range tests {
		got, ok := Frequency(tt.band, tt.ch)
		if got != tt.want || ok != tt.ok {
			t.Errorf("Frequency(%q, %d) = %d, %v; want %d, %v", tt.band, tt.ch, got, ok, tt.want, tt.ok)
		}
	}
	bands := Bands()
	if len(bands) != 6 {
		t.Fatalf("%d bands, want 6", len(bands))
	}
	for i, id := range []string{"A", "B", "E", "F", "R", "L"} {
		if bands[i].ID != id {
			t.Errorf("band %d = %q, want %q (contract order A, B, E, F, R, L)", i, bands[i].ID, id)
		}
		for c, f := range bands[i].FrequenciesMHz {
			if f < MinFrequencyMHz || f > MaxFrequencyMHz {
				t.Errorf("band %s channel %d: %d MHz outside %d-%d", id, c+1, f, MinFrequencyMHz, MaxFrequencyMHz)
			}
		}
	}
}

// fakeBus records the frames sent to it.
type fakeBus struct {
	words []uint32
	bits  []int
	err   error
}

func (b *fakeBus) ShiftOut(word uint32, bits int) error {
	if b.err != nil {
		return b.err
	}
	b.words, b.bits = append(b.words, word), append(b.bits, bits)
	return nil
}

func TestSetChannelWritesTheBandFrequency(t *testing.T) {
	bus := &fakeBus{}
	d := New(bus, nil)
	if err := d.SetChannel("R", 8); err != nil {
		t.Fatal(err)
	}
	if len(bus.words) != 1 || bus.bits[0] != 25 || bus.words[0] != frameFor(5917) {
		t.Fatalf("frames = %#x bits %v, want one 25-bit frame %#x (Raceband 8, 5917 MHz)", bus.words, bus.bits, frameFor(5917))
	}
	if d.Frequency() != 5917 {
		t.Errorf("Frequency() = %d, want 5917", d.Frequency())
	}
}

func TestConstructorTouchesNoHardware(t *testing.T) {
	bus := &fakeBus{}
	New(bus, nil)
	if len(bus.words) != 0 {
		t.Fatalf("New wrote %#x", bus.words)
	}
}

func TestInvalidTuningWritesNothingAndWrapsInvalidValue(t *testing.T) {
	bus := &fakeBus{}
	d := New(bus, nil)
	for _, bad := range []func() error{
		func() error { return d.SetFrequency(MinFrequencyMHz - 1) },
		func() error { return d.SetFrequency(MaxFrequencyMHz + 1) },
		func() error { return d.SetChannel("X", 1) },
		func() error { return d.SetChannel("R", 0) },
		func() error { return d.SetChannel("R", 9) },
	} {
		err := bad()
		if !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("error %v does not wrap devices.ErrInvalidValue", err)
		}
		if err != nil && !strings.Contains(err.Error(), "rx5808") {
			t.Errorf("error %q does not name the device", err)
		}
	}
	if len(bus.words) != 0 {
		t.Fatalf("an invalid tuning wrote %#x", bus.words)
	}
	if d.Frequency() != 0 {
		t.Errorf("Frequency() = %d after only failures, want 0", d.Frequency())
	}
}

func TestBusFailureIsReturnedAndKeepsTheLastFrequency(t *testing.T) {
	bus := &fakeBus{}
	d := New(bus, nil)
	if err := d.SetFrequency(5800); err != nil {
		t.Fatal(err)
	}
	boom := errors.New("line failed")
	bus.err = boom
	if err := d.SetFrequency(5917); !errors.Is(err, boom) {
		t.Fatalf("err = %v, want the bus error", err)
	}
	if d.Frequency() != 5800 {
		t.Errorf("Frequency() = %d after a failed write, want the last one written, 5800", d.Frequency())
	}
}

type fakeRSSI struct {
	v   uint16
	err error
}

func (r fakeRSSI) Read() (uint16, error) { return r.v, r.err }

func TestRSSIWithAReader(t *testing.T) {
	d := New(&fakeBus{}, fakeRSSI{v: 1234})
	got, err := d.RSSI()
	if err != nil || got != 1234 {
		t.Fatalf("RSSI() = %d, %v; want 1234, nil", got, err)
	}
	boom := errors.New("adc failed")
	d = New(&fakeBus{}, fakeRSSI{err: boom})
	if _, err := d.RSSI(); !errors.Is(err, boom) {
		t.Fatalf("err = %v, want the reader's error", err)
	}
}

func TestRSSIWithoutAReaderIsNotSupported(t *testing.T) {
	d := New(&fakeBus{}, nil)
	if _, err := d.RSSI(); !errors.Is(err, devices.ErrNotSupported) {
		t.Fatalf("err = %v, want devices.ErrNotSupported", err)
	}
}

func TestSetFrequencyAllocatesNothing(t *testing.T) {
	d := New(&nullBus{}, nil)
	if n := testing.AllocsPerRun(100, func() { d.SetFrequency(5800) }); n != 0 {
		t.Fatalf("SetFrequency: %v allocs", n)
	}
}

type nullBus struct{}

func (nullBus) ShiftOut(uint32, int) error { return nil }
