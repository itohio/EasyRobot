package ssd1306

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/ssd1306/ssd1306test"
	"github.com/itohio/tinygui/fb"
)

// The first five tests are the pedal's panel_test.go, moved with the code: the same cases and assertions, on a display that holds its
// frame (NewWithBuffer) and sends it with Begin and Step.

// countdownBus records each I2C write; it fails the next fail writes.
type countdownBus struct {
	writes [][]byte
	fail   int
}

func (b *countdownBus) Tx(addr uint16, w, r []byte) error {
	if addr != Address {
		return errors.New("wrong address")
	}
	b.writes = append(b.writes, append([]byte(nil), w...))
	if b.fail > 0 {
		b.fail--
		return errors.New("nack")
	}
	return nil
}
func (b *countdownBus) ReadRegister(addr uint8, reg uint8, buf []byte) error  { return nil }
func (b *countdownBus) WriteRegister(addr uint8, reg uint8, buf []byte) error { return nil }

// framed is a display with a frame on bus, and the frame.
func framed(t testing.TB, bus devices.I2C, opts ...Option) (*Device, *fb.Mono) {
	t.Helper()
	f := fb.NewMono(Width, Height, fb.Pages)
	d, err := NewWithBuffer(bus, Address, f, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return d, f
}

// litEvery is a frame with a lit pixel at each (x, y) with x+y even.
func litEvery(f *fb.Mono) {
	for y := range Height {
		for x := range Width {
			if (x+y)%2 == 0 {
				f.SetPixel(int16(x), int16(y), fb.Lit)
			}
		}
	}
}

func TestFrameIsSentInOrderInChunks(t *testing.T) {
	bus := &countdownBus{}
	d, f := framed(t, bus)
	litEvery(f)
	if err := d.Begin(); err != nil {
		t.Fatal(err)
	}
	chunks := 0
	for !d.Step() {
		chunks++
	}
	chunks++
	if chunks != Width*pages/ChunkLen {
		t.Fatalf("frame took %d chunks, want %d", chunks, Width*pages/ChunkLen)
	}
	// Data bytes, in order, prefixed by the data control byte each chunk.
	var got []byte
	for _, w := range bus.writes {
		if len(w) == 0 {
			t.Fatal("empty write")
		}
		if w[0] == dataCtl {
			if len(w) != 1+ChunkLen {
				t.Fatalf("a chunk write of %d bytes, want %d", len(w), 1+ChunkLen)
			}
			got = append(got, w[1:]...)
		}
	}
	want := f.Bytes()
	if len(got) != Width*pages {
		t.Fatalf("sent %d data bytes, want %d", len(got), Width*pages)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("data byte %d = %#02x, want %#02x", i, got[i], want[i])
		}
	}
}

func TestFrameSetsTheAddressWindowFirst(t *testing.T) {
	bus := &countdownBus{}
	d, f := framed(t, bus)
	litEvery(f)
	d.Begin()
	if len(bus.writes) < 2 {
		t.Fatalf("Begin made %d writes, want the column and the page window", len(bus.writes))
	}
	first := bus.writes[0]
	if first[0] != cmdCtl || len(first) < 2 || first[1] != cmdColumns {
		t.Fatalf("first write %x, want a column address command", first)
	}
}

func TestBlockedBusIsCountedNotFatal(t *testing.T) {
	bus := &countdownBus{fail: 3}
	d, f := framed(t, bus)
	litEvery(f)
	d.Begin()
	done := false
	for range Width * pages { // more steps than the frame needs
		if d.Step() {
			done = true
			break
		}
	}
	if !done {
		t.Fatal("a failing bus stopped the frame instead of finishing it")
	}
	if d.Errors() == 0 {
		t.Fatal("failed writes were not counted")
	}
}

func TestStepDoesNothingWhenIdle(t *testing.T) {
	bus := &countdownBus{}
	d, _ := framed(t, bus)
	if !d.Step() {
		t.Fatal("an idle display should report nothing to send")
	}
	if len(bus.writes) != 0 {
		t.Fatalf("idle display wrote %d times", len(bus.writes))
	}
}

func TestInitSendsTheSetupCommands(t *testing.T) {
	bus := &countdownBus{}
	d := New(bus, Address)
	if err := d.Init(); err != nil {
		t.Fatal(err)
	}
	if len(bus.writes) == 0 || bus.writes[0][0] != cmdCtl {
		t.Fatal("init did not send commands")
	}
	last := bus.writes[len(bus.writes)-1]
	if last[len(last)-1] != cmdDisplayOn {
		t.Fatalf("init does not end with display on: %x", last)
	}
}

// What the pedal's tests did not cover.

func TestBeginNeedsAFrame(t *testing.T) {
	bus := &countdownBus{}
	d := New(bus, Address)
	if err := d.Begin(); !errors.Is(err, devices.ErrInvalidValue) {
		t.Fatalf("Begin on a display without a frame: %v, want devices.ErrInvalidValue", err)
	}
	if !d.Step() || len(bus.writes) != 0 {
		t.Fatalf("a refused Begin started a frame: %d writes", len(bus.writes))
	}
}

// the 20 pictures, sent in chunks, leave the RAM the frame-buffer driver left, on both chips; so does Paint, and a Paint after a chunked frame
// (they share the page buffer) is still right.
func TestPicturesThroughChunksLeaveTheCapturedRAM(t *testing.T) {
	want := expectedFrames(t)
	for _, chip := range []struct {
		name string
		opts []Option
		ram  func() (devices.I2C, func() []byte)
	}{
		{"SSD1306", nil, func() (devices.I2C, func() []byte) {
			var p ssd1306test.Panel
			return &p, func() []byte { return p.RAM[:] }
		}},
		{"SH1106", []Option{WithSH1106()}, func() (devices.I2C, func() []byte) {
			var p ssd1306test.SH1106Panel
			return &p, func() []byte { v := p.Visible(); return v[:] }
		}},
	} {
		bus, ram := chip.ram()
		d, f := framed(t, bus, chip.opts...)
		for i, p := range pictures {
			drawPicture(p)(f)
			if err := d.Begin(); err != nil {
				t.Fatal(chip.name, p.name, err)
			}
			for !d.Step() {
			}
			diff(t, chip.name+" chunks: "+p.name, ram(), want[i])
			if i%7 == 3 { // a Paint between two chunked frames
				if err := d.Paint(drawPicture(pictures[(i+5)%len(pictures)])); err != nil {
					t.Fatal(chip.name, err)
				}
				diff(t, chip.name+" paint after chunks: "+p.name, ram(), want[(i+5)%len(pictures)])
			}
		}
		if d.Errors() != 0 {
			t.Errorf("%s: %d bus errors", chip.name, d.Errors())
		}
	}
}

// a chunk is one write of ChunkLen columns and one frame is a whole number of them, on any chunk size the code is built with.
func TestChunkLenDividesAPage(t *testing.T) {
	if Width%ChunkLen != 0 || ChunkLen > Width {
		t.Fatalf("ChunkLen %d does not divide a page of %d columns", ChunkLen, Width)
	}
}

// Begin, Step and the page writes allocate nothing, on either chip.
func TestChunksAllocNothing(t *testing.T) {
	for name, opts := range map[string][]Option{"SSD1306": nil, "SH1106": {WithSH1106()}} {
		var p ssd1306test.Panel
		var q ssd1306test.SH1106Panel
		bus := devices.I2C(&p)
		if name == "SH1106" {
			bus = &q
		}
		d, f := framed(t, bus, opts...)
		litEvery(f)
		if n := testing.AllocsPerRun(20, func() {
			d.Begin()
			for !d.Step() {
			}
		}); n != 0 {
			t.Errorf("%s: a chunked frame allocates %v", name, n)
		}
	}
}
