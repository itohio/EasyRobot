package ssd1306

import (
	"errors"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/ssd1306/ssd1306test"
	"github.com/itohio/tinygui/fb"
)

// The first four tests are the pedal's sh1106_test.go, moved with the code (the same cases and assertions, on the new constructors).

// addrBus answers only at one address and records the writes it takes.
type addrBus struct {
	at     uint16
	writes [][]byte
	reads  int
}

func (b *addrBus) Tx(addr uint16, w, r []byte) error {
	if addr != b.at {
		return errors.New("nack")
	}
	if len(r) > 0 {
		b.reads++
	}
	if len(w) > 0 {
		b.writes = append(b.writes, append([]byte(nil), w...))
	}
	return nil
}
func (b *addrBus) ReadRegister(addr uint8, reg uint8, buf []byte) error  { return nil }
func (b *addrBus) WriteRegister(addr uint8, reg uint8, buf []byte) error { return nil }

func TestDetectFindsThePanelAtEitherAddress(t *testing.T) {
	for _, at := range []uint16{0x3C, 0x3D} {
		got, ok := Detect(&addrBus{at: at})
		if !ok || got != at {
			t.Errorf("panel at %#x: Detect = %#x, %v", at, got, ok)
		}
	}
	if got, ok := Detect(&addrBus{at: 0x50}); ok || got != Address {
		t.Errorf("no panel: Detect = %#x, %v, want the default and false", got, ok)
	}
}

func TestAPanelWritesToTheAddressItWasGiven(t *testing.T) {
	bus := &addrBus{at: 0x3D}
	d := New(bus, 0x3D)
	if err := d.Init(); err != nil || d.Errors() != 0 {
		t.Fatalf("init at 0x3D: %v, %d errors", err, d.Errors())
	}
}

func TestAnSH1106FrameSetsEachPageAndStartsAtColumn2(t *testing.T) {
	// The SH1106 has 132 columns of RAM and shows columns 2 to 129, and it has
	// no horizontal addressing: each page is addressed by 0xB0+page and the
	// column by 0x02 (low nibble) and 0x10 (high nibble).
	bus := &addrBus{at: Address}
	d, f := framed(t, bus, WithSH1106())
	bus.writes = nil
	f.SetPixel(0, 8, fb.Lit) // the pixel at (0, 8): page 1, column 0, bit 0
	d.Begin()
	for !d.Step() {
	}
	var pageCmds [][]byte
	data := 0
	for _, w := range bus.writes {
		switch w[0] {
		case cmdCtl:
			pageCmds = append(pageCmds, w)
		case dataCtl:
			data += len(w) - 1
		}
	}
	if len(pageCmds) != Height/8 {
		t.Fatalf("%d page commands, want %d: %x", len(pageCmds), Height/8, pageCmds)
	}
	for page, c := range pageCmds {
		if len(c) != 4 || c[1] != 0xB0|byte(page) || c[2] != 0x02 || c[3] != 0x10 {
			t.Errorf("page %d command = %x, want 00 b%x 02 10", page, c, page)
		}
	}
	if data != Width*pages {
		t.Errorf("%d data bytes, want %d", data, Width*pages)
	}
}

func TestAnSSD1306FrameStillUsesTheHorizontalWindow(t *testing.T) {
	bus := &addrBus{at: Address}
	d, _ := framed(t, bus)
	bus.writes = nil
	d.Begin()
	for !d.Step() {
	}
	if len(bus.writes) < 2 || bus.writes[0][1] != cmdColumns || bus.writes[1][1] != cmdPages {
		t.Fatalf("an SSD1306 frame starts with the column and page window: %x", bus.writes)
	}
}

// What the pedal's tests did not cover: the SH1106 through Paint, on a fake panel that has 132 columns, no window commands and shows columns
// 2 to 129.

func sh1106Displays(t testing.TB, bus devices.I2C) map[string]*Device {
	t.Helper()
	d, _ := framed(t, bus, WithSH1106())
	return map[string]*Device{"New": New(bus, Address, WithSH1106()), "NewWithBuffer": d}
}

func TestPicturesThroughBothConstructorsOnAnSH1106(t *testing.T) {
	want := expectedFrames(t)
	for name := range sh1106Displays(t, &ssd1306test.SH1106Panel{}) {
		var panel ssd1306test.SH1106Panel
		d := sh1106Displays(t, &panel)[name]
		for i, p := range pictures {
			if err := d.Paint(drawPicture(p)); err != nil {
				t.Fatal(name, p.name, err)
			}
			v := panel.Visible()
			diff(t, "SH1106 "+name+": "+p.name, v[:], want[i])
		}
	}
}

// each page of an SH1106 is one transaction, as on the SSD1306: its page and column commands, then the data.
func TestAnSH1106PageIsOneTransaction(t *testing.T) {
	bus := &countdownBus{}
	for name, d := range sh1106Displays(t, bus) {
		bus.writes = nil
		if err := d.Paint(func(c fb.Canvas) { c.SetPixel(3, 9, fb.Lit) }); err != nil {
			t.Fatal(err)
		}
		if len(bus.writes) != pages {
			t.Fatalf("%s: %d transactions, want %d", name, len(bus.writes), pages)
		}
		for p, w := range bus.writes {
			if len(w) != 6+1+Width || w[0] != coCmd || w[1] != 0xB0|byte(p) || w[2] != coCmd || w[3] != 0x02 || w[4] != coCmd || w[5] != 0x10 || w[6] != dataCtl {
				t.Errorf("%s: page %d starts %x, want 80 b%x 80 02 80 10 40", name, p, w[:7], p)
			}
		}
	}
}

func TestAnSH1106IsStartedWithItsOwnCommands(t *testing.T) {
	bus := &countdownBus{}
	d := New(bus, Address, WithSH1106())
	if d.Chip() != ChipSH1106 || d.Chip().String() != "SH1106" {
		t.Fatalf("chip %v", d.Chip())
	}
	if err := d.Configure(); err != nil {
		t.Fatal(err)
	}
	var dcdc, pump, horizontal, scroll bool
	for _, w := range bus.writes {
		switch {
		case w[1] == 0xAD && w[2] == 0x8B:
			dcdc = true
		case w[1] == 0x8D:
			pump = true
		case w[1] == 0x20:
			horizontal = true
		case w[1] == 0x2E:
			scroll = true
		}
	}
	if !dcdc || pump || horizontal || scroll {
		t.Errorf("DC-DC on %v, charge pump %v, horizontal addressing %v, scroll off %v: an SH1106 has the first only", dcdc, pump, horizontal, scroll)
	}
	if last := bus.writes[len(bus.writes)-1]; last[1] != cmdDisplayOn {
		t.Errorf("last write %x, want display on", last)
	}
	var ssd Device = *New(&countdownBus{}, Address)
	if ssd.Chip() != ChipSSD1306 || ssd.Chip().String() != "SSD1306" {
		t.Errorf("default chip %v", ssd.Chip())
	}
}

// Init goes on after a failed write and returns the first error; Configure stops at the first. Both count every failed write.
func TestInitRunsToTheEndAndConfigureStopsAtTheFirstError(t *testing.T) {
	for name, opts := range map[string][]Option{"SSD1306": nil, "SH1106": {WithSH1106()}} {
		full := &countdownBus{}
		New(full, Address, opts...).Init()
		all := len(full.writes)

		bus := &countdownBus{fail: 3}
		d := New(bus, Address, opts...)
		if err := d.Init(); err == nil {
			t.Fatalf("%s: Init hid the failures", name)
		}
		if len(bus.writes) != all || d.Errors() != 3 {
			t.Errorf("%s: Init sent %d of %d commands, counted %d errors, want all of them and 3", name, len(bus.writes), all, d.Errors())
		}

		bus = &countdownBus{fail: 3}
		d = New(bus, Address, opts...)
		if err := d.Configure(); err == nil {
			t.Fatalf("%s: Configure hid the failure", name)
		}
		if len(bus.writes) != 1 || d.Errors() != 1 {
			t.Errorf("%s: Configure sent %d commands, counted %d errors, want 1 and 1 (it stops)", name, len(bus.writes), d.Errors())
		}
	}
}

// Init and Configure send the same commands, but Configure's scroll-off, so the one table serves both.
func TestInitIsConfigureWithoutScrollOff(t *testing.T) {
	a, b := &countdownBus{}, &countdownBus{}
	New(a, Address).Configure()
	New(b, Address).Init()
	if len(a.writes) != len(b.writes)+1 {
		t.Fatalf("Configure sent %d commands, Init %d", len(a.writes), len(b.writes))
	}
	j := 0
	for _, w := range a.writes {
		if w[1] == 0x2E {
			continue
		}
		if string(w) != string(b.writes[j]) {
			t.Fatalf("command %d: Configure %x, Init %x", j, w, b.writes[j])
		}
		j++
	}
}

// A Keeper brings a display back: the panel goes away, a write fails, the Keeper looks, and when the panel answers the display's own Init
// runs on the panel and the picture can be sent again.
func TestAKeeperReinitialisesARealDisplay(t *testing.T) {
	for name, opts := range map[string][]Option{"SSD1306": nil, "SH1106": {WithSH1106()}} {
		bus := &flakyBus{}
		d := New(bus, Address, opts...)
		k := NewKeeper(d, 2*time.Second, 0)
		bus.away = true
		d.command(cmdDisplayOn) // a failed write
		var now time.Duration
		var lost, recovered bool
		for range 3000 {
			now += ms
			switch k.Tick(now) {
			case EventLost:
				lost = true
			case EventRecovered:
				t.Fatalf("%s: recovered while the panel was away", name)
			}
		}
		if !lost || !k.Down() {
			t.Fatalf("%s: lost %v, down %v", name, lost, k.Down())
		}
		bus.away = false
		bus.writes = 0
		for range 3000 {
			now += ms
			if k.Tick(now) == EventRecovered {
				recovered = true
			}
		}
		if !recovered || k.Down() {
			t.Fatalf("%s: recovered %v, down %v", name, recovered, k.Down())
		}
		if bus.writes < 14 { // the start-up commands went to the panel
			t.Errorf("%s: %d writes after the panel came back, want its start-up sequence", name, bus.writes)
		}
		if !d.Probe() {
			t.Errorf("%s: Probe false on a panel that answers", name)
		}
	}
}

var errNack = errors.New("nack")

// flakyBus is a bus whose panel can be away: writes and reads fail while it is.
type flakyBus struct {
	away   bool
	writes int
}

func (b *flakyBus) Tx(addr uint16, w, r []byte) error {
	if b.away {
		return errNack
	}
	if len(w) > 0 {
		b.writes++
	}
	return nil
}
func (b *flakyBus) ReadRegister(addr uint8, reg uint8, buf []byte) error  { return nil }
func (b *flakyBus) WriteRegister(addr uint8, reg uint8, buf []byte) error { return nil }

// After setup the Keeper's recovery makes no allocation: the loss, the probes, the display's own Init.
func TestKeeperRecoveryAllocsNothing(t *testing.T) {
	for name, opts := range map[string][]Option{"SSD1306": nil, "SH1106": {WithSH1106()}} {
		bus := &flakyBus{}
		d := New(bus, Address, opts...)
		k := NewKeeper(d, 2*time.Second, 0)
		var now time.Duration
		cycle := func() {
			bus.away = true
			d.command(cmdDisplayOn) // a write fails: the Keeper is told
			now += 3 * time.Second
			k.Tick(now) // lost
			now += 3 * time.Second
			k.Tick(now) // probes: away
			bus.away = false
			now += 3 * time.Second
			if k.Tick(now) != EventRecovered { // probes, answers, Init
				t.Fatal("no recovery")
			}
		}
		cycle()
		if n := testing.AllocsPerRun(20, cycle); n != 0 {
			t.Errorf("%s: a loss and a recovery allocate %v", name, n)
		}
	}
}

// Paint makes no allocation on an SH1106 either, with a frame or without.
func TestSH1106PaintAllocsPerRun(t *testing.T) {
	var panel ssd1306test.SH1106Panel
	draw := func(c fb.Canvas) {
		c.Fill(0, 0, Width, Height, fb.Dark)
		for x := range int16(Width) {
			c.SetPixel(x, x/2, fb.Lit)
		}
	}
	for name, d := range sh1106Displays(t, &panel) {
		if n := testing.AllocsPerRun(20, func() {
			if err := d.Paint(draw); err != nil {
				t.Fatal(err)
			}
		}); n != 0 {
			t.Errorf("%s: Paint allocates %v a call", name, n)
		}
	}
}

// The options leave the default display what it was: no chip option, the same page transactions as before.
func TestNoOptionIsTheSSD1306(t *testing.T) {
	a, b := &countdownBus{}, &countdownBus{}
	New(a, Address).Paint(func(c fb.Canvas) { c.SetPixel(5, 5, fb.Lit) })
	New(b, Address, func(*config) {}).Paint(func(c fb.Canvas) { c.SetPixel(5, 5, fb.Lit) })
	if len(a.writes) != pages || len(b.writes) != pages {
		t.Fatalf("%d and %d transactions", len(a.writes), len(b.writes))
	}
	for i := range a.writes {
		if string(a.writes[i]) != string(b.writes[i]) || len(a.writes[i]) != pageLen || a.writes[i][0] != coCmd || a.writes[i][1] != cmdColumns {
			t.Fatalf("page %d: %x", i, a.writes[i][:14])
		}
	}
}
