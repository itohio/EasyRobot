package adns3080

import (
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
)

// A fake clock that only the driver's Delay advances: the bus and the pins take no time, so the time between two
// recorded events is exactly the delays the driver asked for between them.
type clock struct {
	now time.Duration
	ev  []event
}

type event struct {
	at   time.Duration
	what string // "cs low", "cs high", "xfer"
	b    byte   // the byte sent, for "xfer"
}

func (c *clock) Delay(d time.Duration)   { c.now += d }
func (c *clock) log(what string, b byte) { c.ev = append(c.ev, event{c.now, what, b}) }

type timedBus struct{ c *clock }

func (b timedBus) Tx(w, r []byte) error { return nil }
func (b timedBus) Transfer(x byte) (byte, error) {
	b.c.log("xfer", x)
	return 0, nil
}

type timedPin struct{ c *clock }

func (p timedPin) SetInterrupt(devices.PinChange, func(devices.Pin)) error { return nil }
func (p timedPin) Get() bool                                               { return false }
func (p timedPin) Set(bool)                                                {}
func (p timedPin) High()                                                   { p.c.log("cs high", 0) }
func (p timedPin) Low()                                                    { p.c.log("cs low", 0) }

func newTimed() (*Device, *clock) {
	c := &clock{}
	d := New(timedBus{c}, timedPin{c}, nil)
	d.Delay = c.Delay
	d.initialized = true
	return d, c
}

// mark returns the clock's event count, so a test can look only at the events after it.
func (c *clock) mark() int { return len(c.ev) }

// find returns the time of the n-th (from 0) event after from that is what (and, for "xfer", the byte b when withByte).
func (c *clock) find(t *testing.T, from int, what string, withByte bool, b byte, n int) time.Duration {
	t.Helper()
	for _, e := range c.ev[from:] {
		if e.what == what && (!withByte || e.b == b) {
			if n == 0 {
				return e.at
			}
			n--
		}
	}
	t.Fatalf("no such %s event (byte %#x) after event %d in %+v", what, b, from, c.ev[from:])
	return 0
}

func atLeast(t *testing.T, what string, got, want time.Duration) {
	t.Helper()
	if got < want {
		t.Errorf("%s: %v, the data sheet (p. 11) needs at least %v", what, got, want)
	}
}

// ADNS-3080 data sheet AV02-0366EN p. 11 (AC Electrical Specifications): tSRAD 50 µs from the read address to the data;
// tSRAD-MOT 75 µs for 0x02 Motion and 0x50 Motion_Burst; tSWW and tSWR 50 µs after a write; tSRW and tSRR 250 ns after
// a read; tBEXIT 4 µs of NCS high to end a burst.

func TestReadWaitsTSRADBetweenAddressAndData(t *testing.T) {
	d, c := newTimed()
	if _, err := d.Read8(RevisionID); err != nil {
		t.Fatal(err)
	}
	atLeast(t, "Read8(Revision_ID) address to data",
		c.find(t, 0, "xfer", false, 0, 1)-c.find(t, 0, "xfer", false, 0, 0), 50*time.Microsecond)
}

func TestMotionReadsWaitTSRADMOTBetweenAddressAndData(t *testing.T) {
	d, c := newTimed()
	if _, err := d.Read8(Motion); err != nil {
		t.Fatal(err)
	}
	atLeast(t, "Read8(Motion) address to data",
		c.find(t, 0, "xfer", false, 0, 1)-c.find(t, 0, "xfer", false, 0, 0), 75*time.Microsecond)

	d, c = newTimed()
	if _, err := d.ReadMotion(); err != nil {
		t.Fatal(err)
	}
	atLeast(t, "ReadMotion burst address to first data byte",
		c.find(t, 0, "xfer", false, 0, 1)-c.find(t, 0, "xfer", true, MotionBurst, 0), 75*time.Microsecond)
}

func TestWriteThenWriteWaitsTSWW(t *testing.T) {
	d, c := newTimed()
	if err := d.Write8(ConfigurationBits, 0x19); err != nil {
		t.Fatal(err)
	}
	m := c.mark()
	if err := d.Write8(ExtendedConfig, 0x01); err != nil {
		t.Fatal(err)
	}
	atLeast(t, "write data byte to the next write's address byte",
		c.find(t, m, "xfer", true, ExtendedConfig|0x80, 0)-c.find(t, 0, "xfer", true, 0x19, 0), 50*time.Microsecond)
}

func TestWriteThenReadWaitsTSWR(t *testing.T) {
	d, c := newTimed()
	if err := d.Write8(ConfigurationBits, 0x19); err != nil {
		t.Fatal(err)
	}
	if _, err := d.Read8(RevisionID); err != nil {
		t.Fatal(err)
	}
	atLeast(t, "write data byte to the next read's address byte",
		c.find(t, 0, "xfer", true, RevisionID, 0)-c.find(t, 0, "xfer", true, 0x19, 0), 50*time.Microsecond)

	d, c = newTimed()
	if err := d.Write8(ConfigurationBits, 0x19); err != nil {
		t.Fatal(err)
	}
	if _, err := d.ReadMotion(); err != nil {
		t.Fatal(err)
	}
	atLeast(t, "write data byte to the motion burst's address byte",
		c.find(t, 0, "xfer", true, MotionBurst, 0)-c.find(t, 0, "xfer", true, 0x19, 0), 50*time.Microsecond)
}

func TestReadThenAnyCommandWaitsTSRW(t *testing.T) {
	for _, next := range []struct {
		name string
		run  func(d *Device) error
		addr byte
	}{
		{"read", func(d *Device) error { _, err := d.Read8(RevisionID); return err }, RevisionID},
		{"write", func(d *Device) error { return d.Write8(ConfigurationBits, 0x19) }, ConfigurationBits | 0x80},
	} {
		d, c := newTimed()
		if _, err := d.Read8(ProductID); err != nil {
			t.Fatal(err)
		}
		m := c.mark()
		if err := next.run(d); err != nil {
			t.Fatal(err)
		}
		// the second transfer of Read8(ProductID) is its data byte
		atLeast(t, "read data byte to the next "+next.name+"'s address byte",
			c.find(t, m, "xfer", true, next.addr, 0)-c.find(t, 0, "xfer", false, 0, 1), 250*time.Nanosecond)
	}
}

func TestBurstEndsWithNCSHighForTBEXIT(t *testing.T) {
	d, c := newTimed()
	if _, err := d.ReadMotion(); err != nil {
		t.Fatal(err)
	}
	m := c.mark()
	if _, err := d.Read8(ProductID); err != nil {
		t.Fatal(err)
	}
	atLeast(t, "NCS high at the end of a motion burst to the next NCS low",
		c.find(t, m, "cs low", false, 0, 0)-c.find(t, 0, "cs high", false, 0, 0), 4*time.Microsecond)
}

// A frame capture is a write of Frame_Capture followed by a read of Pixel_Burst: tSWR before its address, tSRAD after.
// The bus answers 0, so the capture times out; the timing is what is looked at.
func TestFrameCaptureWaitsTSWRThenTSRAD(t *testing.T) {
	d, c := newTimed()
	if _, err := d.FrameCapture(make([]byte, PixelsX*PixelsY)); err != devices.ErrTimeout {
		t.Fatalf("FrameCapture on a bus that never starts a frame: %v, want ErrTimeout", err)
	}
	start := c.find(t, 0, "xfer", true, 0x83, 0)
	burst := c.find(t, 0, "xfer", true, PixelBurst, 0)
	atLeast(t, "Frame_Capture write data byte to the Pixel_Burst address byte", burst-start, 50*time.Microsecond)
	// the first pixel byte is the first transfer after the burst address
	var first time.Duration
	for i, e := range c.ev {
		if e.what == "xfer" && e.b == PixelBurst {
			first = c.ev[i+1].at
			break
		}
	}
	atLeast(t, "Pixel_Burst address to the first pixel", first-burst, 50*time.Microsecond)
}
