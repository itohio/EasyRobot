package rx

import (
	"bytes"
	"context"
	"io"
	"sync"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices/crsf"
)

// fakeClock is a manual clock: Advance moves Now and wakes the watchdog.
type fakeClock struct {
	mu   sync.Mutex
	now  time.Time
	tick chan time.Time
}

func newFakeClock() *fakeClock {
	return &fakeClock{now: time.Unix(1_700_000_000, 0), tick: make(chan time.Time, 1)}
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) NewTicker(time.Duration) (<-chan time.Time, func()) { return c.tick, func() {} }

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	c.now = c.now.Add(d)
	now := c.now
	c.mu.Unlock()
	select {
	case c.tick <- now:
	default:
	}
}

// syncBuf is a goroutine-safe bytes.Buffer.
type syncBuf struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuf) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuf) Bytes() []byte {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]byte(nil), s.b.Bytes()...)
}

func marshal(t testing.TB, f *crsf.Frame) []byte {
	t.Helper()
	var b [crsf.MaxFrameSize]byte
	n, err := f.Marshal(b[:])
	if err != nil {
		t.Fatal(err)
	}
	return append([]byte(nil), b[:n]...)
}

func rcFrame(t testing.TB, ch0 uint16) []byte {
	t.Helper()
	return marshal(t, crsf.EncodeChannels(&crsf.Channels{Ch: [crsf.NumChannels]uint16{ch0, 992}}))
}

func linkFrame(t testing.TB) []byte {
	return marshal(t, crsf.EncodeLinkStats(&crsf.LinkStatistics{UplinkRSSI1: -61, UplinkQuality: 100, UplinkSNR: 9}))
}

func linkRXFrame(t testing.TB) []byte {
	return marshal(t, crsf.EncodeLinkStatsRX(&crsf.LinkStatsRX{RSSIDB: -90, RSSIPercent: 55, LinkQuality: 87, SNR: 4, RFPower: 3}))
}

func waitFor[T any](t *testing.T, ch <-chan T, what string) T {
	t.Helper()
	select {
	case v := <-ch:
		return v
	case <-time.After(5 * time.Second): // guard only; a healthy run never waits
		t.Fatalf("timed out waiting for %s", what)
		panic("unreachable")
	}
}

// chunkReader returns the chunks in order, never mixing two chunks in one
// Read (a chunk longer than the buffer takes several Reads), then io.EOF.
type chunkReader struct{ chunks [][]byte }

func (r *chunkReader) Read(p []byte) (int, error) {
	if len(r.chunks) == 0 {
		return 0, io.EOF
	}
	n := copy(p, r.chunks[0])
	if r.chunks[0] = r.chunks[0][n:]; len(r.chunks[0]) == 0 {
		r.chunks = r.chunks[1:]
	}
	return n, nil
}

func TestFailsafeFlipsOnSilentLinkAndClearsOnFirstFrame(t *testing.T) {
	pr, pw := io.Pipe()
	defer pw.Close()
	clock := newFakeClock()
	d := New(context.Background(), pr, nil, WithClock(clock), WithFailsafeTimeout(time.Second))
	got := make(chan bool, 4)
	d.OnFailsafe(func(active bool) { got <- active })
	rc := make(chan struct{}, 4)
	d.OnChannels(func(*crsf.Channels) { rc <- struct{}{} })
	d.Start()

	go pw.Write(rcFrame(t, 172))
	waitFor(t, rc, "first channels")
	if d.IsFailsafe() {
		t.Fatal("failsafe right after a frame")
	}
	clock.Advance(900 * time.Millisecond)
	if d.IsFailsafe() {
		t.Fatal("failsafe before the timeout")
	}
	clock.Advance(200 * time.Millisecond) // 1.1 s of silence; the reader never returned
	if !d.IsFailsafe() {
		t.Fatal("silent link for 1.1 s did not set failsafe")
	}
	if v := waitFor(t, got, "failsafe callback"); !v {
		t.Fatal("first failsafe callback was false")
	}

	go pw.Write(rcFrame(t, 992))
	waitFor(t, rc, "channels after failsafe")
	if d.IsFailsafe() {
		t.Fatal("failsafe not cleared by a valid RC frame")
	}
	if v := waitFor(t, got, "failsafe cleared callback"); v {
		t.Fatal("second failsafe callback was true")
	}
	select {
	case v := <-got:
		t.Fatalf("extra failsafe callback %v", v)
	default:
	}
}

func TestFailsafeWatchdogFiresWithoutAnyoneAskingOrReading(t *testing.T) {
	pr, pw := io.Pipe()
	defer pw.Close()
	clock := newFakeClock()
	d := New(context.Background(), pr, nil, WithClock(clock), WithFailsafeTimeout(time.Second))
	got := make(chan bool, 2)
	d.OnFailsafe(func(active bool) { got <- active })
	d.Start()
	clock.Advance(1500 * time.Millisecond)
	if v := waitFor(t, got, "failsafe callback from the watchdog"); !v {
		t.Fatal("callback was false")
	}
}

func TestLinkStatsRXReachesItsOwnCallback(t *testing.T) {
	var data []byte
	data = append(data, linkFrame(t)...)
	data = append(data, linkRXFrame(t)...)
	d := New(context.Background(), &chunkReader{chunks: [][]byte{data}}, nil)
	var rxStats []crsf.LinkStatsRX
	var stats []crsf.LinkStatistics
	d.OnLinkStatsRX(func(s *crsf.LinkStatsRX) { rxStats = append(rxStats, *s) })
	d.OnLinkStats(func(s *crsf.LinkStatistics) { stats = append(stats, *s) })
	other := 0
	d.OnFrame(func(*crsf.Frame) { other++ })
	d.Start()
	<-d.done

	want := crsf.LinkStatsRX{RSSIDB: -90, RSSIPercent: 55, LinkQuality: 87, SNR: 4, RFPower: 3}
	if len(rxStats) != 1 || rxStats[0] != want {
		t.Fatalf("0x1C callbacks %+v, want one %+v", rxStats, want)
	}
	if got := d.LinkStatsRX(); got != want {
		t.Fatalf("LinkStatsRX() = %+v", got)
	}
	if len(stats) != 1 || stats[0].UplinkRSSI1 != -61 || d.LinkStats().UplinkQuality != 100 {
		t.Fatalf("0x14 callbacks %+v", stats)
	}
	if other != 0 {
		t.Fatalf("OnFrame saw %d handled frames", other)
	}
}

func TestFramesSplitAcrossReadsAtEveryByteBoundary(t *testing.T) {
	var stream []byte
	stream = append(stream, rcFrame(t, 172)...)
	stream = append(stream, linkFrame(t)...)
	stream = append(stream, linkRXFrame(t)...)
	stream = append(stream, rcFrame(t, 1811)...)
	for k := 1; k < len(stream); k++ {
		d := New(context.Background(), &chunkReader{chunks: [][]byte{stream[:k], stream[k:]}}, nil)
		var first, last uint16
		var channels, links, linksRX int
		d.OnChannels(func(ch *crsf.Channels) {
			if channels == 0 {
				first = ch.Ch[0]
			}
			last = ch.Ch[0]
			channels++
		})
		d.OnLinkStats(func(*crsf.LinkStatistics) { links++ })
		d.OnLinkStatsRX(func(*crsf.LinkStatsRX) { linksRX++ })
		d.Start()
		<-d.done
		if channels != 2 || links != 1 || linksRX != 1 || first != 172 || last != 1811 {
			t.Fatalf("split at %d: channels=%d links=%d linksRX=%d first=%d last=%d", k, channels, links, linksRX, first, last)
		}
		if d.Dropped() != 0 || d.BadCRC() != 0 {
			t.Fatalf("split at %d: dropped=%d badCRC=%d", k, d.Dropped(), d.BadCRC())
		}
	}
}

func TestParserCountersAreExposed(t *testing.T) {
	bad := rcFrame(t, 500)
	bad[len(bad)-1] ^= 0xFF
	var data []byte
	data = append(data, 0x00, 0x13, 0x37)
	data = append(data, bad...)
	data = append(data, rcFrame(t, 992)...)
	d := New(context.Background(), &chunkReader{chunks: [][]byte{data}}, nil)
	n := 0
	d.OnChannels(func(*crsf.Channels) { n++ })
	d.Start()
	<-d.done
	if n != 1 {
		t.Fatalf("%d channel frames, want 1 (the bad CRC one is rejected)", n)
	}
	if d.BadCRC() != 1 {
		t.Errorf("BadCRC = %d, want 1", d.BadCRC())
	}
	if d.Dropped() < 3 {
		t.Errorf("Dropped = %d, want >= 3", d.Dropped())
	}
}

// Telemetry that the scheduler sends goes out through F3a's corrected
// encoders: GPS speed in 0.1 km/h, RSSI-independent battery, and the frames
// parse back.
func TestScheduledTelemetryUsesCorrectedEncoders(t *testing.T) {
	out := &syncBuf{}
	d := New(context.Background(), &chunkReader{chunks: [][]byte{rcFrame(t, 992), rcFrame(t, 993)}}, out)
	d.Telemetry.Register(func() *crsf.Frame {
		return crsf.EncodeGPS(&crsf.GPS{Latitude: 54.6872, Longitude: 25.2797, Speed: 62.5, Heading: 90, Altitude: 100, Satellites: 9})
	})
	d.Telemetry.Register(func() *crsf.Frame { return crsf.EncodeBattery(&crsf.Battery{Voltage: 11.1, Remaining: 80}) })
	d.Start()
	<-d.done

	var p crsf.Parser
	var types []crsf.Type
	data := out.Bytes()
	for {
		n, ok := p.Feed(data)
		data = data[n:]
		if !ok {
			break
		}
		f := p.Frame()
		types = append(types, f.Type)
		switch f.Type {
		case crsf.TypeGPS:
			g, err := crsf.DecodeGPS(&f)
			if err != nil || g.Speed != 62.5 || f.Payload[8] != 0x02 || f.Payload[9] != 0x71 {
				t.Fatalf("gps %+v wire % x err %v", g, f.Payload[8:10], err)
			}
		case crsf.TypeBattery:
			if b, err := crsf.DecodeBattery(&f); err != nil || b.Remaining != 80 {
				t.Fatalf("battery %+v err %v", b, err)
			}
		}
	}
	if len(types) != 2 || types[0] != crsf.TypeGPS || types[1] != crsf.TypeBattery {
		t.Fatalf("telemetry frames %v, want [GPS Battery] (one per RC frame, round robin)", types)
	}
}

// SendBattery is called from the application while the read loop sends
// scheduled telemetry; both write through one encoder buffer. Run with -race.
func TestSendDuringReadLoopIsRaceFree(t *testing.T) {
	var data []byte
	for i := 0; i < 200; i++ {
		data = append(data, rcFrame(t, uint16(172+i))...)
	}
	out := &syncBuf{}
	d := New(context.Background(), &chunkReader{chunks: [][]byte{data}}, out)
	d.Telemetry.Register(func() *crsf.Frame { return crsf.EncodeBattery(&crsf.Battery{Voltage: 12, Remaining: 50}) })
	d.Start()
	for i := 0; i < 200; i++ {
		if err := d.SendBattery(&crsf.Battery{Voltage: 11, Remaining: 40}); err != nil {
			t.Fatal(err)
		}
	}
	<-d.done
	var p crsf.Parser
	frames := 0
	rest := out.Bytes()
	for {
		n, ok := p.Feed(rest)
		rest = rest[n:]
		if !ok {
			break
		}
		frames++
	}
	if frames != 400 || p.BadCRC() != 0 {
		t.Fatalf("%d intact telemetry frames (bad CRC %d), want 400 and 0", frames, p.BadCRC())
	}
}

func feedStream(t testing.TB) []byte {
	var s []byte
	s = append(s, rcFrame(t, 172)...)
	s = append(s, linkFrame(t)...)
	s = append(s, linkRXFrame(t)...)
	s = append(s, 0x00, 0xC8, 0x00) // garbage
	s = append(s, rcFrame(t, 1811)...)
	return s
}

func TestFrameHandlingDoesNotAllocate(t *testing.T) {
	d := New(context.Background(), &chunkReader{}, nil)
	var n int
	d.OnChannels(func(*crsf.Channels) { n++ })
	d.OnLinkStats(func(*crsf.LinkStatistics) { n++ })
	d.OnLinkStatsRX(func(*crsf.LinkStatsRX) { n++ })
	stream := feedStream(t)
	if a := testing.AllocsPerRun(100, func() { d.feed(stream) }); a != 0 {
		t.Errorf("%v allocs per stream of 4 frames, want 0", a)
	}
	if n == 0 {
		t.Fatal("callbacks never ran")
	}
}

func BenchmarkFeed(b *testing.B) {
	d := New(context.Background(), &chunkReader{}, nil)
	var n int
	d.OnChannels(func(*crsf.Channels) { n++ })
	d.OnLinkStats(func(*crsf.LinkStatistics) { n++ })
	d.OnLinkStatsRX(func(*crsf.LinkStatsRX) { n++ })
	stream := feedStream(b)
	b.ReportAllocs()
	b.SetBytes(int64(len(stream)))
	for b.Loop() {
		d.feed(stream)
	}
	if n == 0 {
		b.Fatal("no frames")
	}
}
