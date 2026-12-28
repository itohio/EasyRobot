package tx

import (
	"context"
	"errors"
	"net"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices/crsf"
	"github.com/itohio/EasyRobot/x/devices/crsf/tx/elrssim"
)

const guard = 3 * time.Second // real-time limit on any wait; a healthy run never reaches it

// fakeClock is a manual clock with one timer. Step jumps to the timer's
// deadline and fires it, so a test advances time exactly one event at a time.
//
// The module computes a timer duration from the time Now last returned to it;
// Reset measures that duration from the same instant (observed), not from the
// time the test may have advanced to meanwhile, exactly as if the two calls
// were atomic. A timer whose deadline is already due fires at once.
type fakeClock struct {
	mu       sync.Mutex
	cond     *sync.Cond
	now      time.Time
	observed time.Time // what the module last saw from Now
	ch       chan time.Time
	armed    bool
	deadline time.Time
	timedOut bool
}

func newFakeClock() *fakeClock {
	c := &fakeClock{now: time.Unix(1_700_000_000, 0), ch: make(chan time.Time, 1)}
	c.observed = c.now
	c.cond = sync.NewCond(&c.mu)
	return c
}

// Now is the Clock method; only the module calls it.
func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.observed = c.now
	return c.now
}

// Peek is the test's view of the time; it does not count as the module's.
func (c *fakeClock) Peek() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) NewTimer(d time.Duration) Timer { c.Reset(d); return c }
func (c *fakeClock) C() <-chan time.Time            { return c.ch }

func (c *fakeClock) Reset(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	select {
	case <-c.ch:
	default:
	}
	c.deadline, c.armed = c.observed.Add(d), true
	if !c.deadline.After(c.now) {
		c.fireLocked()
	}
	c.cond.Broadcast()
}

func (c *fakeClock) Stop() {
	c.mu.Lock()
	c.armed = false
	c.mu.Unlock()
}

func (c *fakeClock) fireLocked() {
	c.armed = false
	select {
	case c.ch <- c.now:
	default:
	}
}

func (c *fakeClock) isArmed() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.armed
}

// Step waits until the module armed its timer, moves time to the deadline,
// fires it and returns the new time.
func (c *fakeClock) Step(t testing.TB) time.Time {
	t.Helper()
	c.mu.Lock()
	defer c.mu.Unlock()
	stop := time.AfterFunc(guard, func() {
		c.mu.Lock()
		c.timedOut = true
		c.cond.Broadcast()
		c.mu.Unlock()
	})
	defer stop.Stop()
	for !c.armed {
		if c.timedOut {
			t.Fatal("timed out waiting for the module to arm its timer")
		}
		c.cond.Wait()
	}
	if c.deadline.After(c.now) {
		c.now = c.deadline
	}
	c.fireLocked()
	return c.now
}

// until spins (no sleeping) until cond holds.
func until(t testing.TB, what string, cond func() bool) {
	t.Helper()
	start := time.Now()
	for !cond() {
		if time.Since(start) > guard {
			t.Fatalf("timed out waiting for %s", what)
		}
		runtime.Gosched()
	}
}

// connPort adapts a net.Conn to Port; Read returns (0, nil) on timeout.
type connPort struct {
	net.Conn
	poll  time.Duration
	wrote atomic.Int64 // bytes handed to Write, counted before the write blocks
}

func (p *connPort) Write(b []byte) (int, error) {
	p.wrote.Add(int64(len(b)))
	return p.Conn.Write(b)
}

func (p *connPort) SetReadTimeout(d time.Duration) error { p.poll = d; return nil }

func (p *connPort) Read(b []byte) (int, error) {
	if p.poll > 0 {
		_ = p.Conn.SetReadDeadline(time.Now().Add(p.poll))
	}
	n, err := p.Conn.Read(b)
	if errors.Is(err, os.ErrDeadlineExceeded) {
		return n, nil
	}
	return n, err
}

type rig struct {
	t      *testing.T
	clock  *fakeClock
	sim    *elrssim.Module
	m      *Module
	cancel context.CancelFunc
	done   chan struct{} // closed when Run returned; err holds its result
	err    error
	ended  atomic.Bool
	tele   chan Telemetry
	conns  [2]net.Conn
	port   *connPort
	simEnd *simPort
}

// simPort is the simulator's end of the line. It records what the simulator
// has taken in and written, so a test can wait until the simulator has answered
// everything the module sent instead of guessing with a step count. With a lag
// it queues each frame and delivers it lag later, in order, without holding up
// the simulator: a slow simulator on a loaded machine does that by chance.
type simPort struct {
	net.Conn
	q chan []byte // frames waiting for their lag; nil without a lag

	mu     sync.Mutex
	inRead bool  // the simulator waits for the module's next bytes
	read   int64 // bytes the simulator has taken from the module
	frames int64 // frames the simulator has written to the module
}

func newSimPort(c net.Conn, lag time.Duration) *simPort {
	s := &simPort{Conn: c}
	if lag > 0 {
		s.q = make(chan []byte, 256)
		go func() {
			for b := range s.q {
				time.Sleep(lag)
				if _, err := c.Write(b); err != nil {
					return
				}
			}
		}()
	}
	return s
}

func (s *simPort) Read(b []byte) (int, error) {
	s.mu.Lock()
	s.inRead = true
	s.mu.Unlock()
	n, err := s.Conn.Read(b)
	s.mu.Lock()
	s.read += int64(n)
	s.inRead = false
	s.mu.Unlock()
	return n, err
}

func (s *simPort) Write(b []byte) (int, error) {
	s.mu.Lock()
	s.frames++
	s.mu.Unlock()
	if s.q == nil {
		return s.Conn.Write(b)
	}
	s.q <- append([]byte(nil), b...)
	return len(b), nil
}

// settled reports whether the simulator has read everything the module wrote,
// handled it, written its answers, and the module has parsed all of them. The
// simulator handles a read before it reads again, so waiting in Read with every
// written byte taken means it has answered.
func (r *rig) settled() bool {
	r.simEnd.mu.Lock()
	idle := r.simEnd.inRead && r.simEnd.read == r.port.wrote.Load()
	frames := r.simEnd.frames
	r.simEnd.mu.Unlock()
	return idle && int64(r.m.Stats().Parsed) >= frames
}

// settle waits until the simulator has answered everything sent so far.
func (r *rig) settle() {
	r.t.Helper()
	until(r.t, "the simulator to answer and the module to parse it", func() bool { return r.settled() || r.ended.Load() })
}

func newRig(t *testing.T, simOpts []elrssim.Option, src ChannelSource, opts ...ModuleOption) *rig {
	t.Helper()
	return newRigLagged(t, 0, simOpts, src, opts...)
}

// newRigLagged is newRig with the simulator's answers delayed by lag.
func newRigLagged(t *testing.T, lag time.Duration, simOpts []elrssim.Option, src ChannelSource, opts ...ModuleOption) *rig {
	t.Helper()
	r := &rig{t: t, clock: newFakeClock(), done: make(chan struct{}), tele: make(chan Telemetry, 64)}
	a, b := net.Pipe()
	r.conns = [2]net.Conn{a, b}
	r.sim = elrssim.New("ELRS TX", simOpts...)
	r.simEnd = newSimPort(b, lag)
	if r.simEnd.q != nil {
		t.Cleanup(func() { close(r.simEnd.q) })
	}
	go r.sim.Serve(r.simEnd)
	sink := TelemetrySinkFunc(func(tl *Telemetry) {
		select {
		case r.tele <- *tl:
		default:
		}
	})
	all := append([]ModuleOption{WithClock(r.clock), WithReadPoll(time.Millisecond)}, opts...)
	r.port = &connPort{Conn: a}
	r.m = NewModule(r.port, src, sink, all...)
	ctx, cancel := context.WithCancel(context.Background())
	r.cancel = cancel
	go func() {
		r.err = r.m.Run(ctx)
		r.ended.Store(true)
		close(r.done)
	}()
	t.Cleanup(func() {
		cancel()
		select {
		case <-r.done:
		case <-time.After(guard):
			t.Error("Run did not return after cancel")
		}
		a.Close()
		b.Close()
	})
	return r
}

func (r *rig) waitDone() {
	r.t.Helper()
	select {
	case <-r.done:
	case <-time.After(guard):
		r.t.Fatal("Run did not return")
	}
}

func (r *rig) waitReady() {
	r.t.Helper()
	until(r.t, "ready", func() bool { return r.m.Ready() || r.ended.Load() })
	if r.ended.Load() {
		r.t.Fatal("Run ended before ready")
	}
}

// rc receives the next RC frame the module sent.
func (r *rig) rc() crsf.Channels {
	r.t.Helper()
	select {
	case ch := <-r.sim.RC():
		return ch
	case <-time.After(guard):
		r.t.Fatal("no RC frame arrived")
		panic("unreachable")
	}
}

// stepRC advances to the next timer event and returns its time and the RC
// frame it produced.
func (r *rig) stepRC() (time.Time, crsf.Channels) {
	r.t.Helper()
	now := r.clock.Step(r.t)
	return now, r.rc()
}

func centered() ChannelSource {
	return ChannelSourceFunc(func(us *[crsf.NumChannels]uint16) bool {
		for i := range us {
			us[i] = 1500
		}
		return true
	})
}

func (r *rig) telemetry() Telemetry {
	r.t.Helper()
	select {
	case tl := <-r.tele:
		return tl
	case <-time.After(guard):
		r.t.Fatal("no telemetry arrived")
		panic("unreachable")
	}
}

func TestNoRCBeforeTheModuleAnswers(t *testing.T) {
	r := newRig(t, []elrssim.Option{elrssim.Muted()}, centered())
	until(t, "first ping", func() bool { return r.sim.Pings() >= 1 })
	for want := int64(2); want <= 4; want++ {
		r.clock.Step(t)
		until(t, "ping", func() bool { return r.sim.Pings() >= want })
	}
	if n := r.sim.RCFrames(); n != 0 {
		t.Fatalf("%d RC frames sent while the module was silent", n)
	}
	if st := r.m.State(); st != StateConnecting || r.m.Ready() {
		t.Fatalf("state %v ready=%v, want connecting", st, r.m.Ready())
	}

	// Other frames from the module do not open the gate; only its device info does.
	if err := r.sim.SendLink(&crsf.LinkStatistics{UplinkQuality: 100}); err != nil {
		t.Fatal(err)
	}
	if tl := r.telemetry(); tl.Kind != TelemetryLink {
		t.Fatalf("telemetry %+v", tl)
	}
	r.clock.Step(t) // another ping, after the link frame was handled
	until(t, "ping", func() bool { return r.sim.Pings() >= 5 })
	if r.m.Ready() || r.sim.RCFrames() != 0 {
		t.Fatalf("ready=%v after a link statistics frame, RC frames %d", r.m.Ready(), r.sim.RCFrames())
	}

	r.sim.Unmute()
	r.clock.Step(t) // next ping
	r.waitReady()
	r.rc() // RC starts once the device info arrived
	if got := r.m.Device().Name; got != "ELRS TX" {
		t.Errorf("device name %q", got)
	}
	// Stats are published once per loop iteration; wait for the last one.
	until(t, "stats published", func() bool { st := r.m.Stats(); return st.Pings >= 6 && st.Parsed >= 2 })
	st := r.m.Stats()
	if st.Pings != 6 || st.Parsed != 2 {
		t.Errorf("stats %+v, want 6 pings and 2 parsed frames (link statistics, device info)", st)
	}
}

func TestRCPeriodFollowsTheModulesTimingSync(t *testing.T) {
	r := newRig(t, nil, centered())
	r.waitReady()
	prev := r.clock.Peek()
	r.rc() // first frame goes out as soon as the module is ready
	gap := func(want time.Duration, what string) {
		t.Helper()
		now, _ := r.stepRC()
		if got := now.Sub(prev); got != want {
			t.Fatalf("%s: gap %v, want %v", what, got, want)
		}
		prev = now
	}
	for range 3 {
		gap(4*time.Millisecond, "default period before any sync")
	}

	if err := r.sim.SendSync(50000, 0); err != nil { // 5 ms
		t.Fatal(err)
	}
	until(t, "period 5 ms", func() bool { return r.m.Period() == 5*time.Millisecond })
	gap(4*time.Millisecond, "frame already scheduled when the sync arrived")
	for range 3 {
		gap(5*time.Millisecond, "after sync to 5 ms")
	}

	// 2.5 ms with the module asking for the next frame to go 1 ms later.
	if err := r.sim.SendSync(25000, 10000); err != nil {
		t.Fatal(err)
	}
	until(t, "period 2.5 ms", func() bool { return r.m.Period() == 2500*time.Microsecond })
	gap(5*time.Millisecond, "frame already scheduled")
	gap(3500*time.Microsecond, "period plus one-shot offset")
	gap(2500*time.Microsecond, "offset applied once")
	gap(2500*time.Microsecond, "offset applied once")

	// A rate outside 0.1 ms..200 ms is ignored; anything the module sends
	// afterwards is processed in order, so telemetry proves the sync was seen.
	if err := r.sim.SendSync(10, 0); err != nil {
		t.Fatal(err)
	}
	if err := r.sim.SendBattery(&crsf.Battery{Voltage: 11.1, Remaining: 70}); err != nil {
		t.Fatal(err)
	}
	if tl := r.telemetry(); tl.Kind != TelemetryBattery {
		t.Fatalf("telemetry %+v", tl)
	}
	if p := r.m.Period(); p != 2500*time.Microsecond {
		t.Fatalf("period %v after an out-of-range sync, want 2.5ms", p)
	}
}

func TestHalfDuplexEchoNeverReachesTheParserOrTheSink(t *testing.T) {
	r := newRig(t, []elrssim.Option{elrssim.WithEcho()}, centered(), WithHalfDuplex(true))
	r.waitReady()
	r.rc()
	for range 10 {
		r.stepRC()
	}
	if err := r.sim.SendLink(&crsf.LinkStatistics{UplinkRSSI1: -61, UplinkQuality: 100}); err != nil {
		t.Fatal(err)
	}
	if err := r.sim.SendBattery(&crsf.Battery{Voltage: 11.1, Remaining: 70}); err != nil {
		t.Fatal(err)
	}
	if tl := r.telemetry(); tl.Kind != TelemetryLink || tl.Link.UplinkRSSI1 != -61 {
		t.Fatalf("first telemetry %+v", tl)
	}
	if tl := r.telemetry(); tl.Kind != TelemetryBattery {
		t.Fatalf("second telemetry %+v", tl)
	}
	// Every byte the module received came back; the filter must have eaten
	// all of it, leaving only the three frames the module itself sent.
	until(t, "all echo filtered", func() bool { return int64(r.m.Stats().EchoBytes) == r.sim.Received() })
	until(t, "stats published", func() bool { return r.m.Stats().Parsed >= 3 })
	if st := r.m.Stats(); st.Parsed != 3 || st.Dropped != 0 || st.BadCRC != 0 {
		t.Fatalf("stats %+v, want exactly 3 parsed frames (device info, link, battery) and no garbage", st)
	}
	select {
	case tl := <-r.tele:
		t.Fatalf("extra telemetry %+v", tl)
	default:
	}
}

func TestStopsOnContextCancel(t *testing.T) {
	r := newRig(t, nil, centered())
	r.waitReady()
	r.rc()
	r.stepRC()
	r.cancel()
	r.waitDone()
	if r.err != nil {
		t.Fatalf("Run returned %v on cancel, want nil", r.err)
	}
	if r.m.State() != StateIdle {
		t.Errorf("state %v after Run, want idle", r.m.State())
	}
	frames, got := r.sim.RCFrames(), r.sim.Received()
	r.clock.Reset(0) // a timer firing now must not make a stopped module write
	runtime.Gosched()
	if r.sim.RCFrames() != frames || r.sim.Received() != got {
		t.Fatal("bytes written after Run returned")
	}
}

func TestStopsOnCancelWhileConnecting(t *testing.T) {
	r := newRig(t, []elrssim.Option{elrssim.Muted()}, centered())
	until(t, "first ping", func() bool { return r.sim.Pings() >= 1 })
	r.cancel()
	r.waitDone()
	if r.err != nil {
		t.Fatalf("Run returned %v", r.err)
	}
}

// runUntilEnd steps the clock until Run returns and returns its error.
func (r *rig) runUntilEnd(max int) error {
	r.t.Helper()
	for i := 0; i < max; i++ {
		r.clock.Step(r.t)
		until(r.t, "iteration to finish", func() bool { return r.clock.isArmed() || r.ended.Load() })
		if r.ended.Load() {
			r.waitDone()
			return r.err
		}
		select {
		case <-r.sim.RC():
		default:
		}
	}
	r.t.Fatalf("Run still running after %d steps", max)
	return nil
}

func TestNoDeviceInfoEndsWithErrNoDevice(t *testing.T) {
	r := newRig(t, []elrssim.Option{elrssim.Muted()}, centered(), WithConnectTimeout(time.Second), WithPingInterval(250*time.Millisecond))
	if err := r.runUntilEnd(40); !errors.Is(err, ErrNoDevice) {
		t.Fatalf("got %v, want ErrNoDevice", err)
	}
	if r.sim.RCFrames() != 0 {
		t.Fatal("RC frames sent without a module")
	}
}

func TestSilentModuleEndsWithErrSilentAndAnyFrameResetsTheTimer(t *testing.T) {
	r := newRig(t, nil, centered(), WithSilenceTimeout(100*time.Millisecond))
	r.waitReady()
	r.rc()
	for range 20 { // 80 ms
		r.stepRC()
	}
	if err := r.sim.SendLink(&crsf.LinkStatistics{UplinkQuality: 99}); err != nil {
		t.Fatal(err)
	}
	r.telemetry()
	for range 20 { // another 80 ms: only alive because of the frame above
		r.stepRC()
	}
	if r.ended.Load() {
		t.Fatal("ended although the module spoke 80 ms ago")
	}
	if err := r.runUntilEnd(40); !errors.Is(err, ErrSilent) {
		t.Fatalf("got %v, want ErrSilent", err)
	}
}

// A module that echoes while the link is not configured half-duplex: the
// echoed RC frames and pings parse, but they are ours and must not make a
// dead module look alive.
func TestEchoOfOurOwnFramesDoesNotKeepTheLinkAlive(t *testing.T) {
	r := newRig(t, []elrssim.Option{elrssim.WithEcho()}, centered(), WithSilenceTimeout(100*time.Millisecond))
	r.waitReady()
	r.rc()
	if err := r.runUntilEnd(60); !errors.Is(err, ErrSilent) {
		t.Fatalf("got %v, want ErrSilent although our own frames kept coming back", err)
	}
	if r.m.Stats().Ignored == 0 {
		t.Error("no echoed frame was recognised as ours")
	}
}

func TestChannelSourceDecidesWhatIsSent(t *testing.T) {
	var calls atomic.Int32
	var send atomic.Bool
	src := ChannelSourceFunc(func(us *[crsf.NumChannels]uint16) bool {
		calls.Add(1)
		for i := range us {
			us[i] = 1500
		}
		us[0], us[2] = 1000, 2000
		return send.Load()
	})
	r := newRig(t, nil, src)
	r.waitReady()
	until(t, "first source call", func() bool { return calls.Load() >= 1 && r.clock.isArmed() })
	if n := r.m.Stats().RCSent; n != 0 {
		t.Fatalf("%d frames sent while the source said no", n)
	}
	r.clock.Step(t)
	until(t, "second source call", func() bool { return calls.Load() >= 2 && r.clock.isArmed() })
	if r.m.Stats().RCSent != 0 || r.sim.RCFrames() != 0 {
		t.Fatal("frame sent while the source said no")
	}
	send.Store(true)
	_, ch := r.stepRC()
	if ch.Ch[0] != 191 || ch.Ch[1] != 992 || ch.Ch[2] != 1792 {
		t.Fatalf("channels %v, want 1000/1500/2000 us as 191/992/1792 ticks", ch.Ch[:3])
	}
}

func TestWithoutSourceFailsafeValuesAreSent(t *testing.T) {
	r := newRig(t, nil, nil)
	r.waitReady()
	ch := r.rc()
	for i, v := range ch.Ch {
		want := uint16(992)
		if i == 4 {
			want = 172 // AUX1 low: not armed
		}
		if v != want {
			t.Fatalf("channel %d = %d, want %d", i+1, v, want)
		}
	}
}

func TestTelemetryKindsReachTheSink(t *testing.T) {
	r := newRig(t, nil, centered())
	r.waitReady()
	if err := r.sim.SendLink(&crsf.LinkStatistics{UplinkRSSI1: -130, UplinkQuality: 97, UplinkPower: 3}); err != nil {
		t.Fatal(err)
	}
	if err := r.sim.SendFrame(crsf.SyncByte, crsf.EncodeGPS(&crsf.GPS{Latitude: 54.6872, Longitude: 25.2797, Speed: 62.5, Satellites: 9})); err != nil {
		t.Fatal(err)
	}
	if err := r.sim.SendFrame(crsf.SyncByte, crsf.EncodeAttitude(&crsf.Attitude{Pitch: 0.1, Roll: -0.2, Yaw: 0.3})); err != nil {
		t.Fatal(err)
	}
	if err := r.sim.SendFrame(crsf.SyncByte, crsf.EncodeFlightMode(&crsf.FlightMode{Mode: "DRIVE"})); err != nil {
		t.Fatal(err)
	}
	if tl := r.telemetry(); tl.Kind != TelemetryLink || tl.Link.UplinkRSSI1 != -130 || tl.Link.UplinkQuality != 97 {
		t.Fatalf("link %+v", tl)
	}
	if tl := r.telemetry(); tl.Kind != TelemetryGPS || tl.GPS.Speed != 62.5 || tl.GPS.Satellites != 9 {
		t.Fatalf("gps %+v", tl)
	}
	if tl := r.telemetry(); tl.Kind != TelemetryAttitude || tl.Attitude.Yaw < 0.29 || tl.Attitude.Yaw > 0.31 {
		t.Fatalf("attitude %+v", tl)
	}
	if tl := r.telemetry(); tl.Kind != TelemetryFlightMode || tl.FlightMode.Mode != "DRIVE" {
		t.Fatalf("flight mode %+v", tl)
	}
}

// discardPort counts what is written.
type discardPort struct{ n int }

func (p *discardPort) Write(b []byte) (int, error)        { p.n += len(b); return len(b), nil }
func (p *discardPort) Read([]byte) (int, error)           { return 0, nil }
func (p *discardPort) SetReadTimeout(time.Duration) error { return nil }

func TestRCFrameDoesNotAllocate(t *testing.T) {
	port := &discardPort{}
	m := NewModule(port, centered(), nil)
	const runs = 100
	if a := testing.AllocsPerRun(runs, func() {
		if err := m.sendRC(); err != nil {
			t.Fatal(err)
		}
	}); a != 0 {
		t.Errorf("%v allocs per RC frame, want 0", a)
	}
	if want := 26 * (runs + 1); port.n != want {
		t.Fatalf("%d bytes written, want %d (26 per RC frame)", port.n, want)
	}
}

func BenchmarkRCFrame(b *testing.B) {
	port := &discardPort{}
	m := NewModule(port, centered(), nil)
	b.ReportAllocs()
	b.SetBytes(26)
	for b.Loop() {
		if err := m.sendRC(); err != nil {
			b.Fatal(err)
		}
	}
	if port.n == 0 {
		b.Fatal("nothing written")
	}
}

// emptyPort answers every Read at once with (0, nil), the way a port whose
// timeout is zero or ignored does.
type emptyPort struct{ reads atomic.Int64 }

func (p *emptyPort) Read([]byte) (int, error)          { p.reads.Add(1); return 0, nil }
func (p *emptyPort) Write(b []byte) (int, error)       { return len(b), nil }
func (p *emptyPort) SetReadTimeout(time.Duration) error { return nil }

func TestReaderDoesNotSpinOnEmptyReads(t *testing.T) {
	p := &emptyPort{}
	m := NewModule(p, nil, nil, WithClock(newFakeClock()))
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- m.Run(ctx) }()
	time.Sleep(100 * time.Millisecond)
	cancel()
	select {
	case <-done:
	case <-time.After(guard):
		t.Fatal("Run did not return on cancel")
	}
	// One read per EmptyReadPause at most, with slack for a slow machine.
	if n := p.reads.Load(); n > 300 {
		t.Fatalf("%d reads in 100 ms: the reader spins on (0, nil)", n)
	}
}
