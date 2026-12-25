// Package rx provides a CRSF receiver device that reads RC channel data
// from an ELRS/Crossfire receiver and sends telemetry back.
package rx

import (
	"context"
	"io"
	"sync"
	"sync/atomic"
	"time"

	"github.com/itohio/EasyRobot/x/devices/crsf"
)

// DefaultFailsafeTimeout is how long the link may be silent before failsafe.
const DefaultFailsafeTimeout = time.Second

// watchdogDivisor sets the failsafe check period: timeout / watchdogDivisor.
const watchdogDivisor = 4

// Clock is the time source of the failsafe watchdog. The default is the
// system clock; tests inject a manual one.
type Clock interface {
	Now() time.Time
	// NewTicker returns a channel that delivers every d and a stop function.
	NewTicker(d time.Duration) (<-chan time.Time, func())
}

type systemClock struct{}

func (systemClock) Now() time.Time { return time.Now() }

func (systemClock) NewTicker(d time.Duration) (<-chan time.Time, func()) {
	t := time.NewTicker(d)
	return t.C, t.Stop
}

// Option configures a Device.
type Option func(*Device)

// WithClock replaces the system clock.
func WithClock(c Clock) Option { return func(d *Device) { d.clock = c } }

// WithFailsafeTimeout sets how long the link may be silent before failsafe
// (default DefaultFailsafeTimeout).
func WithFailsafeTimeout(t time.Duration) Option { return func(d *Device) { d.timeout = t } }

// Device reads RC commands from a CRSF receiver and optionally sends
// telemetry back. It manages its own read loop and provides thread-safe
// access to the latest channel/link state.
//
// Callbacks run on the read loop goroutine (OnFailsafe also on the watchdog
// goroutine, or on the caller of IsFailsafe). The values passed to them alias
// device-owned buffers and are only valid during the call; copy to keep.
type Device struct {
	r      io.Reader
	p      crsf.Parser
	cur    crsf.Frame // frame being dispatched; callbacks get a pointer to it
	ctx    context.Context
	cancel func()
	clock  Clock

	timeout time.Duration

	// Scratch values decoded into, owned by the read loop.
	chScratch crsf.Channels
	lsScratch crsf.LinkStatistics
	rxScratch crsf.LinkStatsRX

	mu            sync.RWMutex
	channels      crsf.Channels
	link          crsf.LinkStatistics
	linkRX        crsf.LinkStatsRX
	lastChannelAt time.Time
	failsafe      bool

	// wmu serialises writes: the read loop sends scheduled telemetry while the
	// application calls the Send* methods, and both share one encoder buffer.
	wmu sync.Mutex
	enc *crsf.Encoder

	dropped atomic.Uint32
	badCRC  atomic.Uint32

	Telemetry Scheduler

	onChannels    func(*crsf.Channels)
	onLinkStats   func(*crsf.LinkStatistics)
	onLinkStatsRX func(*crsf.LinkStatsRX)
	onFailsafe    func(bool)
	onFrame       func(*crsf.Frame)

	done      chan struct{} // closed when the read loop returns
	startOnce sync.Once
}

// New creates a receiver device. Pass nil for w if telemetry is not needed.
//
// The link counts as lost when no channel frame has arrived for the failsafe
// timeout, measured from New until the first frame, so a receiver that never
// connects also ends up in failsafe.
func New(ctx context.Context, r io.Reader, w io.Writer, opts ...Option) *Device {
	cctx, cancel := context.WithCancel(ctx)
	d := &Device{
		r:       r,
		done:    make(chan struct{}),
		ctx:     cctx,
		cancel:  cancel,
		clock:   systemClock{},
		timeout: DefaultFailsafeTimeout,
	}
	if w != nil {
		d.enc = crsf.NewEncoder(w)
	}
	for _, o := range opts {
		o(d)
	}
	d.lastChannelAt = d.clock.Now()
	return d
}

// Close stops the read loop and the watchdog. A Read already blocked in the
// reader is not interrupted; close the port to release it.
func (d *Device) Close() {
	if d.cancel != nil {
		d.cancel()
	}
}

// OnChannels registers fn, called from the read loop after each valid RC channels frame, once the failsafe callback has
// reported the end of a failsafe. The *Channels is the device's own scratch value, valid only during the call: copy it
// to keep it. Set it before Start; it is not synchronised. A nil fn removes it.
func (d *Device) OnChannels(fn func(*crsf.Channels)) { d.onChannels = fn }

// OnLinkStats registers fn, called from the read loop after each link statistics frame (type 0x14). The *LinkStatistics
// is the device's own scratch value, valid only during the call. Set it before Start; it is not synchronised. A nil fn
// removes it.
func (d *Device) OnLinkStats(fn func(*crsf.LinkStatistics)) { d.onLinkStats = fn }

// OnLinkStatsRX registers a callback for per-antenna receiver statistics
// (type 0x1C). They are not delivered to OnLinkStats (0x14).
func (d *Device) OnLinkStatsRX(fn func(*crsf.LinkStatsRX)) { d.onLinkStatsRX = fn }

// OnFailsafe registers a callback for failsafe state changes.
// Called with true when no channel frame arrived for the failsafe timeout
// (no matter whether the reader returns errors or blocks silently), and with
// false when the next valid channel frame arrives.
func (d *Device) OnFailsafe(fn func(active bool)) { d.onFailsafe = fn }

// OnFrame registers a catch-all callback for any frame type not handled internally.
// Use this to implement device discovery, parameter config, or direct commands
// without modifying the library. The frame and its Payload are only valid
// during the callback (they alias the decoder buffer); copy them to keep them.
func (d *Device) OnFrame(fn func(*crsf.Frame)) { d.onFrame = fn }

// Start begins the background read loop and the failsafe watchdog.
func (d *Device) Start() {
	d.startOnce.Do(func() {
		go d.readLoop()
		go d.watchdog()
	})
}

// Channels returns a copy of the latest channel values.
func (d *Device) Channels() crsf.Channels {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.channels
}

// LinkStats returns a copy of the latest link statistics (0x14).
func (d *Device) LinkStats() crsf.LinkStatistics {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.link
}

// LinkStatsRX returns a copy of the latest per-antenna receiver statistics
// (0x1C).
func (d *Device) LinkStatsRX() crsf.LinkStatsRX {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.linkRX
}

// Dropped counts bytes the parser skipped while resynchronising.
func (d *Device) Dropped() uint32 { return d.dropped.Load() }

// BadCRC counts candidate frames the parser rejected for their CRC.
func (d *Device) BadCRC() uint32 { return d.badCRC.Load() }

// IsFailsafe reports whether the link is lost: no channel frame for the
// failsafe timeout. It evaluates the clock itself, so it is right even when
// the reader is silent and the watchdog has not ticked yet.
func (d *Device) IsFailsafe() bool {
	d.checkFailsafe()
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.failsafe
}

// write sends a frame under the write lock.
func (d *Device) write(f func(*crsf.Encoder) error) error {
	if d.enc == nil {
		return nil
	}
	d.wmu.Lock()
	defer d.wmu.Unlock()
	return f(d.enc)
}

// SendBattery writes battery telemetry to the transmitter.
func (d *Device) SendBattery(b *crsf.Battery) error {
	return d.write(func(e *crsf.Encoder) error { return e.WriteBattery(b) })
}

// SendGPS writes GPS telemetry to the transmitter.
func (d *Device) SendGPS(g *crsf.GPS) error {
	return d.write(func(e *crsf.Encoder) error { return e.WriteGPS(g) })
}

// SendAttitude writes attitude telemetry to the transmitter.
func (d *Device) SendAttitude(a *crsf.Attitude) error {
	return d.write(func(e *crsf.Encoder) error { return e.WriteAttitude(a) })
}

// SendFlightMode writes flight mode string to the transmitter.
func (d *Device) SendFlightMode(fm *crsf.FlightMode) error {
	return d.write(func(e *crsf.Encoder) error { return e.WriteFlightMode(fm) })
}

// SendFrame writes an arbitrary frame (for config responses, etc.).
func (d *Device) SendFrame(f *crsf.Frame) error {
	return d.write(func(e *crsf.Encoder) error { return e.WriteFrame(f) })
}

// readLoop feeds what the reader delivers to the parser. Read errors do not
// matter to failsafe; the watchdog owns that.
func (d *Device) readLoop() {
	defer close(d.done)
	var buf [crsf.MaxFrameSize]byte
	for {
		select {
		case <-d.ctx.Done():
			return
		default:
		}
		n, err := d.r.Read(buf[:])
		d.feed(buf[:n])
		if err == io.EOF {
			return
		}
		if err != nil || n == 0 {
			time.Sleep(time.Millisecond) // do not spin on a failing or empty reader
		}
	}
}

// feed runs data through the parser and dispatches every complete frame. It
// allocates nothing.
func (d *Device) feed(data []byte) {
	for {
		n, ok := d.p.Feed(data)
		data = data[n:]
		if !ok {
			break
		}
		d.cur = d.p.Frame()
		d.dispatch(&d.cur)
	}
	d.dropped.Store(d.p.Dropped())
	d.badCRC.Store(d.p.BadCRC())
}

// watchdog evaluates failsafe on a clock tick, independent of reads.
func (d *Device) watchdog() {
	tick, stop := d.clock.NewTicker(d.timeout / watchdogDivisor)
	defer stop()
	for {
		select {
		case <-d.ctx.Done():
			return
		case <-tick:
			d.checkFailsafe()
		}
	}
}

func (d *Device) dispatch(f *crsf.Frame) {
	switch f.Type {
	case crsf.TypeChannelsPacked:
		d.handleChannels(f)
	case crsf.TypeLinkStats:
		d.handleLinkStats(f)
	case crsf.TypeLinkStatsRX:
		d.handleLinkStatsRX(f)
	default:
		if d.onFrame != nil {
			d.onFrame(f)
		}
	}
}

func (d *Device) handleChannels(f *crsf.Frame) {
	if crsf.DecodeChannelsInto(f, &d.chScratch) != nil {
		return
	}
	d.mu.Lock()
	d.channels = d.chScratch
	d.lastChannelAt = d.clock.Now()
	wasFailsafe := d.failsafe
	d.failsafe = false
	d.mu.Unlock()

	if wasFailsafe && d.onFailsafe != nil {
		d.onFailsafe(false)
	}
	if d.onChannels != nil {
		d.onChannels(&d.chScratch)
	}
	d.sendScheduledTelemetry()
}

func (d *Device) sendScheduledTelemetry() {
	if d.enc == nil {
		return
	}
	if tf := d.Telemetry.Next(); tf != nil {
		_ = d.SendFrame(tf)
	}
}

func (d *Device) handleLinkStats(f *crsf.Frame) {
	if crsf.DecodeLinkStatsInto(f, &d.lsScratch) != nil {
		return
	}
	d.mu.Lock()
	d.link = d.lsScratch
	d.mu.Unlock()
	if d.onLinkStats != nil {
		d.onLinkStats(&d.lsScratch)
	}
}

func (d *Device) handleLinkStatsRX(f *crsf.Frame) {
	if crsf.DecodeLinkStatsRXInto(f, &d.rxScratch) != nil {
		return
	}
	d.mu.Lock()
	d.linkRX = d.rxScratch
	d.mu.Unlock()
	if d.onLinkStatsRX != nil {
		d.onLinkStatsRX(&d.rxScratch)
	}
}

// checkFailsafe sets failsafe when no channel frame arrived for the timeout.
// It is idempotent; the callback fires once per transition.
func (d *Device) checkFailsafe() {
	d.mu.Lock()
	lost := d.clock.Now().Sub(d.lastChannelAt) > d.timeout
	changed := lost && !d.failsafe
	if changed {
		d.failsafe = true
	}
	d.mu.Unlock()
	if changed && d.onFailsafe != nil {
		d.onFailsafe(true)
	}
}
