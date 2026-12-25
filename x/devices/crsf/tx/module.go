package tx

import (
	"context"
	"fmt"
	"io"
	"sync"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/crsf"
)

// EmptyReadPause is how long the reader waits after a Read that returned no
// bytes and no error. A port honouring SetReadTimeout returns (0, nil) only
// after the timeout, so this pause is invisible; a port that returns at once
// would otherwise keep the reader spinning. It is real time, not the injected
// Clock: the reader goroutine does not take part in the loop's timing.
const EmptyReadPause = time.Millisecond

// Port is the serial port to an ExpressLRS TX module: bytes in and out, and a
// read timeout so the module's reader can notice a stop request. Read must
// block for at most the timeout set by SetReadTimeout and then return (0, nil);
// returning (0, nil) sooner costs EmptyReadPause per call.
type Port interface {
	io.ReadWriter
	SetReadTimeout(d time.Duration) error
}

// ChannelSource supplies the RC values of the next frame.
type ChannelSource interface {
	// RC fills us with pulse widths in microseconds and reports whether a
	// frame should be sent now; false skips this tick.
	RC(us *[crsf.NumChannels]uint16) (send bool)
}

// ChannelSourceFunc adapts a function to ChannelSource.
type ChannelSourceFunc func(us *[crsf.NumChannels]uint16) bool

// RC calls f, so a function can be a ChannelSource.
func (f ChannelSourceFunc) RC(us *[crsf.NumChannels]uint16) bool { return f(us) }

// TelemetryKind says which field of Telemetry is fresh.
type TelemetryKind uint8

const (
	// TelemetryLink is the first TelemetryKind (value 1): Telemetry.Link was updated from a link statistics frame (type
	// 0x14).
	TelemetryLink TelemetryKind = iota + 1
	// TelemetryBattery is the TelemetryKind (value 2) for an updated Telemetry.Battery.
	TelemetryBattery
	// TelemetryGPS is the TelemetryKind (value 3) for an updated Telemetry.GPS.
	TelemetryGPS
	// TelemetryAttitude is the TelemetryKind (value 4) for an updated Telemetry.Attitude.
	TelemetryAttitude
	// TelemetryFlightMode is the TelemetryKind (value 5) for an updated Telemetry.FlightMode.
	TelemetryFlightMode
)

// Telemetry is the latest decoded telemetry; Kind names the updated field.
type Telemetry struct {
	Kind       TelemetryKind
	Link       crsf.LinkStatistics
	Battery    crsf.Battery
	GPS        crsf.GPS
	Attitude   crsf.Attitude
	FlightMode crsf.FlightMode
}

// TelemetrySink receives telemetry decoded from the module. The pointer is
// only valid during the call.
type TelemetrySink interface {
	Telemetry(*Telemetry)
}

// TelemetrySinkFunc adapts a function to TelemetrySink.
type TelemetrySinkFunc func(*Telemetry)

// Telemetry calls f, so a function can be a TelemetrySink.
func (f TelemetrySinkFunc) Telemetry(t *Telemetry) { f(t) }

// State is the module link state.
type State uint8

const (
	// StateIdle is the zero State: Run is not running, or has returned.
	StateIdle State = iota
	// StateConnecting is the State while Run pings the module and waits for its device info; no RC frames are sent yet.
	StateConnecting
	// StateReady is the State once the module has answered with device info: RC frames are sent at the module's rate and
	// the silence check runs.
	StateReady
	// StateSuspended: Suspend stopped the RC frames and the silence check, and kept the port session.
	StateSuspended
)

// Stats are counters of one Module.
type Stats struct {
	RCSent    uint32 // RC frames written
	CtrlSent  uint32 // control frames written in an RC slot (bind, parameter requests, probe ping)
	Pings     uint32 // device pings written
	Parsed    uint32 // frames parsed from the line, echo excluded
	Ignored   uint32 // parsed frames of a type the module does not use
	EchoBytes uint32 // bytes dropped as the echo of our own writes
	Dropped   uint32 // bytes skipped while resynchronising
	BadCRC    uint32 // candidate frames rejected for their CRC
}

// Clock is the time source of a Module.
type Clock interface {
	Now() time.Time
	NewTimer(d time.Duration) Timer
}

// Timer is a resettable one-shot timer.
type Timer interface {
	C() <-chan time.Time
	Reset(d time.Duration)
	Stop()
}

// Errors returned by Run.
var (
	ErrNoDevice = fmt.Errorf("crsf/tx: no device info from the TX module (check wiring, baud rate and half-duplex): %w", devices.ErrTimeout)
	ErrSilent   = fmt.Errorf("crsf/tx: TX module stopped answering: %w", devices.ErrTimeout)
)

// Defaults of a Module.
const (
	DefaultPeriod         = 4 * time.Millisecond   // RC period before the first timing sync (250 Hz)
	DefaultPingInterval   = 250 * time.Millisecond // device ping period while connecting
	DefaultConnectTimeout = 5 * time.Second        // no device info for this long: ErrNoDevice
	DefaultSilenceTimeout = 5 * time.Second        // nothing received for this long once ready: ErrSilent
	DefaultReadPoll       = 50 * time.Millisecond  // port read timeout of the reader goroutine
	DefaultCommandTimeout = 15 * time.Second       // a whole RunCommand
	DefaultRetryInterval  = 300 * time.Millisecond // resend an unanswered parameter request
	DefaultProbeTimeout   = 3 * time.Second        // wait for a fresh device info
	suspendedWake         = time.Minute            // loop wake-up period while suspended

	// Accepted timing-sync rates in units of 0.1 us: 0.1 ms (10 kHz) to 200 ms (5 Hz).
	minSyncRate = 1_000
	maxSyncRate = 2_000_000

	readBufLen = 256 // bytes per port read
	chunkQueue = 64  // reads buffered between the reader goroutine and the loop
)

// ModuleOption configures a Module.
type ModuleOption func(*Module)

// WithClock replaces the system clock.
func WithClock(c Clock) ModuleOption { return func(m *Module) { m.clock = c } }

// WithHalfDuplex drops the echo of our own bytes on a single-wire link.
func WithHalfDuplex(on bool) ModuleOption { return func(m *Module) { m.halfDuplex = on } }

// WithDefaultPeriod sets the RC period used until the first timing sync.
func WithDefaultPeriod(d time.Duration) ModuleOption { return func(m *Module) { m.defaultPeriod = d } }

// WithPingInterval sets the device ping period while connecting.
func WithPingInterval(d time.Duration) ModuleOption { return func(m *Module) { m.pingInterval = d } }

// WithConnectTimeout sets how long to wait for the first device info.
func WithConnectTimeout(d time.Duration) ModuleOption {
	return func(m *Module) { m.connectTimeout = d }
}

// WithSilenceTimeout sets how long a ready module may stay silent.
func WithSilenceTimeout(d time.Duration) ModuleOption {
	return func(m *Module) { m.silenceTimeout = d }
}

// WithReadPoll sets the port read timeout the reader uses to notice a stop.
func WithReadPoll(d time.Duration) ModuleOption { return func(m *Module) { m.readPoll = d } }

// failsafeMicroseconds are the RC values sent when no ChannelSource is set:
// every channel centred, except AUX1 (channel 5), which ExpressLRS treats as
// the arm switch, low.
const (
	failsafeMid  = 1500
	failsafeAux1 = 988
	aux1Index    = 4
)

type chunk struct {
	b [readBufLen]byte
	n int
}

// published is the part of the module state other goroutines may read.
type published struct {
	state  State
	period time.Duration
	stats  Stats
	info   crsf.DeviceInfo
}

// Module drives an ExpressLRS TX module over a Port the way a handset does:
// it pings the module until its device info answers (the ready gate), then
// sends RC frames paced by the module's timing sync, drops the echo of its
// own bytes on a half-duplex wire and hands decoded telemetry to a sink. All
// time comes from the injected Clock.
//
// A Module serves one Run at a time. Everything below the mutex is owned by
// the goroutine that called Run.
type Module struct {
	port  Port
	src   ChannelSource
	sink  TelemetrySink
	clock Clock

	halfDuplex     bool
	defaultPeriod  time.Duration
	pingInterval   time.Duration
	connectTimeout time.Duration
	silenceTimeout time.Duration
	readPoll       time.Duration
	commandTimeout time.Duration
	retryInterval  time.Duration
	probeTimeout   time.Duration
	probeOnly      bool // stop at the first device info (standalone Probe)

	reqMu   sync.Mutex // guards reqs, cancel and runDone
	reqs    chan *request
	cancel  chan *request
	runDone chan struct{}

	mu  sync.Mutex
	pub published

	parser   crsf.Parser
	echo     EchoFilter
	filtered [readBufLen + EchoReplay]byte
	frame    [crsf.MaxFrameSize]byte
	channels crsf.Channels
	us       [crsf.NumChannels]uint16
	tele     Telemetry

	state    State
	period   time.Duration // RC period, from timing sync
	offset   time.Duration // one-shot correction of the next RC frame
	next     time.Time     // next RC frame due
	nextPing time.Time
	openedAt time.Time
	lastRx   time.Time
	stats    Stats
	info     crsf.DeviceInfo
	wake     time.Time // next wake-up while suspended

	ctrl      [crsf.MaxFrameSize]byte // control frame sent in the next RC slot
	ctrlLen   int
	ctrlReply *request // Bind waiting for its frame to be written
	op        *commandOp
	probe     *request // Module.Probe waiting for a fresh device info
	probeAt   time.Time
	probed    bool // standalone Probe got its answer
}

// NewModule returns a Module on port. src supplies the RC values (nil: the
// failsafe values, all channels centred and AUX1 low); sink receives
// telemetry (nil: telemetry is decoded and dropped).
func NewModule(port Port, src ChannelSource, sink TelemetrySink, opts ...ModuleOption) *Module {
	m := &Module{
		port:           port,
		src:            src,
		sink:           sink,
		clock:          systemClock{},
		defaultPeriod:  DefaultPeriod,
		pingInterval:   DefaultPingInterval,
		connectTimeout: DefaultConnectTimeout,
		silenceTimeout: DefaultSilenceTimeout,
		readPoll:       DefaultReadPoll,
		commandTimeout: DefaultCommandTimeout,
		retryInterval:  DefaultRetryInterval,
		probeTimeout:   DefaultProbeTimeout,
	}
	for _, o := range opts {
		o(m)
	}
	for i := range m.us {
		m.us[i] = failsafeMid
	}
	m.us[aux1Index] = failsafeAux1
	m.packChannels()
	return m
}

// packChannels converts m.us to ticks.
func (m *Module) packChannels() {
	for i, us := range m.us {
		m.channels.SetMicroseconds(i, us)
	}
}

// State returns the link state.
func (m *Module) State() State { m.mu.Lock(); defer m.mu.Unlock(); return m.pub.state }

// Ready reports whether the module's device info arrived.
func (m *Module) Ready() bool { return m.State() == StateReady }

// Period returns the current RC period: the module's timing sync once
// received, the default before.
func (m *Module) Period() time.Duration { m.mu.Lock(); defer m.mu.Unlock(); return m.pub.period }

// Stats returns the counters.
func (m *Module) Stats() Stats { m.mu.Lock(); defer m.mu.Unlock(); return m.pub.stats }

// Device returns the last device info the module sent.
func (m *Module) Device() crsf.DeviceInfo { m.mu.Lock(); defer m.mu.Unlock(); return m.pub.info }

func (m *Module) publish() {
	m.stats.Dropped, m.stats.BadCRC = m.parser.Dropped(), m.parser.BadCRC()
	m.stats.EchoBytes = m.echo.Dropped()
	m.mu.Lock()
	m.pub = published{state: m.state, period: m.period, stats: m.stats, info: m.info}
	m.mu.Unlock()
}

// Run drives the module until ctx is done (it then returns nil) or the link
// fails: ErrNoDevice when no device info answers within the connect timeout,
// ErrSilent when a ready module goes quiet, or the port's error. The port
// must honour SetReadTimeout: Run waits for its reader goroutine to see the
// stop request before it returns. Run does not close the port.
func (m *Module) Run(ctx context.Context) error {
	now := m.clock.Now()
	m.parser.Reset()
	m.echo = EchoFilter{}
	m.stats = Stats{}
	m.info = crsf.DeviceInfo{}
	m.state, m.period, m.offset = StateConnecting, m.defaultPeriod, 0
	m.openedAt, m.lastRx, m.next, m.nextPing = now, now, now, now
	m.ctrlLen, m.ctrlReply, m.op, m.probe, m.probed = 0, nil, nil, nil, false

	chunks := make(chan chunk, chunkQueue)
	stop := make(chan struct{})
	readErr := make(chan error, 1)
	readDone := make(chan struct{})
	go m.read(chunks, stop, readErr, readDone)
	timer := m.clock.NewTimer(0)
	reqs, cancelReqs := m.openRequests()
	defer func() {
		m.closeRequests()
		m.failPending()
		timer.Stop()
		close(stop)
		<-readDone
		m.state = StateIdle
		m.publish()
	}()

	for {
		if ctx.Err() != nil {
			return nil
		}
		now = m.clock.Now()
		m.publish()
		timer.Reset(m.deadline().Sub(now))
		select {
		case <-ctx.Done():
			return nil
		case err := <-readErr:
			return fmt.Errorf("crsf/tx: read: %w", err)
		case c := <-chunks:
			m.ingest(c.b[:c.n], m.clock.Now())
			if m.probed {
				return nil
			}
		case r := <-reqs:
			m.handleRequest(r, m.clock.Now())
		case r := <-cancelReqs:
			m.cancelRequest(r)
		case <-timer.C():
			if ctx.Err() != nil {
				return nil
			}
			if err := m.step(m.clock.Now()); err != nil {
				return err
			}
		}
	}
}

// read is the reader goroutine: it hands port reads to the loop.
func (m *Module) read(chunks chan<- chunk, stop <-chan struct{}, errc chan<- error, done chan<- struct{}) {
	defer close(done)
	if err := m.port.SetReadTimeout(m.readPoll); err != nil {
		errc <- fmt.Errorf("set read timeout: %w", err)
		return
	}
	var c chunk
	for {
		select {
		case <-stop:
			return
		default:
		}
		n, err := m.port.Read(c.b[:])
		if n == 0 && err == nil {
			time.Sleep(EmptyReadPause) // do not spin on a port that ignores its timeout
		}
		if n > 0 {
			c.n = n
			select {
			case chunks <- c:
			case <-stop:
				return
			}
		}
		if err != nil {
			select {
			case errc <- err:
			default:
			}
			return
		}
	}
}

// deadline is when the loop must wake next.
func (m *Module) deadline() time.Time {
	if m.state == StateSuspended {
		return m.wake
	}
	if m.state == StateReady {
		d := earlier(m.next, m.lastRx.Add(m.silenceTimeout))
		if m.op != nil {
			d = earlier(d, earlier(m.op.retryAt, m.op.deadline))
		}
		if m.probe != nil {
			d = earlier(d, m.probeAt)
		}
		return d
	}
	return earlier(m.nextPing, m.openedAt.Add(m.connectTimeout))
}

func earlier(a, b time.Time) time.Time {
	if b.Before(a) {
		return b
	}
	return a
}

// step does what is due at now: a ping while connecting, an RC frame when
// ready, and the timeouts.
func (m *Module) step(now time.Time) error {
	switch m.state {
	case StateConnecting:
		if !now.Before(m.nextPing) {
			n := crsf.EncodeFrameTo(&m.frame, byte(crsf.AddrTransmitter), crsf.TypePingDevices,
				[]byte{byte(crsf.AddrTransmitter), byte(crsf.AddrRemoteControl)})
			if err := m.write(n); err != nil {
				return err
			}
			m.stats.Pings++
			m.nextPing = now.Add(m.pingInterval)
		}
		if !now.Before(m.openedAt.Add(m.connectTimeout)) {
			return ErrNoDevice
		}
	case StateReady:
		if !now.Before(m.next) {
			// A control frame takes the place of one RC frame; the schedule
			// does not move.
			var err error
			if m.ctrlLen > 0 {
				err = m.sendCtrl()
			} else {
				err = m.sendRC()
			}
			if err != nil {
				return err
			}
			// Drift-free schedule; a late loop skips frames instead of bursting.
			m.next = m.next.Add(m.period + m.offset)
			m.offset = 0
			if m.next.Before(now) {
				m.next = now.Add(m.period)
			}
		}
		m.pollRequests(now)
		if !now.Before(m.lastRx.Add(m.silenceTimeout)) {
			return ErrSilent
		}
	case StateSuspended:
		// Nothing to send and nothing to supervise; the wake-up only keeps the
		// timer finite.
		if !now.Before(m.wake) {
			m.wake = now.Add(suspendedWake)
		}
	}
	return nil
}

// sendRC writes one RC frame, or none when the source declines.
func (m *Module) sendRC() error {
	if m.src != nil {
		if !m.src.RC(&m.us) {
			return nil
		}
		m.packChannels()
	}
	n := crsf.EncodeChannelsTo(&m.frame, byte(crsf.AddrTransmitter), &m.channels)
	if err := m.write(n); err != nil {
		return err
	}
	m.stats.RCSent++
	return nil
}

// write sends m.frame[:n], remembering it for the echo filter.
func (m *Module) write(n int) error {
	frame := m.frame[:n]
	if m.halfDuplex {
		m.echo.Expect(frame)
	}
	w, err := m.port.Write(frame)
	if err != nil {
		return fmt.Errorf("crsf/tx: write: %w", err)
	}
	if w != n {
		return fmt.Errorf("crsf/tx: write: %w", io.ErrShortWrite)
	}
	return nil
}

// ingest drops our echo and handles every complete frame in data.
func (m *Module) ingest(data []byte, now time.Time) {
	if m.halfDuplex {
		data = m.echo.Filter(m.filtered[:0], data)
	}
	for {
		n, ok := m.parser.Feed(data)
		data = data[n:]
		if !ok {
			return
		}
		f := m.parser.Frame()
		m.handleFrame(&f, now)
	}
}

func (m *Module) handleFrame(f *crsf.Frame, now time.Time) {
	m.stats.Parsed++
	// Our own frames (an echo that slipped through the filter) are not the
	// module's and do not prove it is alive.
	if f.Type == crsf.TypeChannelsPacked || (f.Type.IsExtended() && f.Origin() == crsf.AddrRemoteControl) {
		m.stats.Ignored++
		return
	}
	m.lastRx = now
	switch f.Type {
	case crsf.TypeLinkStats:
		if crsf.DecodeLinkStatsInto(f, &m.tele.Link) == nil {
			m.deliver(TelemetryLink)
		}
	case crsf.TypeBattery:
		if crsf.DecodeBatteryInto(f, &m.tele.Battery) == nil {
			m.deliver(TelemetryBattery)
		}
	case crsf.TypeGPS:
		if crsf.DecodeGPSInto(f, &m.tele.GPS) == nil {
			m.deliver(TelemetryGPS)
		}
	case crsf.TypeAttitude:
		if crsf.DecodeAttitudeInto(f, &m.tele.Attitude) == nil {
			m.deliver(TelemetryAttitude)
		}
	case crsf.TypeFlightMode:
		// The mode string is allocated per frame (a few per second at most).
		if fm, err := crsf.DecodeFlightMode(f); err == nil {
			m.tele.FlightMode = *fm
			m.deliver(TelemetryFlightMode)
		}
	case crsf.TypeTimingCorrect:
		var tc crsf.TimingCorrection
		if crsf.DecodeTimingCorrectionInto(f, &tc) == nil {
			m.applySync(&tc)
		}
	case crsf.TypeDeviceInfo:
		di, err := crsf.DecodeDeviceInfo(f) // allocates the name; once per answer
		if err != nil || (di.Dest != crsf.AddrRemoteControl && di.Dest != crsf.AddrBroadcast) {
			m.stats.Ignored++
			return
		}
		m.info = *di
		if m.probe != nil {
			m.probe.reply <- result{info: *di}
			m.probe = nil
		}
		if m.state == StateConnecting {
			if m.probeOnly {
				m.probed = true
				return
			}
			m.state = StateReady
			m.next = now // the first RC frame is due at once
		}
	case crsf.TypeParamEntry:
		if m.op != nil {
			if c, err := crsf.DecodeParamChunk(f); err == nil {
				m.op.onChunk(m, c, now)
			}
		}
	default:
		m.stats.Ignored++
	}
}

func (m *Module) deliver(kind TelemetryKind) {
	if m.sink != nil {
		m.tele.Kind = kind
		m.sink.Telemetry(&m.tele)
	}
}

// applySync follows the module's timing sync: the RC period becomes its packet
// interval, and one later frame moves by its offset (positive = later) so
// frames reach the module just before it transmits. A rate outside
// 0.1 ms..200 ms is ignored.
func (m *Module) applySync(tc *crsf.TimingCorrection) {
	rate := tc.UpdateInterval100ns
	if rate < minSyncRate || rate > maxSyncRate {
		return
	}
	m.period = time.Duration(rate) * 100 * time.Nanosecond
	off := time.Duration(tc.Offset100ns) * 100 * time.Nanosecond
	m.offset = min(max(off, -m.period/2), m.period/2)
}
