package tx

import (
	"context"
	"errors"
	"io"
	"time"

	"github.com/itohio/EasyRobot/x/devices/crsf"
)

// Port is the serial port to an ExpressLRS TX module: bytes in and out, and a
// read timeout so the module's reader can notice a stop request. Read returns
// (0, nil) when the timeout expires.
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

func (f ChannelSourceFunc) RC(us *[crsf.NumChannels]uint16) bool { return f(us) }

// TelemetryKind says which field of Telemetry is fresh.
type TelemetryKind uint8

const (
	TelemetryLink TelemetryKind = iota + 1
	TelemetryBattery
	TelemetryGPS
	TelemetryAttitude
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

func (f TelemetrySinkFunc) Telemetry(t *Telemetry) { f(t) }

// State is the module link state.
type State uint8

const (
	StateIdle State = iota
	StateConnecting
	StateReady
)

// Stats are counters of one Module.
type Stats struct {
	RCSent    uint32 // RC frames written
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
	ErrNoDevice = errors.New("crsf/tx: no device info from the TX module (check wiring, baud rate and half-duplex)")
	ErrSilent   = errors.New("crsf/tx: TX module stopped answering")
)

// ModuleOption configures a Module.
type ModuleOption func(*Module)

// WithClock replaces the system clock.
func WithClock(c Clock) ModuleOption { return func(m *Module) {} }

// WithHalfDuplex drops the echo of our own bytes on a single-wire link.
func WithHalfDuplex(on bool) ModuleOption { return func(m *Module) {} }

// WithDefaultPeriod sets the RC period used until the first timing sync.
func WithDefaultPeriod(d time.Duration) ModuleOption { return func(m *Module) {} }

// WithPingInterval sets the device ping period while connecting.
func WithPingInterval(d time.Duration) ModuleOption { return func(m *Module) {} }

// WithConnectTimeout sets how long to wait for the first device info.
func WithConnectTimeout(d time.Duration) ModuleOption { return func(m *Module) {} }

// WithSilenceTimeout sets how long a ready module may stay silent.
func WithSilenceTimeout(d time.Duration) ModuleOption { return func(m *Module) {} }

// WithReadPoll sets the port read timeout the reader uses to notice a stop.
func WithReadPoll(d time.Duration) ModuleOption { return func(m *Module) {} }

// Module drives an ExpressLRS TX module over a Port.
type Module struct{}

// NewModule returns a Module; src and sink may be nil.
func NewModule(port Port, src ChannelSource, sink TelemetrySink, opts ...ModuleOption) *Module {
	return &Module{}
}

// Run drives the module until ctx is done (nil) or the link fails.
func (m *Module) Run(ctx context.Context) error { return errors.New("not implemented") }

func (m *Module) State() State            { return StateIdle }
func (m *Module) Ready() bool             { return false }
func (m *Module) Period() time.Duration   { return 0 }
func (m *Module) Stats() Stats            { return Stats{} }
func (m *Module) Device() crsf.DeviceInfo { return crsf.DeviceInfo{} }

// sendRC writes one RC frame; used by the allocation test and benchmark.
func (m *Module) sendRC(now time.Time) error { return nil }

type echoFilter struct{}

func (e *echoFilter) expect(frame []byte)          {}
func (e *echoFilter) filter(out, in []byte) []byte { return append(out, in...) }
func (e *echoFilter) pending() int                 { return 0 }
