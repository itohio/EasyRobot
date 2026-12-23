// Package elrssim is a test double for an ExpressLRS TX module on the CRSF
// side of a serial port. It answers the handset's device ping, can echo every
// byte it receives (a half-duplex single wire), and sends timing sync and
// telemetry frames when the test asks, so a test controls every event and
// needs no timers. Attach one Module to the module end of a net.Pipe.
package elrssim

import (
	"io"
	"sync"
	"sync/atomic"

	"github.com/itohio/EasyRobot/x/devices/crsf"
)

// Option configures a Module.
type Option func(*Module)

// WithEcho makes the module send every byte it receives straight back, as a
// half-duplex TX module wire does.
func WithEcho() Option { return func(m *Module) { m.echo = true } }

// Muted starts the module ignoring device pings until Unmute is called.
func Muted() Option { return func(m *Module) { m.muted.Store(true) } }

// Module is the emulated TX module.
type Module struct {
	name string
	echo bool

	muted    atomic.Bool
	pings    atomic.Int64
	rcFrames atomic.Int64
	received atomic.Int64 // bytes read from the handset
	sent     atomic.Int64 // bytes written to the handset, echo excluded

	rc chan crsf.Channels

	wmu sync.Mutex // serialises writes: replies, echo and the Send* calls
	w   io.Writer
}

// New returns a module that reports name in its device info.
func New(name string, opts ...Option) *Module {
	m := &Module{name: name, rc: make(chan crsf.Channels, 256)}
	for _, o := range opts {
		o(m)
	}
	return m
}

// Unmute makes the module answer pings again.
func (m *Module) Unmute() { m.muted.Store(false) }

// Pings counts device pings received (answered or not).
func (m *Module) Pings() int64 { return m.pings.Load() }

// RCFrames counts RC channel frames received.
func (m *Module) RCFrames() int64 { return m.rcFrames.Load() }

// Received counts the bytes read from the handset.
func (m *Module) Received() int64 { return m.received.Load() }

// Sent counts the bytes written to the handset by replies and Send*, not
// counting the echo.
func (m *Module) Sent() int64 { return m.sent.Load() }

// RC delivers the channels of every RC frame received (up to 256 queued;
// further frames are counted but not queued).
func (m *Module) RC() <-chan crsf.Channels { return m.rc }

// Serve speaks CRSF on rw (the module end of the port) until rw returns an
// error, for example because the other end was closed.
func (m *Module) Serve(rw io.ReadWriter) {
	m.wmu.Lock()
	m.w = rw
	m.wmu.Unlock()
	var p crsf.Parser
	var buf [256]byte
	for {
		n, err := rw.Read(buf[:])
		if n > 0 {
			m.received.Add(int64(n))
			if m.echo {
				m.wmu.Lock()
				_, werr := rw.Write(buf[:n])
				m.wmu.Unlock()
				if werr != nil {
					return
				}
			}
			data := buf[:n]
			for {
				k, ok := p.Feed(data)
				data = data[k:]
				if !ok {
					break
				}
				if m.handle(p.Frame()) != nil {
					return
				}
			}
		}
		if err != nil {
			return
		}
	}
}

func (m *Module) handle(f crsf.Frame) error {
	switch f.Type {
	case crsf.TypeChannelsPacked:
		m.rcFrames.Add(1)
		var ch crsf.Channels
		if crsf.UnmarshalChannelsInto(f.Payload, &ch) == nil {
			select {
			case m.rc <- ch:
			default:
			}
		}
	case crsf.TypePingDevices:
		m.pings.Add(1)
		if m.muted.Load() {
			return nil
		}
		di := &crsf.DeviceInfo{
			Dest: f.Origin(), Origin: crsf.AddrTransmitter, Name: m.name,
			SerialNumber: 0x454C5253, SoftwareVersion: 3<<16 | 5<<8 | 6, ParamCount: 6,
		}
		return m.SendFrame(crsf.SyncByte, crsf.EncodeDeviceInfo(di))
	}
	return nil
}

// SendFrame writes a frame with the given sync byte to the handset.
func (m *Module) SendFrame(sync byte, f *crsf.Frame) error {
	var b [crsf.MaxFrameSize]byte
	if len(f.Payload) > crsf.MaxPayload {
		return crsf.ErrPayloadTooLarge
	}
	n := crsf.EncodeFrameTo(&b, sync, f.Type, f.Payload)
	m.wmu.Lock()
	defer m.wmu.Unlock()
	if m.w == nil {
		return io.ErrClosedPipe
	}
	m.sent.Add(int64(n))
	_, err := m.w.Write(b[:n])
	return err
}

// SendSync sends the timing sync frame (sync byte 0xEA, as ExpressLRS does):
// rate and offset in units of 0.1 us.
func (m *Module) SendSync(rate, offset int32) error {
	return m.SendFrame(byte(crsf.AddrRemoteControl), crsf.EncodeTimingCorrection(&crsf.TimingCorrection{
		Dest: crsf.AddrRemoteControl, Origin: crsf.AddrTransmitter, UpdateInterval100ns: rate, Offset100ns: offset,
	}))
}

// SendLink sends a link statistics frame (0x14).
func (m *Module) SendLink(ls *crsf.LinkStatistics) error {
	return m.SendFrame(crsf.SyncByte, crsf.EncodeLinkStats(ls))
}

// SendBattery sends a battery frame (0x08).
func (m *Module) SendBattery(b *crsf.Battery) error {
	return m.SendFrame(crsf.SyncByte, crsf.EncodeBattery(b))
}
