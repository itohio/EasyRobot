package esp32i2s

import (
	"errors"
	"fmt"
	"math"
	"sync/atomic"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/i2s"
)

// Words is the size of a block in 32-bit words, and BlockFrames the same in frames: the ring TinyGo's I2S keeps is 128 words of 32 bits per
// buffer (machine_esp32xx_i2s.go:57-58, i2sBufferWords), one word a sample, left then right (x:307-308), so 64 frames. The port hands out
// blocks of exactly that; re-blocking another size would add a copy and is not done.
const (
	Words       = 128
	BlockFrames = Words / 2
)

// Pins are the two clock pins of the port: the bit clock and the word clock (LRCK). The data pins come from the chips' lines.
type Pins struct{ SCK, WS i2s.Pin }

// Setup is what the port asks of the stream under it, in plain numbers so the logic needs no chip: the pins and the frame rate. The stream is
// full duplex, 32-bit stereo, master. The framing is not here: TinyGo takes one standard for both directions, so the port sets each
// direction's own after Configure (SetMSBShift).
type Setup struct {
	SCK, WS, SDO, SDI uint8
	Rate              uint32
}

// stream is the part of machine.I2S the port uses (port_machine.go adapts machine.I2S0 to it; the tests use a fake). Enable and the two
// stereo transfers are TinyGo's (machine_esp32xx_i2s.go:310,322,511).
type stream interface {
	// Configure sets the peripheral up and, in TinyGo, starts it (x:201-202).
	Configure(Setup) error
	ReadStereo(b []uint32) (int, error)
	WriteStereo(b []uint32) (int, error)
	Enable(on bool)
	// SetMSBShift sets the MSB shift bit of each direction, on the stopped stream: true is I2S (Philips), the MSB one bit clock after the word
	// clock edge, false is left-justified, the MSB on the edge. They are two bits, I2S_RX_CONF1_REG RX_MSB_SHIFT and I2S_TX_CONF1_REG
	// TX_MSB_SHIFT, bit 29 in both on the S3 (TRM v1.8 pp. 1063, 1069) and on the C6, so the two directions need not agree. Start's register
	// update (machine_esp32xx_i2s.go:551, 570) carries them into the clock domains.
	SetMSBShift(rx, tx bool)
	// SetRXWordSelect sets which word the receive side calls left, on the stopped stream: leftHigh false is the chip's default, the left word while
	// the word clock is low (I2S); true is the left word while it is high (left-justified, i2s.LeftJustified). It is I2S_RX_CONF_REG
	// I2S_RX_WS_IDLE_POL, bit 17, reset 0 (TRM v1.8 p.1062), the receive side's only; the transmit side keeps TinyGo's.
	SetRXWordSelect(leftHigh bool)
	// RouteMCLK puts the I2S block's master clock on a pin (MCLKOut), once Configure has set the block up.
	RouteMCLK(pin uint8) error
	// CPUHz is the CPU clock now, read-only (x/devices/sysfreq): the port checks it is one the rate table was checked for.
	CPUHz() (uint32, error)
	// Now is a monotonic clock in nanoseconds, from any fixed origin: Start takes it, and Take reads it to count the blocks the ring dropped
	// (Overruns). It must not allocate.
	Now() int64
}

// Port is i2s.Port over TinyGo's machine.I2S0 on the ESP32-S3 and ESP32-C6. The limits, as facts of TinyGo 0.43 (TG-I2S-READ.md):
//   - One copy per word per direction: Take's ReadStereo copies the DMA ring into the port's RX words (x:383-385) and Release's WriteStereo
//     copies the port's TX words into the ring (x:347-353). The RP2040 port hands out the DMA buffers themselves, with no copy.
//   - A transmit underrun plays silence and a receive overrun drops the block, both without an error (x:473-479, x:490-496), and TinyGo keeps
//     no count the port can read. Block.Seq counts this port's Takes, not skipped audio, and there are no Stats; Overruns derives a lower bound
//     of the dropped receive blocks from the clock instead.
//   - GDMA channel 0 and one CPU interrupt (line 18 on the S3, 11 on the C6) are taken inside TinyGo (machine_esp32s3_i2s.go:22,31-44,
//     machine_esp32c6_i2s.go:22,33-46), not handed in; the clock enables too (s3:47-58, c6:49-59). Take and Release block, yielding to the
//     scheduler (x:338-344, x:375-380), so call them from one goroutine.
//   - The sample rate is TinyGo's fractional divider of 160 MHz (Rate, Check); the port refuses what the user's MaxErrorPPM does not allow, and
//     SampleRate reports what the divider makes.
//   - TinyGo's I2S takes one standard for both directions (x:150-153), but the chip has an MSB shift bit for each, so the port sets receive and
//     transmit formats on their own after Configure (SetMSBShift): the only registers it writes of the block, one bit in each of the two. A line
//     is I2S or left-justified. The receive side also gets the word clock polarity of its format (SetRXWordSelect), so the left word lands in the
//     left slot; the transmit side keeps TinyGo's, which is the word clock the PCM5102A reads.
//   - TinyGo's I2S refuses a master clock output (x:123), so a line with MCLK = i2s.MCLKRatio gets its MCLKPin from MCLKOut: the same block's own
//     256 fs clock, routed to the pin through the GPIO matrix after Configure, locked to BCK and LRCK. That write is outside TinyGo's API (MCLKOut).
//
// Block.TX, after Take, holds the words of the block released before (zero for the first): write all of it or copy RX into it.
type Port struct {
	st     stream
	pins   Pins
	rx     i2s.RXLine
	tx     i2s.TXLine
	haveRX bool
	haveTX bool

	mclk [2]i2s.Pin // the master clock pins the lines asked for, NoPin when unused, the second never equal to the first

	configured bool
	started    bool
	held       bool
	seq        uint32 // the Seq of the next block Take hands out
	hz         float64
	milliHz    uint64        // hz in millihertz, from Configure: the rate blocksProduced counts the blocks the stream has made at
	t0         int64         // st.Now at Start: the origin of the overrun count
	overruns   atomic.Uint32 // Overruns: written by Take, read by any goroutine

	rxw [Words]uint32
	txw [Words]uint32
}

var (
	_ i2s.Port  = (*Port)(nil)
	_ i2s.Lines = (*Port)(nil)
)

// errTakeBeforeStart is built once so that Take does not format an error each call.
var errTakeBeforeStart = fmt.Errorf("esp32i2s: take before start: %w", devices.ErrInvalidState)

// New returns the port on the stream st and the clock pins. It allocates the Port, whose two block buffers are fields of it; nothing is touched
// until Configure. NewMachine is the one for machine.I2S0.
func New(st stream, pins Pins) (*Port, error) {
	if pins.SCK == i2s.NoPin || pins.WS == i2s.NoPin {
		return nil, fmt.Errorf("esp32i2s: the bit clock pin %d and the word clock pin %d must both be set: %w", pins.SCK, pins.WS, devices.ErrInvalidValue)
	}
	return &Port{st: st, pins: pins, mclk: [2]i2s.Pin{i2s.NoPin, i2s.NoPin}}, nil
}

// SetRX declares the receive line, before Configure. A master clock the line asks for (l.MCLK, l.MCLKPin) is routed by Configure.
func (p *Port) SetRX(l i2s.RXLine) error {
	if p.started {
		return fmt.Errorf("esp32i2s: declare a line while running: %w", devices.ErrInvalidState)
	}
	if err := checkLine(l.Pin, l.Format, l.MCLK, l.MCLKPin); err != nil {
		return err
	}
	p.rx, p.haveRX = l, true
	return nil
}

// SetTX declares the transmit line, before Configure; see SetRX.
func (p *Port) SetTX(l i2s.TXLine) error {
	if p.started {
		return fmt.Errorf("esp32i2s: declare a line while running: %w", devices.ErrInvalidState)
	}
	if err := checkLine(l.Pin, l.Format, l.MCLK, l.MCLKPin); err != nil {
		return err
	}
	p.tx, p.haveTX = l, true
	return nil
}

func checkLine(pin i2s.Pin, f i2s.Format, mclk int, mclkPin i2s.Pin) error {
	if pin == i2s.NoPin {
		return fmt.Errorf("esp32i2s: no data pin: %w", devices.ErrInvalidValue)
	}
	if f > i2s.LeftJustified {
		return fmt.Errorf("esp32i2s: format %d: %w", f, devices.ErrInvalidValue)
	}
	if mclk != 0 && (mclk != i2s.MCLKRatio || mclkPin == i2s.NoPin) {
		return fmt.Errorf("esp32i2s: master clock %d fs on pin %d: only %d fs, with a pin: %w", mclk, mclkPin, i2s.MCLKRatio, devices.ErrInvalidValue)
	}
	return nil
}

// masterClockPins lists the master clock pins of the declared lines once each, in p.mclk.
func (p *Port) masterClockPins() {
	p.mclk = [2]i2s.Pin{i2s.NoPin, i2s.NoPin}
	n := 0
	for _, l := range [...]struct {
		mclk int
		pin  i2s.Pin
	}{{p.rx.MCLK, p.rx.MCLKPin}, {p.tx.MCLK, p.tx.MCLKPin}} {
		if l.mclk == 0 || (n > 0 && p.mclk[0] == l.pin) {
			continue
		}
		p.mclk[n] = l.pin
		n++
	}
}

// Configure checks the request, sets the stream up and leaves it stopped. It refuses, before it touches the stream, a block that is not
// 64 frames, lines not declared, and a rate the divider cannot make within cfg.MaxErrorPPM (Check) or that crashes TinyGo's own arithmetic (see Rate).
func (p *Port) Configure(cfg i2s.Config) error {
	if p.started {
		return fmt.Errorf("esp32i2s: configure while running: %w", devices.ErrInvalidState)
	}
	if err := cfg.Validate(); err != nil {
		return err
	}
	if !p.haveRX || !p.haveTX {
		return fmt.Errorf("esp32i2s: declare both lines (SetRX, SetTX) before Configure: %w", devices.ErrInvalidState)
	}
	if cfg.BlockFrames != BlockFrames {
		return fmt.Errorf("esp32i2s: a block of %d frames: TinyGo's ring is %d words of 32 bits, %d frames, fixed (machine_esp32xx_i2s.go:57-58): %w",
			cfg.BlockFrames, Words, BlockFrames, devices.ErrInvalidValue)
	}
	if err := p.checkCPUClock(); err != nil {
		return err
	}
	hz, err := Check(cfg.SampleRate, cfg.MaxErrorPPM)
	if err != nil {
		return err
	}
	err = p.st.Configure(Setup{
		SCK: uint8(p.pins.SCK), WS: uint8(p.pins.WS), SDO: uint8(p.tx.Pin), SDI: uint8(p.rx.Pin),
		Rate: cfg.SampleRate,
	})
	if err != nil {
		return err
	}
	p.st.Enable(false) // TinyGo starts the stream inside Configure (x:201-202); Start does that here
	p.st.SetMSBShift(p.rx.Format == i2s.Philips, p.tx.Format == i2s.Philips)
	p.st.SetRXWordSelect(p.rx.Format == i2s.LeftJustified)
	p.masterClockPins()
	for _, pin := range p.mclk {
		if pin == i2s.NoPin {
			continue
		}
		if err := p.st.RouteMCLK(uint8(pin)); err != nil {
			return err
		}
	}
	p.hz, p.milliHz, p.configured = hz, uint64(math.Round(hz*1000)), true
	return nil
}

// The CPU clocks TinyGo's I2S divider was checked against (80, 160 and 240 MHz on the S3, 160 MHz on the C6, x/devices/sysclock's plans): the I2S source
// is the 160 MHz PLL_F160M at every one of them (ESP-IDF components/soc/esp32s3/include/soc/clk_tree_defs.h:143; esp32c6 :157). On another CPU clock
// (the crystal, the internal oscillator) whether the PLL runs is not known here, so Configure refuses rather than assume it (inferred guard).
var checkedCPUHz = [...]uint32{80_000_000, 160_000_000, 240_000_000}

func (p *Port) checkCPUClock() error {
	hz, err := p.st.CPUHz()
	if err != nil {
		return err
	}
	for _, c := range checkedCPUHz {
		if hz == c {
			return nil
		}
	}
	return errCPUClock(hz)
}

func errCPUClock(hz uint32) error {
	return fmt.Errorf("esp32i2s: the CPU runs at %d Hz; the rate table was checked at 80, 160 and 240 MHz (the I2S source is the 160 MHz PLL there): %w", hz, ErrRate)
}

// SampleRate is the frame rate TinyGo's divider makes for the configured rate, in Hz (Rate), not the rate asked for.
func (p *Port) SampleRate() float64 { return p.hz }

// Start starts the stream, and with it the numbering of blocks from 0. The transmitted audio is silence until a block is released.
func (p *Port) Start() error {
	if !p.configured || p.started {
		return fmt.Errorf("esp32i2s: start needs a configured, stopped port: %w", devices.ErrInvalidState)
	}
	p.t0 = p.st.Now()
	p.overruns.Store(0)
	p.st.Enable(true)
	p.started, p.held, p.seq = true, false, 0
	return nil
}

// Stop stops the stream; TinyGo drops what is queued (x:510). A held block is dropped.
func (p *Port) Stop() error {
	if p.started {
		p.st.Enable(false)
		p.started, p.held = false, false
	}
	return nil
}

// Take reads 64 frames into the port's RX words and hands them out with the TX words to fill. One block at a time: ErrBlockHeld until Release.
func (p *Port) Take() (i2s.Block, error) {
	if !p.started {
		return i2s.Block{}, errTakeBeforeStart
	}
	if p.held {
		return i2s.Block{}, i2s.ErrBlockHeld
	}
	n, err := p.st.ReadStereo(p.rxw[:])
	if err != nil {
		return i2s.Block{}, err
	}
	if n != Words {
		return i2s.Block{}, errShortRead
	}
	b := i2s.Block{RX: p.rxw[:], TX: p.txw[:], Seq: p.seq}
	p.seq++
	p.noteOverruns(p.st.Now(), p.seq)
	p.held = true
	return b, nil
}

var errShortRead = errors.New("esp32i2s: the stream returned a short block")

// Release writes the port's TX words to the stream. It returns ErrNotHeld for a block that is not the one out. The block is no longer held
// whether or not the write succeeds.
func (p *Port) Release(b i2s.Block) error {
	if !p.held || b.Seq != p.seq-1 {
		return i2s.ErrNotHeld
	}
	p.held = false
	_, err := p.st.WriteStereo(p.txw[:])
	return err
}
