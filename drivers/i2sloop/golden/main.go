//go:build rp2040

// Command golden is the bit-exact capture of the i2s port's digital loop: the port's receive line is its own transmit pin (GP12, I2S framing
// on both), no converter and no cable, so what the DMA and the PIO sent comes back whole, and the words received are the words sent a fixed
// number of words later. It is the reference the i2s refactor is held to: a capture before a change and one after must be the same text.
//
// It is a separate image from drivers/i2sloop (which it shares its pins, clock and configuration with) so that the loopback test is
// untouched. The device (x/devices/i2s) needs no change for it: the port already accepts one pin for both lines, and the chips' drivers are
// declared on it as in drivers/i2sloop's -tags digitalloop.
//
// The audio core sends a pseudo-random word stream that is a function of the word's index since the start (gold.Word), records blocks 16 to
// 79 of it (words sent and received) and, once they are in, finds how many words late the received stream is, and from then on counts every
// received word that is not the word sent that many words before. The window and the stream do not depend on when the host asks.
//
// Serial, 115200 baud (any), lines:
//
//	GOLD blocks=<n> lag=<words|-1> checked=<words> bad=<n> firstbad=<word index|none> skips=<n> drops=<n> skewodd=<n> rxbad=<n> late=<n>
//	     busy=<n> txstall=<n> rxstall=<n> hazards=<n>      once a second (cumulative since start; lag=-1 until the window is in)
//	GOLDEN frames=<n> first=<frame> lag=<words>, 'D <i> <txL> <txR> <rxL> <rxR>' lines, GOLDEN end      for the command 'dump' (once the window is in)
//
// The host side is drivers/i2sloop/golden/goldcheck. Build:
//
//	tinygo build -target=waveshare-rp2040-zero -o i2sloop-dl.uf2 ./drivers/i2sloop/golden
package main

import (
	"machine"
	"runtime/volatile"
	"strconv"
	"time"

	"github.com/itohio/EasyRobot/drivers/i2sloop/golden/gold"
	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/core1"
	"github.com/itohio/EasyRobot/x/devices/dma"
	"github.com/itohio/EasyRobot/x/devices/i2s"
	"github.com/itohio/EasyRobot/x/devices/pcm1802"
	"github.com/itohio/EasyRobot/x/devices/pcm5102a"
	"github.com/itohio/EasyRobot/x/devices/pio"
	"github.com/itohio/EasyRobot/x/devices/sysclock"
)

var (
	started volatile.Register32
	port    *i2s.RP2040
	run     *gold.Runner // core 1 writes it; core 0 reads the capture only after ready, and the counters (single words) any time
	ready   volatile.Register32
)

func audio() {
	if b, err := port.Take(); err == nil { // the first block holds no valid audio: the stream starts at the second
		port.Release(b)
	}
	started.Set(1)
	for {
		b, err := port.Take()
		if err != nil {
			continue
		}
		run.Block(b.RX, b.TX)
		port.Release(b)
		if run.Ready() && ready.Get() == 0 {
			ready.Set(1) // last: the window is complete
		}
	}
}

func say(s string) { machine.Serial.Write([]byte(s + "\n")) }

func u(v uint32) string { return strconv.FormatUint(uint64(v), 10) }

func counters() string {
	st := port.Stats()
	first := "none"
	if run.Bad() > 0 {
		first = u(run.FirstBad())
	}
	return "GOLD blocks=" + u(run.Blocks()) + " lag=" + strconv.Itoa(run.Lag()) + " checked=" + u(run.Checked()) + " bad=" + u(run.Bad()) + " firstbad=" + first +
		" skips=" + u(st.Skips) + " drops=" + u(st.Drops) + " skewodd=" + u(st.SkewOdd) + " rxbad=" + u(st.RXBad) + " late=" + u(st.LateReleases) +
		" busy=" + u(st.BusyHits) + " txstall=" + u(st.TXStall) + " rxstall=" + u(st.RXStall) + " hazards=" + u(st.Hazards())
}

const hexDigits = "0123456789abcdef"

// dump prints the window, 16 frames to a write so the serial port's buffer takes each whole.
func dump() {
	if ready.Get() == 0 {
		say("dump: the window is not in yet")
		return
	}
	c := run.Capture()
	say("GOLDEN frames=" + strconv.Itoa(len(c.TX)/2) + " first=" + u(c.First) + " lag=" + strconv.Itoa(c.Lag))
	var line []byte
	for i := 0; i < len(c.TX)/2; i++ {
		line = append(line, 'D', ' ')
		line = strconv.AppendInt(line, int64(i), 10)
		for _, w := range [4]uint32{c.TX[2*i], c.TX[2*i+1], c.RX[2*i], c.RX[2*i+1]} {
			line = append(line, ' ')
			for sh := 28; sh >= 0; sh -= 4 {
				line = append(line, hexDigits[w>>uint(sh)&15])
			}
		}
		line = append(line, '\n')
		if i%16 == 15 || i == len(c.TX)/2-1 {
			machine.Serial.Write(line)
			line = line[:0]
		}
	}
	say("GOLDEN end")
	say(counters())
}

func command(buf *[]byte) {
	for machine.Serial.Buffered() > 0 {
		b, _ := machine.Serial.ReadByte()
		if b != '\n' && b != '\r' {
			*buf = append(*buf, b)
			continue
		}
		switch string(*buf) {
		case "dump":
			dump()
		case "":
		default:
			say("unknown command: dump")
		}
		*buf = (*buf)[:0]
	}
}

func fatal(what string, err error) {
	for {
		say("golden: " + what + ": " + err.Error())
		time.Sleep(time.Second)
	}
}

func main() {
	time.Sleep(time.Second) // a host has time to open the port
	var err error
	cfg := i2s.DefaultConfig()
	if cfg.BlockFrames != gold.BlockFrames {
		fatal("config", devices.ErrInvalidValue)
	}
	if err = sysclock.Set(sysclock.MHz196_8); err != nil { // the owner's clock, once, before anything is configured from it
		fatal("system clock", err)
	}
	txDMA, err := dma.Chip.ClaimPair() // the port's DMA channels, claimed here and handed over: transmit first (0,1), then receive (2,3)
	if err != nil {
		fatal("dma", err)
	}
	rxDMA, err := dma.Chip.ClaimPair()
	if err != nil {
		fatal("dma", err)
	}
	progPIO, err := pio.PIO0.Claim(i2s.PIOStateMachines, i2s.PIOSlots) // the port's PIO state machines and instruction slots (0,1 and from 0)
	if err != nil {
		fatal("pio", err)
	}
	if port, err = i2s.New(i2s.ClockPins{BCK: 10}, txDMA, rxDMA, progPIO); err != nil {
		fatal("port", err)
	}
	// the digital loop: the receive line is the transmit pin GP12, both I2S (as drivers/i2sloop -tags digitalloop)
	adc, err := pcm1802.New(port, pcm1802.Config{DOUT: 12, MCLK: 14, Format: i2s.Philips})
	if err != nil {
		fatal("adc", err)
	}
	dac, err := pcm5102a.New(port, pcm5102a.Config{DIN: 12})
	if err != nil {
		fatal("dac", err)
	}
	if err = port.SetPolled(true); err != nil {
		fatal("polled", err)
	}
	if err = port.Configure(cfg); err != nil {
		fatal("configure", err)
	}
	run = gold.NewRunner() // allocates the window: before core 1 starts
	if err = port.Start(); err != nil {
		fatal("start", err)
	}
	core1.Start(audio)
	for i := 0; started.Get() == 0; i++ {
		if i == 1500 {
			fatal("core 1", devices.ErrInvalidState)
		}
		time.Sleep(time.Millisecond)
	}
	say("golden: digital loop, the port reads its own data pin GP12 (" + adc.Format().String() + " in, " + dac.Format().String() + " out), BCK GP10 LRCK GP11 MCLK GP14, " +
		port.Clock().String() + ", 64-frame blocks; window blocks 16 to 79 of a word stream from index 0; GOLD once a second, 'dump'")
	var cmd []byte
	for {
		time.Sleep(time.Second)
		say(counters())
		command(&cmd)
	}
}
