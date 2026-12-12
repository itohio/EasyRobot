//go:build rp2040

// Command i2spass is the I2S passthrough of an RP2040 with a PCM1802 ADC board and a PCM5102A DAC board: what the ADC receives goes out
// to the DAC unchanged. It uses only the I2S peripheral (x/devices/i2s) with the two chip drivers (x/devices/pcm1802, x/devices/pcm5102a)
// and the USB serial port, with the pins and configuration of drivers/i2sloop and the lofi pedal: PCM1802 left-justified 24-bit in on
// GP13, PCM5102A out on GP12 (FMT low: I2S), BCK GP10, LRCK GP11, MCLK GP14 (256 fs for the ADC), the owner's clock (sysclock.MHz196_8: the
// system clock set to 196.8 MHz from the PLL by sysclock.Set, 48 kHz asked of the port: divider 8, 48,046.875 Hz), 64-frame blocks, the port in polled mode on core 1.
//
//	core 1   the port's blocks: copies each received block to the transmit block (i2sloop.Pass) and measures both, allocation-free.
//	core 0   once a second takes the measurements and prints one REPORT line.
//
// Serial, 115200 baud (any), one line a second:
//
//	REPORT in L|R rms=<dBFS> pk=<dBFS> ... out L|R rms=<dBFS> pk=<dBFS> ... | mismatch=<words> hazards=<n> skips=<n> drops=<n> busy=<n> lrel=<n> txstall=<n> rxstall=<n>
//	       skewodd=<n> rxbad=<n> [rxword=0x<hex> at=<index>] lag=<words>
//
// mismatch is the word pairs of the second where the sent word differs from the received one. hazards is the port's Stats.Hazards over the
// second: every block repeated (skips, busy: the re-arm was refused), every block released after the DMA had restarted on it (lrel), every
// underrun (txstall: the state machine ran out of transmit words) and overrun (rxstall: the receive FIFO was full when it had a word); it is
// the sum of those five and must be 0. drops is skips plus the blocks given up after a refused re-arm. skewodd counts runs of blocks with
// the channels offset by an odd number of words (left and right swapped) and must be 0. rxbad counts blocks with bits set in the 8 bits under
// the 24-bit sample (below -144 dBFS, a reason to look at the line, not a hazard); when there were any, rxword is the first such word of the
// latest one and at its index in the block. lag is not an error: the most words the next receive channel had moved when a finished block was
// noticed, the worst of the second (a word is 10.24 us at 48,828 Hz; a block is 128 words; 0 is under 10 us).
//
// Build: tinygo build -target=waveshare-rp2040-zero -o i2spass.uf2 ./drivers/i2spass
package main

import (
	"machine"
	"runtime/volatile"
	"strconv"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/core1"
	"github.com/itohio/EasyRobot/x/devices/dma"
	"github.com/itohio/EasyRobot/x/devices/i2s"
	"github.com/itohio/EasyRobot/x/devices/i2sloop"
	"github.com/itohio/EasyRobot/x/devices/pcm1802"
	"github.com/itohio/EasyRobot/x/devices/pcm5102a"
	"github.com/itohio/EasyRobot/x/devices/pio"
	"github.com/itohio/EasyRobot/x/devices/sysclock"
)

// Core 0 raises req to ask for a window; core 1 answers with done = the request it served, after Pass.Window is complete.
var (
	started, req, done volatile.Register32
	pass               i2sloop.Pass // core 1's until done shows the request
	port               *i2s.RP2040
)

func audio() {
	if b, err := port.Take(); err == nil { // the first block holds no valid audio
		port.Release(b)
	}
	started.Set(1)
	for {
		b, err := port.Take()
		if err != nil {
			continue
		}
		d, ok := pass.Block(req.Get(), b.RX, b.TX)
		port.Release(b)
		if ok {
			done.Set(d) // last: the window is complete
		}
	}
}

func say(s string) { machine.Serial.Write([]byte(s + "\n")) }

func f(v float64) string {
	if v < -200 {
		return "-inf"
	}
	return strconv.FormatFloat(v, 'f', 1, 64)
}
func u(v uint32) string { return strconv.FormatUint(uint64(v), 10) }

func levels(w *i2sloop.Meter, io int) string {
	l, lp := w.Level(io, 0)
	r, rp := w.Level(io, 1)
	return "L rms=" + f(l) + " pk=" + f(lp) + " R rms=" + f(r) + " pk=" + f(rp)
}

func fatal(what string, err error) {
	for {
		say("i2spass: " + what + ": " + err.Error())
		time.Sleep(time.Second)
	}
}

func main() {
	time.Sleep(time.Second) // a host has time to open the port
	var err error
	cfg := i2s.DefaultConfig()
	if cfg.BlockFrames != i2sloop.BlockFrames {
		fatal("config", devices.ErrInvalidValue)
	}
	if err = sysclock.Set(sysclock.MHz196_8); err != nil { // the owner's clock, once, before anything is configured from it: divider 8, 48,046.875 Hz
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
	adc, err := pcm1802.New(port, pcm1802.Config{DOUT: 13, MCLK: 14, Format: i2s.LeftJustified}) // the PCM1802 board's FMT0 pad is open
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
	say("i2spass: BCK GP10 LRCK GP11 DOUT GP12 DIN GP13 MCLK GP14, " + port.Clock().String() + ", " + strconv.Itoa(cfg.BlockFrames) + "-frame blocks; adc " + adc.Format().String() + " (" +
		adc.Straps().String() + "), dac " + dac.Format().String() + " (" + dac.Straps().String() + "); REPORT once a second")

	var prev i2s.Stats
	for {
		time.Sleep(time.Second)
		want := req.Get() + 1
		req.Set(want)
		for i := 0; done.Get() != want; i++ {
			if i == 500 {
				break
			}
			time.Sleep(time.Millisecond)
		}
		if done.Get() != want {
			say("REPORT no window within 0.5 s")
			continue
		}
		st := port.Stats()
		w := &pass.Window
		bad := ""
		if n := st.RXBad - prev.RXBad; n != 0 {
			bad = " rxword=0x" + strconv.FormatUint(uint64(st.RXBadWord), 16) + " at=" + u(st.RXBadIndex)
		}
		say("REPORT in " + levels(w, 0) + " out " + levels(w, 1) + " | mismatch=" + u(w.Mismatch) + " hazards=" + u(st.Hazards()-prev.Hazards()) +
			" skips=" + u(st.Skips-prev.Skips) + " drops=" + u(st.Drops-prev.Drops) + " busy=" + u(st.BusyHits-prev.BusyHits) +
			" lrel=" + u(st.LateReleases-prev.LateReleases) + " txstall=" + u(st.TXStall-prev.TXStall) + " rxstall=" + u(st.RXStall-prev.RXStall) +
			" skewodd=" + u(st.SkewOdd-prev.SkewOdd) + " rxbad=" + u(st.RXBad-prev.RXBad) + bad + " lag=" + u(st.NoticeLagMax))
		prev = st
		port.NewWindow()
	}
}
