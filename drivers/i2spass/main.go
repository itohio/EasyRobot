//go:build rp2040

// Command i2spass is the I2S passthrough of an RP2040 with a PCM1802 ADC board and a PCM5102A DAC board: what the ADC receives goes out
// to the DAC unchanged. It uses only the I2S port (x/devices.RP2040I2S) and the USB serial port, with the pins and configuration of
// drivers/i2sloop and the lofi pedal: PCM1802 left-justified 24-bit in on GP13, PCM5102A out on GP12, BCK GP10, LRCK GP11, MCLK GP14
// (12.288 MHz = 256 fs for the ADC), 48 kHz, 64-frame blocks, the port in polled mode on core 1.
//
//	core 1   the port's blocks: copies each received block to the transmit block (i2sloop.Pass) and measures both, allocation-free.
//	core 0   once a second takes the measurements and prints one REPORT line.
//
// Serial, 115200 baud (any), one line a second:
//
//	REPORT in L|R rms=<dBFS> pk=<dBFS> ... out L|R rms=<dBFS> pk=<dBFS> ... | mismatch=<words> skips=<n> drops=<n> late=<words> rxbad=<n>
//
// mismatch is the word pairs of the second where the sent word differs from the received one; skips, drops and rxbad are the port's own
// counters over the second, late its worst lateness.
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
	"github.com/itohio/EasyRobot/x/devices/i2sloop"
)

// Core 0 raises req to ask for a window; core 1 answers with done = the request it served, after Pass.Window is complete.
var (
	started, req, done volatile.Register32
	pass               i2sloop.Pass // core 1's until done shows the request
	port               *devices.RP2040I2S
)

func audio() {
	port.Next() // the first block holds no valid audio
	started.Set(1)
	for {
		rx, tx := port.Next()
		if d, ok := pass.Block(req.Get(), rx, tx); ok {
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
	cfg := devices.DefaultI2SConfig()
	cfg.RXFormat = devices.I2SLeftJustified // the PCM1802 board's FMT0 pad is open
	if cfg.BlockFrames != i2sloop.BlockFrames || cfg.SampleRate != i2sloop.SampleRate {
		fatal("config", devices.ErrInvalidValue)
	}
	var err error
	if port, err = devices.NewRP2040I2S(devices.RP2040I2SPins{BCK: 10, DOUT: 12, DIN: 13, MCLK: 14}); err != nil {
		fatal("port", err)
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
	say("i2spass: BCK GP10 LRCK GP11 DOUT GP12 DIN GP13 MCLK GP14, " + u(port.ActualRate()) + " Hz, " + strconv.Itoa(cfg.BlockFrames) + "-frame blocks, RX left-justified; REPORT once a second")

	var prev devices.I2SStats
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
		say("REPORT in " + levels(w, 0) + " out " + levels(w, 1) + " | mismatch=" + u(w.Mismatch) + " skips=" + u(st.Skips-prev.Skips) +
			" drops=" + u(st.Drops-prev.Drops) + " late=" + u(st.LateMax) + " rxbad=" + u(st.RXBad-prev.RXBad))
		prev = st
		port.NewWindow()
	}
}
