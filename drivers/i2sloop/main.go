//go:build rp2040

// Command i2sloop is the I2S loopback test of an RP2040 with a PCM1802 ADC board and a PCM5102A DAC board: the DAC's outputs
// patched into the ADC's inputs, it sends L and R sines at -6 dBFS (1 kHz and 2 kHz at 48,000 Hz; 1,000.98 Hz and 2,001.95 Hz at the 48,046.875 Hz the port runs at) and a marker every 48,000 frames
// (x/devices/i2sloop), receives them back and prints what the loop did to them. It uses only the I2S peripheral (x/devices/i2s) with the
// two chip drivers (x/devices/pcm1802, x/devices/pcm5102a) and the USB serial port.
//
// Pins and configuration are the lofi pedal's: PCM1802 left-justified 24-bit in on GP13, PCM5102A out on GP12 (FMT low: I2S), BCK GP10, LRCK
// GP11, MCLK GP14 (256 fs for the ADC), 48 kHz, 64-frame blocks, the port in polled mode on core 1. The system clock is set so that one
// integer divider makes 48 kHz (i2s.PLLFor): at TinyGo's 200 MHz none does. The banner prints the clock, the divider and the rates.
//
//	core 1   the port's blocks: fills each with the stimulus, and records the words sent and received into static buffers while a
//	         capture is on (it starts at the marker, 72 blocks), allocation-free.
//	core 0   once a second asks for a capture, analyses it (i2sloop.Analyze) and prints one REPORT line; 'dump N' prints N frames of the
//	         last capture, raw.
//
// Serial, 115200 baud (any), lines:
//
//	REPORT lat=<frames>f/<µs>us wordoff=<words> swap=<0|1> [L|R tx=<dBFS> rx=<dBFS> gain=<dB> shift=<bits> thdn=<dB> dc=<counts> sign=<n>
//	       glitch=<n> step=<n>]x2 | skips=<n> drops=<n> skewodd=<n> rxbad=<n> late=<words>
//	DUMP N frames, then 'D <frame> <txL> <txR> <rxL> <rxR>' (8 hex digits each: the slot words, frame 0 is the marker's), then 'DUMP end'
//
// Build: tinygo build -target=waveshare-rp2040-zero -o i2sloop.uf2 ./drivers/i2sloop
package main

import (
	"machine"
	"runtime/volatile"
	"strconv"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/core1"
	"github.com/itohio/EasyRobot/x/devices/i2s"
	"github.com/itohio/EasyRobot/x/devices/i2sloop"
	"github.com/itohio/EasyRobot/x/devices/pcm1802"
	"github.com/itohio/EasyRobot/x/devices/pcm5102a"
)

// Core 1 -> core 0 and back. One writer per word: core 0 raises capReq to ask for a capture; core 1 answers with capDone = the
// request it served, after the buffers are complete; core 0 reads them only then.
var (
	started, capReq, capDone volatile.Register32
	capture                  i2sloop.Capture // core 1's until capDone shows the request
	port                     *i2s.RP2040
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
		done, ok := capture.Block(capReq.Get(), b.RX, b.TX)
		port.Release(b)
		if ok {
			capDone.Set(done) // last: the buffers are complete
		}
	}
}

func say(s string) { machine.Serial.Write([]byte(s + "\n")) }

func f(v float64, d int) string { return strconv.FormatFloat(v, 'f', d, 64) }
func n(v int) string            { return strconv.Itoa(v) }
func u(v uint32) string         { return strconv.FormatUint(uint64(v), 10) }

func channel(name string, c i2sloop.Channel) string {
	return name + " tx=" + f(c.TXLevel, 2) + " rx=" + f(c.RXLevel, 2) + " gain=" + f(c.Gain, 2) + " shift=" + n(c.Shift) + " thdn=" + f(c.THDN, 1) +
		" dc=" + n(int(c.DC)) + " sign=" + n(c.SignErrors) + " glitch=" + n(c.Glitches) + " step=" + n(c.Steps)
}

func report(r i2sloop.Report, st, prev i2s.Stats) string {
	if !r.Valid {
		return "REPORT invalid capture"
	}
	lat := "none"
	if r.Marker {
		lat = f(float64(r.LatencyWords)/2, 1) + "f/" + f(r.LatencyUS(port.SampleRate()), 0) + "us"
	}
	swap := "0"
	if r.Swap {
		swap = "1"
	}
	return "REPORT lat=" + lat + " wordoff=" + n(r.LatencyWords) + " swap=" + swap + " " + channel("L", r.Ch[0]) + " " + channel("R", r.Ch[1]) +
		" | skips=" + u(st.Skips-prev.Skips) + " drops=" + u(st.Drops-prev.Drops) + " skewodd=" + u(st.SkewOdd-prev.SkewOdd) +
		" rxbad=" + u(st.RXBad-prev.RXBad) + " late=" + u(st.LateMax)
}

const hexDigits = "0123456789abcdef"

// dump prints frames of the last capture, 16 frames to a write, so the serial port's buffer takes each whole and a reader gets all
// of them.
func dump(frames int) {
	frames = min(frames, i2sloop.CaptureFrames)
	say("DUMP " + n(frames) + " frames: D frame txL txR rxL rxR, slot words in hex, frame 0 is the marker's")
	var line []byte
	for i := 0; i < frames; i++ {
		line = append(line, 'D', ' ')
		line = strconv.AppendInt(line, int64(i), 10)
		for _, w := range [4]uint32{capture.TX[2*i], capture.TX[2*i+1], capture.RX[2*i], capture.RX[2*i+1]} {
			line = append(line, ' ')
			for sh := 28; sh >= 0; sh -= 4 {
				line = append(line, hexDigits[w>>uint(sh)&15])
			}
		}
		line = append(line, '\n')
		if i%16 == 15 || i == frames-1 {
			machine.Serial.Write(line)
			line = line[:0]
		}
	}
	say("DUMP end")
}

// command reads the serial port and runs 'dump N' lines.
func command(buf *[]byte) {
	for machine.Serial.Buffered() > 0 {
		b, _ := machine.Serial.ReadByte()
		if b != '\n' && b != '\r' {
			*buf = append(*buf, b)
			continue
		}
		var frames int
		if len(*buf) > 5 && string((*buf)[:5]) == "dump " {
			frames, _ = strconv.Atoi(string((*buf)[5:]))
		}
		if frames > 0 {
			dump(frames)
		} else if len(*buf) > 0 {
			say("unknown command: dump N")
		}
		*buf = (*buf)[:0]
	}
}

func fatal(what string, err error) {
	for {
		say("i2sloop: " + what + ": " + err.Error())
		time.Sleep(time.Second)
	}
}

func main() {
	pll, _, err := i2s.PLLFor(i2sloop.SampleRate)
	if err == nil {
		err = i2s.SetSystemClock(pll)
	}
	time.Sleep(time.Second) // a host has time to open the port
	if err != nil {
		fatal("system clock", err)
	}
	cfg := i2s.DefaultConfig()
	if cfg.BlockFrames != i2sloop.BlockFrames || cfg.SampleRate != i2sloop.SampleRate {
		fatal("config", devices.ErrInvalidValue)
	}
	if port, err = i2s.New(i2s.ClockPins{BCK: 10}); err != nil {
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
	tl, tr := i2sloop.Tones(port.SampleRate())
	say("i2sloop: BCK GP10 LRCK GP11 DOUT GP12 DIN GP13 MCLK GP14, " + port.Clock().String() + ", " + n(cfg.BlockFrames) + "-frame blocks; adc " + adc.Format().String() + " (" +
		adc.Straps().String() + "), dac " + dac.Format().String() + " (" + dac.Straps().String() + "); L " + f(tl, 2) + " Hz R " + f(tr, 2) +
		" Hz at -6 dBFS (48 and 24 samples a period), marker every 48000 frames; REPORT once a second, 'dump N'")

	var cmd []byte
	var prev i2s.Stats
	for {
		want := capReq.Get() + 1
		capReq.Set(want)
		for i := 0; capDone.Get() != want; i++ { // the capture starts at the next marker, within a second
			if i == 2500 {
				say("REPORT no capture within 2.5 s")
				break
			}
			time.Sleep(time.Millisecond)
		}
		if capDone.Get() != want {
			continue
		}
		st := port.Stats()
		say(report(i2sloop.Analyze(capture.TX[:], capture.RX[:]), st, prev))
		prev = st
		port.NewWindow()
		command(&cmd)
	}
}
