//go:build rp2040

// Command i2sloop is the I2S loopback test of an RP2040 with a PCM1802 ADC board and a PCM5102A DAC board: the DAC's outputs
// patched into the ADC's inputs, it sends L and R sines at -6 dBFS (48 and 24 samples a period: 1 kHz and 2 kHz at 48,000 Hz, 1,000.98 Hz and 2,001.95 Hz at the 48,046.875 Hz the port runs at) and a marker every 48,000 frames
// (x/devices/i2sloop), receives them back and prints what the loop did to them. The sines are all the loop sends: the marker (a click)
// goes out only for the 'lat' command. It uses only the I2S peripheral (x/devices/i2s) with the
// two chip drivers (x/devices/pcm1802, x/devices/pcm5102a) and the USB serial port.
//
// Pins and configuration are the lofi pedal's: PCM1802 left-justified 24-bit in on GP13, PCM5102A out on GP12 (FMT low: I2S), BCK GP10, LRCK
// GP11, MCLK GP14 (256 fs for the ADC), 64-frame blocks, the port in polled mode on core 1. The clock is the owner's (sysclock.MHz196_8: the system
// clock set to 196.8 MHz from the PLL by sysclock.Set, 48 kHz asked of the port: divider 8, 48,046.875 Hz). The banner prints the clock, the divider and the rates.
//
//	core 1   the port's blocks: fills each with the stimulus, and records the words sent and received into static buffers while a
//	         capture is on (72 blocks; a latency capture sends the marker in its first frame), allocation-free.
//	core 0   once a second asks for a capture, analyses it (i2sloop.Analyze) and prints one REPORT line; 'lat' makes the next capture a
//	         latency measurement (the only time the marker is sent); 'dump N' prints N frames of the last capture, raw.
//
// Serial, 115200 baud (any), lines:
//
//	REPORT lat=<frames>f/<µs>us|none wordoff=<words> swap=<0|1> [L|R tx=<dBFS> rx=<dBFS> gain=<dB> shift=<bits> thdn=<dB> dc=<counts>
//	       sign=<n>|n/a glitch=<n> step=<n>]x2 | skips=<n> drops=<n> skewodd=<n> rxbad=<n> lag=<words> late=<n> busy=<n> txstall=<n>
//	       rxstall=<n> hazards=<n>
//	       (lat=none without a marker, and then sign=n/a: the sign check compares the sent and received tones at the measured latency;
//	       the counters after '|' are this second's, lag is the window's most words late)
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
	"github.com/itohio/EasyRobot/x/devices/dma"
	"github.com/itohio/EasyRobot/x/devices/i2s"
	"github.com/itohio/EasyRobot/x/devices/i2sloop"
	"github.com/itohio/EasyRobot/x/devices/pio"
	"github.com/itohio/EasyRobot/x/devices/sysclock"
)

// Core 1 -> core 0 and back. One writer per word: core 0 raises capReq to ask for a capture; core 1 answers with capDone = the
// request it served, after the buffers are complete; core 0 reads them only then.
var (
	started, capReq, capDone volatile.Register32
	capLat                   volatile.Register32 // 1: the request in capReq is a latency measurement (written before capReq)
	capture                  i2sloop.Capture     // core 1's until capDone shows the request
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
		done, ok := capture.Block(capReq.Get(), capLat.Get() != 0, b.RX, b.TX)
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

func channel(name string, c i2sloop.Channel, marker bool) string {
	sign := "n/a" // compared at the latency: without a marker there is none, and a loop with a delay shows false sign errors
	if marker {
		sign = n(c.SignErrors)
	}
	return name + " tx=" + f(c.TXLevel, 2) + " rx=" + f(c.RXLevel, 2) + " gain=" + f(c.Gain, 2) + " shift=" + n(c.Shift) + " thdn=" + f(c.THDN, 1) +
		" dc=" + n(int(c.DC)) + " sign=" + sign + " glitch=" + n(c.Glitches) + " step=" + n(c.Steps)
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
	return "REPORT lat=" + lat + " wordoff=" + n(r.LatencyWords) + " swap=" + swap + " " + channel("L", r.Ch[0], r.Marker) + " " + channel("R", r.Ch[1], r.Marker) +
		" | skips=" + u(st.Skips-prev.Skips) + " drops=" + u(st.Drops-prev.Drops) + " skewodd=" + u(st.SkewOdd-prev.SkewOdd) +
		" rxbad=" + u(st.RXBad-prev.RXBad) + " lag=" + u(st.NoticeLagMax) + " late=" + u(st.LateReleases-prev.LateReleases) +
		" busy=" + u(st.BusyHits-prev.BusyHits) + " txstall=" + u(st.TXStall-prev.TXStall) + " rxstall=" + u(st.RXStall-prev.RXStall) +
		" hazards=" + u(st.Hazards()-prev.Hazards())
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

// latNext is set by the 'lat' command: the next capture is a latency measurement (core 0 only).
var latNext bool

// command reads the serial port and runs 'dump N' and 'lat' lines.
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
		} else if string(*buf) == "lat" {
			latNext = true
			say("lat: the next capture sends the marker")
		} else if len(*buf) > 0 {
			say("unknown command: dump N, lat")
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
	adc, dac, err := declareChips(port) // chips_analog.go; chips_digital.go with -tags digitalloop
	if err != nil {
		fatal("chips", err)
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
	say("i2sloop: BCK GP10 LRCK GP11 DOUT GP12 DIN GP13 MCLK GP14, " + port.Clock().String() + ", " + n(cfg.BlockFrames) + "-frame blocks; " + wiring + "; adc " + adc.Format().String() + " (" +
		adc.Straps().String() + "), dac " + dac.Format().String() + " (" + dac.Straps().String() + "); L " + f(tl, 2) + " Hz R " + f(tr, 2) +
		" Hz at -6 dBFS (48 and 24 samples a period), no marker unless 'lat'; REPORT once a second, 'lat', 'dump N'")

	var cmd []byte
	var prev i2s.Stats
	for {
		want := capReq.Get() + 1
		if latNext {
			capLat.Set(1)
			latNext = false
		} else {
			capLat.Set(0)
		}
		capReq.Set(want)                         // after capLat: core 1 reads the request first, then the kind
		for i := 0; capDone.Get() != want; i++ { // a listening capture starts at the next block, a latency one within 3 blocks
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
