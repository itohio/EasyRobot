//go:build rp2040

// Command i2slpf is the I2S passthrough with a low-pass filter you turn, on an RP2040 with a PCM1802 ADC board and a PCM5102A DAC board:
// what the ADC receives goes through EasyRobot's IIR low-pass (x/math/filter/iir, driven by x/devices/i2slpf) to the DAC. A rotary
// encoder sets the cutoff (100 Hz to 20 kHz, 64 log steps, one a detent), a click switches the filter on and off, and a 128x64 OLED
// shows the output's waveform, standing still, with the cutoff and ON/OFF. It tests the I2S port's buffers and fixed-size-block DSP
// together.
//
// Pins are the lofi pedal's: I2S BCK GP10, LRCK GP11, DOUT GP12, DIN GP13, MCLK GP14 (12.288 MHz = 256 fs for the ADC), 48 kHz,
// 64-frame blocks, PCM1802 left-justified, the port polled on core 1; OLED SSD1306 on I2C0 SDA GP4 / SCL GP5 at 0x3C; encoder A GP6,
// B GP7, push GP8.
//
//	core 1   the port's blocks: the filter (static state, no heap), the output scope ring, the level meter, and the cycles each block's
//	         work took, counted with the core's own SysTick. It reads the control word once per block.
//	core 0   the encoder, the button, the OLED (the scope ring's copy, triggered on a rising zero crossing) and, once a second, the
//	         REPORT line, with the same request/done hand-shake as drivers/i2spass.
//
// Serial, 115200 baud (any), one line a second:
//
//	REPORT hz=<cutoff> step=<0..63> on=<0|1> in L|R rms=<dBFS> pk=<dBFS> ... out L|R rms=<dBFS> pk=<dBFS> ... | core1 avg=<cycles>
//	       max=<cycles> budget=<cycles> blocks=<n> | skips=<n> drops=<n> late=<words> rxbad=<n>
//
// levels are over the second, '-inf' for silence; core1 cycles are of one block's whole work (filter, scope, meter) against the budget,
// the core cycles one block's time holds (64 frames at 48 kHz). skips, drops and rxbad are the port's own counters over the second,
// late its worst lateness.
//
// Build: tinygo build -target=waveshare-rp2040-zero -o i2slpf.uf2 ./drivers/i2slpf
package main

import (
	"device/arm"
	"image/color"
	"machine"
	"runtime/volatile"
	"strconv"
	"time"

	"tinygo.org/x/drivers/ssd1306"
	"tinygo.org/x/tinyfont"
	"tinygo.org/x/tinyfont/proggy"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/core1"
	"github.com/itohio/EasyRobot/x/devices/encoder"
	"github.com/itohio/EasyRobot/x/devices/i2sloop"
	"github.com/itohio/EasyRobot/x/devices/i2slpf"
)

// Core 0 <-> core 1. One writer per word: core 0 writes ctl and req; core 1 writes started, done and, before done, win.
var (
	started, ctl, req, done volatile.Register32
	port                    *devices.RP2040I2S
	filter                  *i2slpf.Filter // built on core 0 before core 1 starts, core 1's after
	scope                   i2slpf.Scope   // core 1 feeds it, core 0 copies it
	win                     window         // core 1 writes it before done shows the request; core 0 reads it after
)

// ctl: bits 0..7 the cutoff step, bit 8 the filter on.
const ctlOn = 1 << 8

// window is what core 1 publishes for a request: the levels, the cycles and the blocks since the last one.
type window struct {
	meter  i2sloop.Meter
	blocks uint32
	cycSum uint32
	cycMax uint32
}

func audio() {
	// the core's own SysTick as a free-running 24-bit cycle counter
	arm.SYST.SYST_RVR.Set(0xFFFFFF)
	arm.SYST.SYST_CVR.Set(0)
	arm.SYST.SYST_CSR.Set(arm.SYST_CSR_CLKSOURCE | arm.SYST_CSR_ENABLE)

	var cur window
	var served uint32
	port.Next() // the first block holds no valid audio
	started.Set(1)
	for {
		rx, tx := port.Next()
		c := ctl.Get()
		t0 := arm.SYST.SYST_CVR.Get()
		filter.Block(int(c&0xFF), c&ctlOn != 0, rx, tx)
		scope.Feed(tx)
		cur.meter.Block(rx, tx)
		cyc := (t0 - arm.SYST.SYST_CVR.Get()) & 0xFFFFFF
		cur.blocks++
		cur.cycSum += cyc
		if cyc > cur.cycMax {
			cur.cycMax = cyc
		}
		if r := req.Get(); r != served {
			win = cur
			cur = window{}
			served = r
			done.Set(r) // last: win is complete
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
func n(v int) string    { return strconv.Itoa(v) }
func u(v uint32) string { return strconv.FormatUint(uint64(v), 10) }

func levels(m *i2sloop.Meter, io int) string {
	l, lp := m.Level(io, 0)
	r, rp := m.Level(io, 1)
	return "L rms=" + f(l) + " pk=" + f(lp) + " R rms=" + f(r) + " pk=" + f(rp)
}

func report(w *window, c, budget uint32, st, prev devices.I2SStats) string {
	on := "0"
	if c&ctlOn != 0 {
		on = "1"
	}
	step := int(c & 0xFF)
	var avg uint32
	if w.blocks > 0 {
		avg = w.cycSum / w.blocks
	}
	return "REPORT hz=" + n(i2slpf.Cutoff(step)) + " step=" + n(step) + " on=" + on + " in " + levels(&w.meter, 0) + " out " + levels(&w.meter, 1) +
		" | core1 avg=" + u(avg) + " max=" + u(w.cycMax) + " budget=" + u(budget) + " blocks=" + u(w.blocks) +
		" | skips=" + u(st.Skips-prev.Skips) + " drops=" + u(st.Drops-prev.Drops) + " late=" + u(st.LateMax) + " rxbad=" + u(st.RXBad-prev.RXBad)
}

func fatal(what string, err error) {
	for {
		say("i2slpf: " + what + ": " + err.Error())
		time.Sleep(time.Second)
	}
}

var (
	black = color.RGBA{0, 0, 0, 255}
	white = color.RGBA{255, 255, 255, 255}
)

// The display: a header line (cutoff, ON/OFF, the trace's gain) and the trace below it, 50 rows around the centre line.
const (
	traceTop    = 14
	traceBottom = 63
	traceMid    = (traceTop + traceBottom) / 2
	traceHalf   = (traceBottom - traceTop) / 2
)

var snap [i2slpf.Snapshot]int16

// draw copies the scope ring, finds the trigger, and draws the header and the trace.
func draw(d *ssd1306.Device, c uint32) {
	have := scope.Copy(&snap)
	d.ClearBuffer()
	step := int(c & 0xFF)
	head := n(i2slpf.Cutoff(step)) + " Hz"
	state := "OFF"
	if c&ctlOn != 0 {
		state = "ON"
	}
	tinyfont.WriteLine(d, &proggy.TinySZ8pt7b, 0, 10, head, white)
	tinyfont.WriteLine(d, &proggy.TinySZ8pt7b, 76, 10, state, white)

	if have == i2slpf.Snapshot {
		start, _ := i2slpf.Trigger(snap[:], i2slpf.Width)
		trace := snap[start : start+i2slpf.Width]
		peak := 0
		for _, v := range trace {
			peak = max(peak, int(v), -int(v))
		}
		g := i2slpf.Gain(peak)
		tinyfont.WriteLine(d, &proggy.TinySZ8pt7b, 104, 10, "x"+n(g), white)
		for x := 0; x < i2slpf.Width; x += 4 { // the centre line, dotted
			d.SetPixel(int16(x), traceMid, white)
		}
		prev := y(int(trace[0]), g)
		for x, v := range trace {
			yy := y(int(v), g)
			lo, hi := min(prev, yy), max(prev, yy) // join this column to the last one, so a steep edge is a line
			for r := lo; r <= hi; r++ {
				d.SetPixel(int16(x), int16(r), white)
			}
			prev = yy
		}
	}
	d.Display()
}

// y is the display row of a 16-bit sample at gain g (positive up).
func y(v, g int) int {
	r := traceMid - v*g*traceHalf/32768
	return min(max(r, traceTop), traceBottom)
}

func main() {
	time.Sleep(time.Second) // a host has time to open the port
	cfg := devices.DefaultI2SConfig()
	cfg.RXFormat = devices.I2SLeftJustified // the PCM1802 board's FMT0 pad is open
	if cfg.BlockFrames != i2slpf.BlockFrames || cfg.SampleRate != i2slpf.SampleRate {
		fatal("config", devices.ErrInvalidValue)
	}

	filter = i2slpf.NewFilter(i2slpf.NewBank()) // allocates: before core 1 starts
	step, on := i2slpf.Steps-1, true            // 20 kHz: nearly transparent
	state := func() uint32 {
		c := uint32(step)
		if on {
			c |= ctlOn
		}
		return c
	}
	ctl.Set(state())

	machine.I2C0.Configure(machine.I2CConfig{SDA: machine.Pin(4), SCL: machine.Pin(5), Frequency: 400 * machine.KHz})
	oled := ssd1306.NewI2C(machine.I2C0)
	oled.Configure(ssd1306.Config{Address: 0x3C, Width: 128, Height: 64})

	enc := encoder.New(devices.NewTinyGoPin(machine.Pin(6)), devices.NewTinyGoPin(machine.Pin(7)), encoder.Config{})
	if err := enc.Configure(); err != nil {
		fatal("encoder", err)
	}
	push := machine.Pin(8)
	push.Configure(machine.PinConfig{Mode: machine.PinInputPullup})

	var err error
	if port, err = devices.OpenRP2040I2S(devices.RP2040I2SPins{BCK: 10, DOUT: 12, DIN: 13, MCLK: 14}, cfg); err != nil {
		fatal("port", err)
	}
	core1.Start(audio)
	for i := 0; started.Get() == 0; i++ {
		if i == 1500 {
			fatal("core 1", devices.ErrInvalidState)
		}
		time.Sleep(time.Millisecond)
	}
	budget := uint32(uint64(machine.CPUFrequency()) * i2slpf.BlockFrames / i2slpf.SampleRate)
	say("i2slpf: BCK GP10 LRCK GP11 DOUT GP12 DIN GP13 MCLK GP14, " + u(port.ActualRate()) + " Hz, " + n(cfg.BlockFrames) + "-frame blocks, RX left-justified; " +
		"OLED GP4/GP5 0x3C, encoder GP6/GP7 push GP8; low-pass " + n(i2slpf.MinHz) + " Hz..20 kHz in " + n(i2slpf.Steps) + " steps; REPORT once a second")

	const countsPerDetent = 4
	lastPos := enc.Position()
	pressed := false
	var prev devices.I2SStats
	var reqN uint32
	nextDraw := time.Now()
	nextReport := time.Now().Add(time.Second)
	for {
		time.Sleep(2 * time.Millisecond)
		if d := int((enc.Position() - lastPos) / countsPerDetent); d != 0 {
			lastPos += int64(d) * countsPerDetent
			step = min(max(step+d, 0), i2slpf.Steps-1)
			ctl.Set(state())
		}
		if !push.Get() {
			if !pressed {
				time.Sleep(3 * time.Millisecond) // still down after 3 ms: a press, not a bounce
				if !push.Get() {
					pressed = true
					on = !on
					ctl.Set(state())
				}
			}
		} else {
			pressed = false
		}
		now := time.Now()
		if !now.Before(nextDraw) {
			draw(&oled, state())
			nextDraw = time.Now().Add(30 * time.Millisecond)
		}
		if now.Before(nextReport) {
			continue
		}
		nextReport = nextReport.Add(time.Second)
		reqN++
		req.Set(reqN)
		for i := 0; done.Get() != reqN && i < 500; i++ {
			time.Sleep(time.Millisecond)
		}
		if done.Get() != reqN {
			say("REPORT no window within 0.5 s")
			continue
		}
		st := port.Stats()
		say(report(&win, ctl.Get(), budget, st, prev))
		prev = st
		port.NewWindow()
	}
}
