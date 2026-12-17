//go:build rp2040

// Command i2slpf is the I2S passthrough with a low-pass filter you turn, on an RP2040 with a PCM1802 ADC board and a PCM5102A DAC board:
// what the ADC receives goes through EasyRobot's IIR low-pass (x/math/filter/iir, driven by x/devices/i2slpf) to the DAC. A rotary
// encoder sets the cutoff (100 Hz to 20 kHz, 64 log steps, one a detent), a click switches the filter on and off, and a 128x64 OLED
// shows the output's waveform, standing still, with the cutoff and ON/OFF. It tests the I2S port's buffers and fixed-size-block DSP
// together.
//
// Pins are the lofi pedal's: I2S BCK GP10, LRCK GP11, DOUT GP12, DIN GP13, MCLK GP14 (256 fs for the ADC), 64-frame blocks, PCM1802
// left-justified, the port polled on core 1. The clock is sysclock.MHz196_8: the PLL makes a 196.8 MHz system clock, 48 kHz asked of the port
// makes divider 8, and fs is 48,046.875 Hz (0.098 % over 48 kHz), MCLK 12.3 MHz, BCK 3.075 MHz. The filter is designed for that rate
// (port.SampleRate()) and the banner prints it. OLED SSD1306 on I2C0 SDA GP4 / SCL GP5 at 0x3C, 400 kHz (asked of TinyGo corrected for the
// 196.8 MHz clock: sysclock.Plan.TinyGoFreq); encoder A GP6, B GP7, push GP8.
//
//	core 1   the port's blocks: the filter (static state, no heap), the output scope ring, the level meter, and the cycles each block's
//	         work took (the poll that found the block, the port's Take and Release, the filter, scope and meter), counted with the core's
//	         own SysTick. It reads the control word once per block.
//	core 0   the encoder, the button, the OLED (the scope ring's copy, triggered on a rising zero crossing) and, once a second, the
//	         REPORT line, with the same request/done hand-shake as drivers/i2spass.
//
// Serial, 115200 baud (any), one line a second:
//
//	REPORT hz=<cutoff> step=<0..63> on=<0|1> sweep=<0|1> disp=<0|1> in L|R rms=<dBFS> pk=<dBFS> ... out L|R rms=<dBFS> pk=<dBFS> ... | outeq=<n>
//	       | core1 avg=<cycles> max=<cycles> budget=<cycles> blocks=<n> | hazards=<n> skips=<n> drops=<n> resyncs=<n> skewodd=<n> busy=<n> rxbad=<n>
//	       lag=<words> txstall=<n> rxstall=<n> lrel=<n> | i2cerr=<n> heap=<n>
//
// levels are over the second, '-inf' for silence; outeq is the word pairs where the sent word differs from the received one (0 for the
// whole of a second means the signal passed bit-exact: it is 0 with the filter off); core1 cycles are of one block's whole path (the poll
// that found it, Take, filter, scope, meter, Release) against the budget, the system clock cycles one block's time holds (64 frames at
// 196.8 MHz / 48,046.875 Hz: 262,144); hazards is the port's Stats.Hazards over the second (skips, busy, lrel, txstall and rxstall added:
// every block repeated, released after the DMA restarted on it, underrun or overrun) and must be 0, as must skewodd; skips, drops, resyncs,
// busy, rxbad, txstall (the state machine ran out of transmit words), rxstall (the receive FIFO was full) and lrel (a block released after
// the DMA restarted on it) are the port's own counters over the second, lag how many words the next receive channel had moved when a
// finished block was noticed, the worst of the second (not an error); i2cerr is the failed OLED transfers since start, heap the heap allocations since the
// program finished starting up (REPORT itself and the display allocate nothing, so it stays 0).
//
// Commands, one per line, on the same port:
//
//	sweep        the cutoff steps every 100 ms up and down the 64 steps until 'sweep off' (a turn of the knob also stops it)
//	sweep off    stop the sweep       filter on | filter off    the filter in or out       step N    the cutoff step, 0..63
//	display off  core 0 stops drawing and sending to the OLED (no I2C traffic, REPORT shows disp=0); display on starts it again
//
// Build: tinygo build -target=waveshare-rp2040-zero -o i2slpf.uf2 ./drivers/i2slpf
package main

import (
	"device/arm"
	"machine"
	"runtime"
	"runtime/volatile"
	"strconv"
	"time"
	_ "unsafe" // TinyGo honours //go:section only in a package that imports unsafe

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/core1"
	"github.com/itohio/EasyRobot/x/devices/dma"
	"github.com/itohio/EasyRobot/x/devices/encoder"
	"github.com/itohio/EasyRobot/x/devices/i2s"
	"github.com/itohio/EasyRobot/x/devices/i2sloop"
	"github.com/itohio/EasyRobot/x/devices/i2slpf"
	"github.com/itohio/EasyRobot/x/devices/pcm1802"
	"github.com/itohio/EasyRobot/x/devices/pcm5102a"
	"github.com/itohio/EasyRobot/x/devices/pio"
	"github.com/itohio/EasyRobot/x/devices/scope"
	"github.com/itohio/EasyRobot/x/devices/ssd1306"
	"github.com/itohio/EasyRobot/x/devices/sysclock"
	ui "github.com/itohio/tinygui"
	"github.com/itohio/tinygui/draw"
	"github.com/itohio/tinygui/fb"
)

// Core 0 <-> core 1. One writer per word: core 0 writes ctl and req; core 1 writes started, done and, before done, win.
var (
	started, ctl, req, done volatile.Register32
	port                    *i2s.RP2040
	filter                  *i2slpf.Filter // built on core 0 before core 1 starts, core 1's after
	ring                    scope.Ring     // core 1 feeds it, core 0 copies it
	win                     window         // core 1 writes it before done shows the request; core 0 reads it after
	cur                     window         // core 1's own window, in the data section so that starting it is no call to memclr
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

// audio is core 1's whole program and is RAM-resident, as are the port's Ready, Take and Release (with what they call: the DMA re-arm, the
// health sample, the block book), Filter.Block and set, SVF.Set and SVF.Process, the scope's Feed and the meter: the core fetches nothing from flash in
// its loop, so core 0's use of the flash cache (OLED, I2C, USB, REPORT) cannot slow it, and it keeps running while core 0 erases or programs
// the flash. It calls nothing in flash (scripts/check-ramfuncs.sh fails the image when it does): no runtime panic (every bounds and nil check
// is written so that none is emitted), no Gosched, no memclr (the window is reset with volatile stores), no memmove.
//
// The cycles counted are the whole path of a block: from the start of the poll that finds it (the port's re-arm is in that poll) through
// Take, the filter, the scope, the meter and Release.
//
//go:section .ramfuncs
//go:noinline
func audio() {
	// the core's own SysTick as a free-running 24-bit cycle counter
	arm.SYST.SYST_RVR.Set(0xFFFFFF)
	arm.SYST.SYST_CVR.Set(0)
	arm.SYST.SYST_CSR.Set(arm.SYST_CSR_CLKSOURCE | arm.SYST_CSR_ENABLE)

	var served uint32
	for !port.Ready() {
	}
	if b, err := port.Take(); err == nil { // the first block holds no valid audio
		port.Release(b)
	}
	started.Set(1)
	for {
		t0 := arm.SYST.SYST_CVR.Get()
		if !port.Ready() {
			continue
		}
		b, err := port.Take()
		if err != nil {
			continue
		}
		c := ctl.Get()
		filter.Block(int(c&0xFF), c&ctlOn != 0, b.RX, b.TX)
		ring.Feed(b.TX)
		cur.meter.Block(b.RX, b.TX)
		port.Release(b)
		cyc := (t0 - arm.SYST.SYST_CVR.Get()) & 0xFFFFFF
		cur.blocks++
		cur.cycSum += cyc
		if cyc > cur.cycMax {
			cur.cycMax = cyc
		}
		if r := req.Get(); r != served {
			win.meter.CopyFrom(&cur.meter) // volatile word copies: a plain struct copy is a call to memcpy, in flash
			win.blocks, win.cycSum, win.cycMax = cur.blocks, cur.cycSum, cur.cycMax
			cur.meter.Reset() // volatile stores: a plain clear is a call to memclr, in flash
			cur.blocks, cur.cycSum, cur.cycMax = 0, 0, 0
			served = r
			done.Set(r) // last: win is complete
		}
	}
}

// The REPORT line is built in one static buffer: nothing here allocates.
var line [768]byte

func say(s string) { machine.Serial.Write([]byte(s + "\n")) } // start-up and errors only: it allocates

func putf(b []byte, v float64) []byte {
	if v < -200 {
		return append(b, "-inf"...)
	}
	return strconv.AppendFloat(b, v, 'f', 1, 64)
}

func putu(b []byte, v uint32) []byte { return strconv.AppendUint(b, uint64(v), 10) }

func levels(b []byte, m *i2sloop.Meter, io int) []byte {
	l, lp := m.Level(io, 0)
	r, rp := m.Level(io, 1)
	b = append(b, "L rms="...)
	b = putf(b, l)
	b = append(b, " pk="...)
	b = putf(b, lp)
	b = append(b, " R rms="...)
	b = putf(b, r)
	b = append(b, " pk="...)
	return putf(b, rp)
}

func flag(b []byte, name string, on bool) []byte {
	b = append(append(b, ' '), name...)
	if on {
		return append(b, '1')
	}
	return append(b, '0')
}

func counter(b []byte, name string, v uint32) []byte {
	return putu(append(append(b, ' '), name...), v)
}

func report(w *window, c, budget uint32, sweeping, displayOn bool, st, prev i2s.Stats, i2cErr, heap uint32) []byte {
	step := int(c & 0xFF)
	var avg uint32
	if w.blocks > 0 {
		avg = w.cycSum / w.blocks
	}
	b := append(line[:0], "REPORT hz="...)
	b = strconv.AppendInt(b, int64(i2slpf.Cutoff(step)), 10)
	b = strconv.AppendInt(append(b, " step="...), int64(step), 10)
	b = flag(b, "on=", c&ctlOn != 0)
	b = flag(b, "sweep=", sweeping)
	b = flag(b, "disp=", displayOn)
	b = append(b, " in "...)
	b = levels(b, &w.meter, 0)
	b = append(b, " out "...)
	b = levels(b, &w.meter, 1)
	b = counter(append(b, " |"...), "outeq=", w.meter.Mismatch)
	b = counter(append(b, " | core1"...), "avg=", avg)
	b = counter(b, "max=", w.cycMax)
	b = counter(b, "budget=", budget)
	b = counter(b, "blocks=", w.blocks)
	b = counter(append(b, " |"...), "hazards=", st.Hazards()-prev.Hazards())
	b = counter(b, "skips=", st.Skips-prev.Skips)
	b = counter(b, "drops=", st.Drops-prev.Drops)
	b = counter(b, "resyncs=", st.Resyncs-prev.Resyncs)
	b = counter(b, "skewodd=", st.SkewOdd-prev.SkewOdd)
	b = counter(b, "busy=", st.BusyHits-prev.BusyHits)
	b = counter(b, "rxbad=", st.RXBad-prev.RXBad)
	b = counter(b, "lag=", st.NoticeLagMax)
	b = counter(b, "txstall=", st.TXStall-prev.TXStall)
	b = counter(b, "rxstall=", st.RXStall-prev.RXStall)
	b = counter(b, "lrel=", st.LateReleases-prev.LateReleases)
	b = counter(append(b, " |"...), "i2cerr=", i2cErr)
	b = counter(b, "heap=", heap)
	return append(b, '\n')
}

func fatal(what string, err error) {
	for {
		say("i2slpf: " + what + ": " + err.Error())
		time.Sleep(time.Second)
	}
}

// The display: a header line (cutoff, ON/OFF, the trace's gain) and the trace below it, 50 rows around the centre line, drawn by draw.Plot.
// The display holds no frame (ssd1306.New): Paint draws the screen a page at a time and calls paintScreen once per page, so everything that
// is read once a paint (the ring, the trigger, the gain) is read into screen before it, and paintScreen only draws.
var (
	snap      [scope.Snapshot]int16
	traceRect = draw.Rect{X: 0, Y: 14, W: ssd1306.Width, H: 50}
	numBuf    [12]byte
	paintFn   func(fb.Canvas) = paintScreen // a function value made once, not a closure made a paint
	screen    struct {
		hz, gain int
		on, have bool
		trace    []int16
	}
)

// number draws v at x with its baseline at y and returns the x after it.
func number(c fb.Canvas, x, y int16, v int) int16 {
	b := strconv.AppendInt(numBuf[:0], int64(v), 10)
	ui.DrawTextBytes(c, ui.DefaultFont, x, y, b, fb.Lit)
	return x + ui.TextWidthBytes(ui.DefaultFont, b)
}

// paintScreen draws screen: the header, then the trace if the ring was full.
func paintScreen(c fb.Canvas) {
	const base = 10 // the header's baseline: rows 2..10 for its glyphs, above the trace's rows
	x := number(c, 0, base, screen.hz)
	ui.DrawText(c, ui.DefaultFont, x, base, " Hz", fb.Lit)
	if screen.on {
		ui.DrawText(c, ui.DefaultFont, 78, base, "ON", fb.Lit)
	} else {
		ui.DrawText(c, ui.DefaultFont, 78, base, "OFF", fb.Lit)
	}
	if screen.have {
		ui.DrawText(c, ui.DefaultFont, 104, base, "x", fb.Lit)
		number(c, 104+ui.TextWidth(ui.DefaultFont, "x"), base, screen.gain)
		draw.Plot(c, fb.Lit, traceRect, screen.trace, screen.gain)
	}
}

// paint copies the scope ring, finds the trigger, and paints the header and the trace. It returns the transfer's error.
func paint(d *ssd1306.Device, c uint32) error {
	screen.hz = i2slpf.Cutoff(int(c & 0xFF))
	screen.on = c&ctlOn != 0
	screen.have = ring.Copy(&snap) == scope.Snapshot
	if screen.have {
		start, _ := scope.Trigger(snap[:], traceRect.W)
		screen.trace = snap[start : start+traceRect.W]
		peak := 0
		for _, v := range screen.trace {
			peak = max(peak, int(v), -int(v))
		}
		screen.gain = scope.Gain(peak)
	}
	return d.Paint(paintFn)
}

// The serial command line, in a static buffer.
var cmdBuf [24]byte
var cmdLen int

const commands = "unknown command: sweep | sweep off | filter on | filter off | display on | display off | step N"

func main() {
	time.Sleep(time.Second) // a host has time to open the port
	cfg := i2s.DefaultConfig()
	if cfg.BlockFrames != i2slpf.BlockFrames {
		fatal("config", devices.ErrInvalidValue)
	}
	// The clock setup, once, before anything else is configured from it: the owner's 196.8 MHz PLL is set here, not as a side effect of opening
	// the port (which only reads it), and what TinyGo derives from CPUFrequency() (I2C, UART, SPI, PWM) is wrong from here on (Plan.TinyGoFreq
	// corrects it).
	plan := sysclock.MHz196_8
	if err := sysclock.Set(plan); err != nil {
		fatal("system clock", err)
	}

	var err error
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
	if err = port.Configure(cfg); err != nil { // checks that the system clock is the plan's; it does not change it
		fatal("configure", err)
	}
	clk := port.Clock()

	filter = i2slpf.NewFilter(i2slpf.NewBank(port.SampleRate())) // allocates: before core 1 starts; at the rate the clock really makes it is the generated table copied, no design
	step, on := i2slpf.Steps-1, true                             // 20 kHz: nearly transparent
	state := func() uint32 {
		c := uint32(step)
		if on {
			c |= ctlOn
		}
		return c
	}
	ctl.Set(state())

	i2cHz := plan.TinyGoFreq(400*machine.KHz, machine.CPUFrequency()) // TinyGo divides 200 MHz; the clock is 196.8: ask for more to get 400 kHz
	if err = machine.I2C0.Configure(machine.I2CConfig{SDA: machine.Pin(4), SCL: machine.Pin(5), Frequency: i2cHz}); err != nil {
		say("i2slpf: i2c: " + err.Error())
	}
	oled := ssd1306.New(machine.I2C0, ssd1306.Address)
	if err := oled.Configure(); err != nil {
		say("i2slpf: " + err.Error()) // the audio does not need the display
	}

	enc := encoder.New(devices.NewTinyGoPin(machine.Pin(6)), devices.NewTinyGoPin(machine.Pin(7)), i2slpf.EncoderConfig())
	if err := enc.Configure(); err != nil {
		fatal("encoder", err)
	}
	push := machine.Pin(8)
	push.Configure(machine.PinConfig{Mode: machine.PinInputPullup})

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
	budget := clk.CyclesPerBlock(cfg.BlockFrames)
	say("i2slpf: BCK GP10 LRCK GP11 DOUT GP12 DIN GP13 MCLK GP14, " + clk.String() + ", " + strconv.Itoa(cfg.BlockFrames) + "-frame blocks; adc " +
		adc.Format().String() + " (" + adc.Straps().String() + "), dac " + dac.Format().String() + " (" + dac.Straps().String() + "); OLED GP4/GP5 0x3C, I2C asked as " +
		strconv.Itoa(int(i2cHz)) + " Hz for 400 kHz, encoder GP6/GP7 push GP8; low-pass " + strconv.Itoa(i2slpf.MinHz) + " Hz..20 kHz in " +
		strconv.Itoa(i2slpf.Steps) + " steps; REPORT once a second; commands: sweep, sweep off, filter on|off, step N")

	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	mallocs0 := ms.Mallocs // everything after this point is counted

	lastPos := enc.Position()
	pressed, sweeping, sweepUp, displayOn := false, false, true, true
	var prev i2s.Stats
	var reqN, i2cErr uint32
	nextDraw, nextSweep := time.Now(), time.Now()
	nextReport := time.Now().Add(time.Second)
	for {
		time.Sleep(2 * time.Millisecond)
		changed := false
		if d := int((enc.Position() - lastPos) / i2slpf.EncoderCountsPerDetent); d != 0 {
			lastPos += int64(d) * i2slpf.EncoderCountsPerDetent
			step = min(max(step+d, 0), i2slpf.Steps-1)
			sweeping, changed = false, true
		}
		if !push.Get() {
			if !pressed {
				time.Sleep(3 * time.Millisecond) // still down after 3 ms: a press, not a bounce
				if !push.Get() {
					pressed = true
					on = !on
					changed = true
				}
			}
		} else {
			pressed = false
		}
		for machine.Serial.Buffered() > 0 {
			b, _ := machine.Serial.ReadByte()
			if b != '\n' && b != '\r' {
				if cmdLen < len(cmdBuf) {
					cmdBuf[cmdLen] = b
				}
				cmdLen++
				continue
			}
			if cmdLen > 0 {
				cm, ok := i2slpf.ParseCommand(cmdBuf[:min(cmdLen, len(cmdBuf))])
				if !ok || cmdLen > len(cmdBuf) {
					say(commands)
				} else {
					if cm.Step >= 0 {
						step, sweeping = cm.Step, false
					}
					if cm.Filter >= 0 {
						on = cm.Filter == 1
					}
					if cm.Display >= 0 {
						displayOn = cm.Display == 1
					}
					if cm.Sweep >= 0 {
						sweeping = cm.Sweep == 1
						nextSweep = time.Now()
					}
					changed = true
				}
			}
			cmdLen = 0
		}
		now := time.Now()
		if sweeping && !now.Before(nextSweep) {
			nextSweep = nextSweep.Add(100 * time.Millisecond)
			step, sweepUp = i2slpf.SweepNext(step, sweepUp)
			changed = true
		}
		if changed {
			ctl.Set(state())
		}
		if displayOn && !now.Before(nextDraw) {
			if err := paint(oled, state()); err != nil {
				i2cErr++
			}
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
		runtime.ReadMemStats(&ms)
		machine.Serial.Write(report(&win, ctl.Get(), budget, sweeping, displayOn, st, prev, i2cErr, uint32(ms.Mallocs-mallocs0)))
		prev = st
		port.NewWindow()
	}
}
