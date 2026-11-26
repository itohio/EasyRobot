//go:build esp32s3

// Command crowpanel is the firmware of the Elecrow CrowPanel 4.2" e-paper
// board. It reads lines on UART0 (115200 8N1, the on-board CH340) and answers
// "pattern full" by powering the panel up from off (as "boot" does) and
// drawing the left half black and the right half white with the vendor's full
// update (panel setup, old and new frame, GC tables, auto sequence, deep
// sleep), then writing "ok full low_ms=<n>", n being how long BUSY was low
// during the refresh.
// BUSY reads high when idle; if it stays low, or the refresh never pulls it
// low, it writes "err busy low_ms=<n>". "probe" pulses RES (and sends 0x12 if BUSY
// released) without a refresh and answers one line with the BUSY levels.
// "rail" reads BUSY with its pull-down and with panel power off and on again,
// without touching the controller, and leaves power on. "hiz" does the same
// power cycle with SCK, MOSI, CS, D/C and RES released to inputs, so they
// cannot back-power the controller. "pins" drives GPIO7 low and high and
// answers the raw input words and the GPIO7/GPIO48 pad setup registers.
// "boot" holds RES low, powers the panel off for 1 s and on again, pulses RES
// and samples BUSY every 10 ms for 2 s, without SPI. "edge" runs the same
// power-up and samples BUSY every 1 ms for 2 s, answering when it went low,
// when it came back high and how many edges it saw. "long" runs the same
// power-up and watches BUSY every 10 ms for 30 s. "soft" runs the same
// power-up, sends the single byte 0x12 at 1 ms without waiting for BUSY and
// times BUSY every 1 ms for 2 s. "soft0" does the same without the byte.
// "pon" does the same with the byte 0x04 and reports two low intervals.
// "pattern partial" updates the top 40 rows with the vendor's partial update
// and answers "ok partial low_ms=<n> count=<k>"; every fifth call runs the
// full update instead and answers "ok full low_ms=<n> count=0". "pattern page"
// draws the example roster page (nine lines, font8x8, black on white) with the
// full update and answers "ok page low_ms=<n>". "pattern window" moves the bar
// from x 160–239, y 96–103 into the 80×40 window at 40,184 (drawn with
// tinygui's framebuffer, bar at y 200) with one fast partial-mode update and
// answers "ok window low_ms=<n> count=<k>". "pattern march" steps the bar
// FillRectangle(x, 200, 80, 8) from x 40 to 160, 280 and back to 40, one fast
// partial-mode update per step, answers "ok march low_ms=<slowest>
// count=<k>" after that first cycle, and then keeps stepping until the next
// command line arrives (or a step fails: then it writes "err busy low_ms=<n>
// count=<k>" and stops). "pattern path" clears the whole glass to a white page
// with the 40×24 mark FillRectangle(40, 40, 40, 24) in one DU refresh and
// leaves the controller powered; then each step moves the mark 1 across and
// 1 down with one short DU refresh over only the two marks (each axis
// reversing at the edge of x 40–320, y 40–240), with no power cycle. It
// answers "ok path low_ms=<slowest step> count=<k>" after four steps and
// keeps stepping like the march; any command line or a failed step turns the
// supplies off (02) first. An ok partial, window, march or path step adds
// one to the count; the path's opening clear and an ok full update (full,
// page, or a partial call made once 4 or more have run) set it to 0; "err
// busy" leaves it. Other lines are ignored.
//
// Build: tinygo build -target=drivers/panel/target/crowpanel42.json ./drivers/panel/cmd/crowpanel
package main

import (
	"device/esp"
	"machine"
	"time"

	"github.com/itohio/EasyRobot/drivers/panel/bringup"
	cmdline "github.com/itohio/EasyRobot/drivers/panel/cmd/crowpanel/internal/line"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
)

// Factory pins of the CrowPanel 4.2" (schematic net names).
const (
	pinSCK   = machine.GPIO12
	pinMOSI  = machine.GPIO11
	pinCS    = machine.GPIO45
	pinDC    = machine.GPIO46
	pinRES   = machine.GPIO47
	pinBUSY  = machine.GPIO48
	pinPower = machine.GPIO7 // panel 3.3 V enable, high = on
	// pinRail is not a panel line: it reads high only while GPIO7 powers the
	// panel (seen with "pins"), so it shows whether the rail switched.
	pinRail = machine.Pin(32)
)

// spiHz is well under the controller's write clock limit.
const spiHz = 4_000_000

func main() {
	pinPower.Configure(machine.PinConfig{Mode: machine.PinOutput})
	pinPower.High()
	pinBUSY.Configure(machine.PinConfig{Mode: machine.PinInput})
	drivePanelLines()

	display := uc8179.Device{
		SPI:   machine.SPI0,
		CS:    pinCS,
		DC:    pinDC,
		Reset: pinRES,
		Busy:  pinBUSY,
		Delay: time.Sleep,
	}
	rail := bringup.Rail{
		Busy:     pinBUSY,
		PullDown: busyPullDown,
		Power:    pinPower,
		Delay:    time.Sleep,
	}
	hiz := bringup.Hiz{
		Busy:    pinBUSY,
		Release: releasePanelLines,
		Restore: drivePanelLines,
		Power:   pinPower,
		Delay:   time.Sleep,
	}
	pins := bringup.Pins{
		Power:  pinPower,
		Inputs: readInputs,
		Setup:  readPadSetup,
		Delay:  time.Sleep,
	}
	boot := uc8179.Boot{
		Lines:   bootPanelLines,
		Power:   pinPower,
		Reset:   pinRES,
		Rail:    pinRail,
		Busy:    pinBUSY,
		Restore: drivePanelLines,
		Delay:   time.Sleep,
	}
	var lines cmdline.LineReader
	var partials bringup.PartialCounter
	var march bringup.March
	var path bringup.Path
	running := cmdline.CommandNone // the march or path that keeps stepping
	var answer [160]byte
	for {
		b, ok := readByte()
		if !ok {
			var r bringup.PartialResult
			switch running {
			case cmdline.CommandMarch:
				if r = march.Step(&partials, boot, &display); r.Err != nil {
					machine.Serial.Write(bringup.AppendMarch(answer[:0], r))
				}
			case cmdline.CommandPath:
				if r = path.Step(&partials, &display); r.Err != nil {
					path.Stop(&display)
					machine.Serial.Write(bringup.AppendPath(answer[:0], r))
				}
			default:
				time.Sleep(time.Millisecond)
				continue
			}
			if r.Err != nil {
				running = cmdline.CommandNone
			}
			continue
		}
		line, done := lines.Feed(b)
		if !done {
			continue
		}
		cmd := cmdline.Parse(line)
		if cmd != cmdline.CommandNone {
			running = cmdline.CommandNone
			path.Stop(&display)
		}
		switch cmd {
		case cmdline.CommandMarch:
			r := march.Cycle(&partials, boot, &display)
			machine.Serial.Write(bringup.AppendMarch(answer[:0], r))
			if r.Err == nil {
				running = cmd
			}
		case cmdline.CommandPath:
			r := path.Run(&partials, boot, &display)
			machine.Serial.Write(bringup.AppendPath(answer[:0], r))
			if r.Err == nil {
				running = cmd
			} else {
				path.Stop(&display)
			}
		case cmdline.CommandFull:
			lowMs, err := partials.Full(boot, &display, bringup.HalfBlackRow)
			machine.Serial.Write(uc8179.AppendFull(answer[:0], lowMs, err))
		case cmdline.CommandPartial:
			r := partials.Pattern(boot, &display, bringup.HalfBlackRow)
			machine.Serial.Write(bringup.AppendPartial(answer[:0], r))
		case cmdline.CommandPage:
			lowMs, err := partials.Full(boot, &display, bringup.PageRow)
			machine.Serial.Write(bringup.AppendPage(answer[:0], lowMs, err))
		case cmdline.CommandWindow:
			r := partials.Window(boot, &display)
			machine.Serial.Write(bringup.AppendWindow(answer[:0], r))
		case cmdline.CommandProbe:
			machine.Serial.Write(bringup.AppendProbe(answer[:0], bringup.Probe(&display)))
		case cmdline.CommandRail:
			machine.Serial.Write(bringup.AppendRail(answer[:0], rail.Measure()))
		case cmdline.CommandHiz:
			machine.Serial.Write(bringup.AppendHiz(answer[:0], hiz.Measure()))
		case cmdline.CommandPins:
			machine.Serial.Write(bringup.AppendPins(answer[:0], pins.Measure()))
		case cmdline.CommandBoot:
			machine.Serial.Write(bringup.AppendBoot(answer[:0], bringup.Measure(boot)))
		case cmdline.CommandEdge:
			machine.Serial.Write(bringup.AppendEdge(answer[:0], bringup.Edges(boot)))
		case cmdline.CommandLong:
			machine.Serial.Write(bringup.AppendLong(answer[:0], bringup.Long(boot)))
		case cmdline.CommandSoft:
			machine.Serial.Write(bringup.AppendSoft(answer[:0], bringup.Soft(boot, &display)))
		case cmdline.CommandSoft0:
			machine.Serial.Write(bringup.AppendSoft0(answer[:0], bringup.Soft0(boot, &display)))
		case cmdline.CommandPon:
			machine.Serial.Write(bringup.AppendPon(answer[:0], bringup.Pon(boot, &display)))
		}
	}
}

// bootPanelLines drives the panel lines for a power-up from off: CS high,
// D/C, SCK, MOSI and RES low. SCK and MOSI become plain GPIO outputs, off SPI2.
// Each level is set before the pin is enabled, so no line glitches.
func bootPanelLines() {
	out := machine.PinConfig{Mode: machine.PinOutput}
	pinCS.High()
	pinCS.Configure(out)
	for _, p := range [...]machine.Pin{pinDC, pinSCK, pinMOSI, pinRES} {
		p.Low()
		p.Configure(out)
	}
}

// readInputs returns the raw GPIO input words for GPIO0–31 and GPIO32–48.
func readInputs() (in, in1 uint32) {
	return esp.GPIO.IN.Get(), esp.GPIO.IN1.Get()
}

// readPadSetup returns the IO_MUX and FUNC_OUT_SEL registers of GPIO7 and GPIO48.
func readPadSetup() (mux7, sel7, mux48, sel48 uint32) {
	return esp.IO_MUX.GPIO7.Get(), esp.GPIO.FUNC7_OUT_SEL_CFG.Get(),
		esp.IO_MUX.GPIO48.Get(), esp.GPIO.FUNC48_OUT_SEL_CFG.Get()
}

// drivePanelLines sets CS, D/C and RES as outputs (CS and RES high) and routes
// SCK and MOSI to SPI2.
func drivePanelLines() {
	out := machine.PinConfig{Mode: machine.PinOutput}
	pinCS.Configure(out)
	pinCS.High()
	pinDC.Configure(out)
	pinRES.Configure(out)
	pinRES.High()
	machine.SPI0.Configure(machine.SPIConfig{
		Frequency: spiHz,
		SCK:       pinSCK,
		SDO:       pinMOSI,
		SDI:       machine.NoPin,
		CS:        machine.NoPin,
		Mode:      0,
	})
}

// releasePanelLines makes SCK, MOSI, CS, D/C and RES inputs with no pull.
// SCK and MOSI are also taken off the SPI output signals: a pin routed to a
// peripheral takes its output enable from that peripheral, not GPIO_ENABLE.
func releasePanelLines() {
	in := machine.PinConfig{Mode: machine.PinInput}
	for _, p := range [...]machine.Pin{pinSCK, pinMOSI, pinCS, pinDC, pinRES} {
		p.Configure(in)
	}
	esp.GPIO.FUNC12_OUT_SEL_CFG.Set(gpioSimpleOut)
	esp.GPIO.FUNC11_OUT_SEL_CFG.Set(gpioSimpleOut)
}

// gpioSimpleOut is the GPIO matrix output signal for plain GPIO use; its output
// enable is GPIO_ENABLE, which the input mode has cleared.
const gpioSimpleOut = 256

// busyPullDown switches the internal pull-down of the BUSY input.
func busyPullDown(on bool) {
	mode := machine.PinInput
	if on {
		mode = machine.PinInputPulldown
	}
	pinBUSY.Configure(machine.PinConfig{Mode: mode})
}

// readByte takes one byte from the UART0 receive FIFO. TinyGo's ESP32-S3 UART
// has no receive path, so the FIFO is polled directly.
func readByte() (byte, bool) {
	if esp.UART0.GetSTATUS_RXFIFO_CNT() == 0 {
		return 0, false
	}
	return byte(esp.UART0.GetFIFO_RXFIFO_RD_BYTE()), true
}
