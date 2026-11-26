//go:build esp32s3

// Command demo is the CrowPanel 4.2" demo firmware. It runs scene 1 (Title,
// 6 s), scene 2 (Type, 10 s), scene 3 (Picture, the Earthrise in four greys, 16 s),
// scene 4 (Widgets, 12 s, the bar fills in three partial updates), scene 5 (Life,
// 30 s) and scene 6 (Boids, 30 s) in a loop; each scene enters with one full
// refresh (the panel powered up from off) and nothing redraws until its dwell
// ends. The keys steer it: rotary down GPIO4 next scene, rotary up GPIO6
// previous, confirm GPIO5 pause or resume (with a mark on the glass), exit GPIO1
// scene 1; menu GPIO2 opens the scene list. The serial line logs the keys (raw levels, presses, actions). Build id: link with -ldflags "-X main.buildID=<id>".
package main

import (
	"device/esp"
	"machine"
	"time"

	"github.com/itohio/EasyRobot/drivers/panel"
	"github.com/itohio/EasyRobot/drivers/panel/demo"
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
	// panel.
	pinRail = machine.Pin(32)
)

// The five keys, wired to ground; the pins use the internal pull-up, so a
// pressed key reads low.
const (
	pinMenu    = machine.GPIO2
	pinExit    = machine.GPIO1
	pinDown    = machine.GPIO4
	pinConfirm = machine.GPIO5
	pinUp      = machine.GPIO6
)

// spiHz is well under the controller's write clock limit.
const spiHz = 4_000_000

// buildID is shown on the title plate; the build sets it.
var buildID = "dev"

// scene draws the frames; it lives in bss, not on the heap.
var scene demo.Renderer

// fast does the whole-window partial updates; a full refresh cuts the panel's
// power, so every full refresh resets it.
var fast uc8179.FastUpdater

// show is the demo loop; the refresh's delays poll its keys, so it is
// declared before the panel is set up and read through a nil check.
var show *demo.Show

// pollingSleep sleeps for d in slices of at most 2 ms and polls the keys after
// each, so a press that lands inside a refresh (1 s of power-off, the BUSY
// waits) is seen and queued instead of lost. Poll never refreshes.
func pollingSleep(d time.Duration) {
	for d > 0 {
		step := min(d, 2*time.Millisecond)
		time.Sleep(step)
		d -= step
		if show != nil {
			show.Poll()
		}
	}
}

func main() {
	scene.Init(buildID)
	keys := [panel.ButtonCount]uc8179.InPin{
		panel.Menu: pinMenu, panel.Exit: pinExit, panel.Down: pinDown,
		panel.Confirm: pinConfirm, panel.Up: pinUp,
	}
	for _, k := range [...]machine.Pin{pinMenu, pinExit, pinDown, pinConfirm, pinUp} {
		k.Configure(machine.PinConfig{Mode: machine.PinInputPullup})
	}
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
		Delay: pollingSleep,
	}
	boot := uc8179.Boot{
		Lines:   bootPanelLines,
		Power:   pinPower,
		Reset:   pinRES,
		Rail:    pinRail,
		Busy:    pinBUSY,
		Restore: drivePanelLines,
		Delay:   pollingSleep,
	}
	display.Boot, display.Fast = &boot, &fast
	start := time.Now()
	show = demo.NewShow(&scene,
		func() uint32 { return uint32(time.Since(start) / time.Millisecond) },
		keys,
		func(row func(y int, dst []byte)) error {
			display.ResetUpdates()
			_, err := boot.FullFrame(&display, row)
			return err
		})
	// The pause mark and the menu's row moves are one whole-window partial
	// update each, from the frame on the glass to the next (the fast update of
	// the path experiments, about 297 ms after the first).
	show.Partial = func(oldRow, newRow func(y int, dst []byte)) error {
		_, err := display.Update(oldRow, newRow)
		return err
	}
	// The Picture's four greys are a four-grey full refresh; it powers the
	// panel off, so the fast updater is reset first.
	show.Grey = display.GreyRefresh()
	show.GreyTimes = func() (int, int) { return fast.Grey.ClearMs, fast.Grey.GreyMs }
	// The interface's updates (the pause mark, the menu's row moves) use the
	// longer black drive.
	show.PartialUI = func(oldRow, newRow func(y int, dst []byte)) error {
		_, err := display.UpdateUI(oldRow, newRow)
		return err
	}
	// The serial line (UART0 through the CH340, 115200) carries the keys log.
	show.ID = buildID
	show.Log = func(line []byte) { machine.Serial.Write(line) }
	show.Report = readKeys
	// A failed refresh leaves the panel as it is and the show moves on after
	// the dwell. The loop runs every millisecond so that a short pulse (a
	// rotary click) is not missed between two reads.
	for {
		show.Step()
		time.Sleep(time.Millisecond)
	}
}

// readKeys reads the chip for the keys log line: GPIO.IN, and the IO_MUX word
// of each key's pad (function, input enable, drive, pull-up and pull-down).
func readKeys() demo.KeyReport {
	return demo.KeyReport{
		In: esp.GPIO.IN.Get(),
		Mux: [panel.ButtonCount]uint32{
			panel.Menu:    esp.IO_MUX.GPIO2.Get(),
			panel.Exit:    esp.IO_MUX.GPIO1.Get(),
			panel.Down:    esp.IO_MUX.GPIO4.Get(),
			panel.Confirm: esp.IO_MUX.GPIO5.Get(),
			panel.Up:      esp.IO_MUX.GPIO6.Get(),
		},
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
