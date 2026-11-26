//go:build esp32s3

// Command demo is the CrowPanel 4.2" demo firmware. It runs scene 1 (Title,
// 6 s) and scene 2 (Type, 10 s) in a loop; each scene enters with one full
// refresh (the panel powered up from off) and nothing redraws until its dwell
// ends. The keys steer it: rotary down GPIO4 next scene, rotary up GPIO6
// previous, confirm GPIO5 pause or resume, exit GPIO1 scene 1; menu GPIO2 does
// nothing yet. No serial. Build id: link with -ldflags "-X main.buildID=<id>".
package main

import (
	"machine"
	"time"

	"github.com/itohio/EasyRobot/drivers/panel"
	"github.com/itohio/EasyRobot/drivers/panel/demo"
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
	keys := [panel.ButtonCount]panel.InPin{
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

	display := panel.SSD1683{
		SPI:   machine.SPI0,
		CS:    pinCS,
		DC:    pinDC,
		Reset: pinRES,
		Busy:  pinBUSY,
		Delay: pollingSleep,
	}
	boot := panel.Boot{
		Lines:   bootPanelLines,
		Power:   pinPower,
		Reset:   pinRES,
		Rail:    pinRail,
		Busy:    pinBUSY,
		Restore: drivePanelLines,
		Delay:   pollingSleep,
	}
	start := time.Now()
	show = demo.NewShow(&scene,
		func() uint32 { return uint32(time.Since(start) / time.Millisecond) },
		keys,
		func(row func(y int, dst []byte)) error {
			_, err := boot.FullFrame(&display, row)
			return err
		})
	// A failed refresh leaves the panel as it is and the show moves on after
	// the dwell; there is no channel to report on yet.
	for {
		show.Step()
		time.Sleep(10 * time.Millisecond)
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
