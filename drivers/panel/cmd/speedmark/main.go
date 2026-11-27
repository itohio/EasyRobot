//go:build esp32s3

// Command speedmark is the CrowPanel 4.2" speed step of PANEL-SPEED-2: one 40x24
// black mark moved 8 px right at a time with Device.UpdateChanged on a known page
// (a 10 px grid with a corner label), 10 steps in ModeFast2 then 10 in ModeFast1,
// the bus at 10 MHz. The datasheet does not say that the partial data is window-
// sized, so the glass decides: this is the photograph's board step. It answers on
// UART0 (115200 8N1, the CH340), reading nothing:
//
//	speedmark boot id=<build> spi_hz=10000000 t=0
//	speedmark clear low_ms=<n>            (full clear)
//	speedmark page low_ms=<n>             (the grid page with the mark at x 24)
//	speedmark step=<N> mode=fast2|fast1 x=<mark's left edge before the step> bytes=<bus bytes> low_ms=<n> t=<ms>
//	speedmark hold s=3 t=<ms>             (between the modes, and at the end)
//	speedmark abort step=<N> low_ms=<n>   (any BUSY over 2 s or an error: the rest is skipped)
//	speedmark done                        (after a final full clear)
//
// The plan, the log lines and the guard are package speedmark's; this file wires
// the board. Build id: link with -ldflags "-X main.buildID=<id>".
package main

import (
	"machine"
	"time"

	"github.com/itohio/EasyRobot/drivers/panel/speedmark"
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
	pinRail  = machine.Pin(32)
)

// spiHz is the bus clock before Configure raises it to the controller's 10 MHz limit.
const spiHz = 4_000_000

var buildID = "dev"

var (
	fast  uc8179.FastUpdater
	count speedmark.CountSPI
)

func say(b []byte) { machine.Serial.Write(b) }

func main() {
	pinPower.Configure(machine.PinConfig{Mode: machine.PinOutput})
	pinPower.High()
	pinBUSY.Configure(machine.PinConfig{Mode: machine.PinInput})
	drivePanelLines()
	count.Inner = machine.SPI0
	display := uc8179.Device{
		SPI:   &count,
		CS:    pinCS,
		DC:    pinDC,
		Reset: pinRES,
		Busy:  pinBUSY,
		Delay: time.Sleep,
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
	display.Boot, display.Fast = &boot, &fast
	time.Sleep(2 * time.Second) // a capture that opens after the reset still sees the first line
	start := time.Now()
	say([]byte("speedmark boot id=" + buildID + " spi_hz=10000000 t=0\n"))
	speedmark.Run(speedmark.Env{
		Device: &display,
		Boot:   &boot,
		Bytes:  func() int { return count.Bytes },
		Say:    say,
		Hold:   func(s int) { time.Sleep(time.Duration(s) * time.Second) },
		Ms:     func() uint32 { return uint32(time.Since(start) / time.Millisecond) },
	})
	for {
		time.Sleep(time.Hour)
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
