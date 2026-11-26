//go:build esp32s3

// Command ladder is the CrowPanel 4.2" measurement firmware of PANEL-LADDER-3
// (PANEL-GRAY-6). It runs on power-up and answers on UART0 (115200 8N1, the
// CH340), one line a run, in the order of ladder.LadderPlan:
//
//  1. a retention block: a black and a white GC clear, a white page held 20 s
//     (`ladder retention white t=<ms>`), a black page held 20 s (`… black …`),
//     and a white clear;
//  2. the gate run, the sweep's n = 1 alone (about 200 ms with the shipped form,
//     a 15 s timeout if the chip read it as groups);
//  3. the frame-rate probe: for each PLL setting (50, 60, 80, 100, 200 Hz) one
//     refresh of five 12-frame tables in the shipped form, each followed by a
//     white clear: `ok rate low_ms=<n> frs=0x<hex> psr=2`;
//  4. the rest of the sweep at FRS 0x09: for each run of ladder.LadderRuns the page of a white
//     base with a black reference strip, `ladder n=<n> d=<d1>,<d2>,<d3> start
//     t=<ms>`, the four-grey update `ok ladder low_ms=<n> frames=<n> d=…`, a
//     20 s hold for the camera, and a white clear;
//  5. P3: the same tables in the group form with a byte 0 of 0x41, n = 6, one
//     refresh (`ladder p3 … start`, `ok p3 low_ms=<n> …`) and a white clear;
//  6. the retention block again, and `ladder done`.
//
// The drive guard (ladder.RunPlan): a gate, probe or sweep run that fails or takes
// more than 2000 ms prints `ladder abort low_ms=<n>`, skips every later drive
// run, P3 included, and goes straight to the final retention block.
//
// There is no vendor reference run and the firmware reads nothing from the
// serial line.
//
// Build id: link with -ldflags "-X main.buildID=<id>".
package main

import (
	"machine"
	"time"

	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179/ladder"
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

const spiHz = 4_000_000

// holdFor is how long each held page stays up for the camera.
const holdFor = 20 * time.Second

var buildID = "dev"

var (
	start   = time.Now()
	display uc8179.Device
	boot    uc8179.Boot
	line    [160]byte
)

func ms() uint32 { return uint32(time.Since(start) / time.Millisecond) }

func say(b []byte) { machine.Serial.Write(b) }

// white and black fill a row (bit 1 is white).
func white(_ int, dst []byte) {
	for i := range dst {
		dst[i] = 0xFF
	}
}

func black(_ int, dst []byte) {
	for i := range dst {
		dst[i] = 0x00
	}
}

// gcClear is a GC full refresh of one colour; the probe and every ladder run end
// with a white one, which balances their one-way drive.
func gcClear(row func(y int, dst []byte)) {
	if _, err := boot.FullFrame(&display, row); err != nil {
		say(ladder.AppendLadderOK(line[:0], ladder.LadderRun{}, 0, err))
	}
}

func main() {
	pinPower.Configure(machine.PinConfig{Mode: machine.PinOutput})
	pinPower.High()
	pinBUSY.Configure(machine.PinConfig{Mode: machine.PinInput})
	drivePanelLines()
	display = uc8179.Device{SPI: machine.SPI0, CS: pinCS, DC: pinDC, Reset: pinRES, Busy: pinBUSY, Delay: time.Sleep}
	boot = uc8179.Boot{
		Lines: bootPanelLines, Power: pinPower, Reset: pinRES, Rail: pinRail, Busy: pinBUSY,
		Restore: drivePanelLines, Delay: time.Sleep,
	}
	time.Sleep(2 * time.Second) // a capture that opens after the reset still sees the first line
	say(append(append(line[:0], "ladder boot id="...), buildID+" t=0\n"...))

	oldRow, newRow := ladder.LadderPlaneRows()
	ladder.RunPlan(ladder.LadderPlan(), func(step ladder.Step) (int, error) {
		switch step.Kind {
		case ladder.StepClearBlack:
			gcClear(black)
		case ladder.StepClearWhite:
			gcClear(white)
		case ladder.StepHoldWhite:
			say(ladder.AppendRetention(line[:0], "white", ms()))
			gcClear(white)
			time.Sleep(holdFor)
		case ladder.StepHoldBlack:
			say(ladder.AppendRetention(line[:0], "black", ms()))
			gcClear(black)
			time.Sleep(holdFor)
		case ladder.StepRate:
			low, err := ladder.RateRun(boot, &display, 2, step.FRS, white, white)
			say(ladder.AppendRateOK(line[:0], low, step.FRS, 2, err))
			return low, err
		case ladder.StepLadder:
			return ladderRun(step.Run, oldRow, newRow)
		case ladder.StepP3:
			p3(oldRow, newRow)
		}
		return 0, nil
	}, func(lowMs int) { say(ladder.AppendAbort(line[:0], lowMs)) })
	say(append(line[:0], "ladder done\n"...))
	for {
		time.Sleep(time.Hour)
	}
}

// ladderRun is one run: the base page, the four-grey update, the hold, the
// white clear. It returns the update's BUSY low time and error for the drive
// guard.
func ladderRun(run ladder.LadderRun, oldRow, newRow func(y int, dst []byte)) (int, error) {
	t, err := ladder.LadderTables(run.N, run.D[0], run.D[1], run.D[2])
	if err != nil {
		say(ladder.AppendLadderOK(line[:0], run, 0, err))
		return 0, err
	}
	if _, err := boot.FullFrame(&display, ladder.LadderBaseRow); err != nil {
		say(ladder.AppendLadderOK(line[:0], run, 0, err))
		return 0, err
	}
	say(ladder.AppendLadderStart(line[:0], run, ms()))
	low, err := boot.FourGrey(&display, &t, oldRow, newRow)
	say(ladder.AppendLadderOK(line[:0], run, low, err))
	time.Sleep(holdFor)
	gcClear(white)
	return low, err
}

// p3 is the one refresh with the group form and a byte 0 of 0x41 (the plan
// follows it with a white clear): about 7.7 s if the chip reads groups, about
// 240 ms if it reads the packed phases.
func p3(oldRow, newRow func(y int, dst []byte)) {
	run := ladder.P3Run
	t, err := ladder.LadderGroupTables(ladder.P3Byte0, run.N, run.D[0], run.D[1], run.D[2])
	if err != nil {
		say(ladder.AppendP3OK(line[:0], 0, ladder.P3Byte0, run.N, err))
		return
	}
	if _, err := boot.FullFrame(&display, ladder.LadderBaseRow); err != nil {
		say(ladder.AppendP3OK(line[:0], 0, ladder.P3Byte0, run.N, err))
		return
	}
	say(ladder.AppendP3Start(line[:0], ladder.P3Byte0, run, ms()))
	// TableRefresh, not FourGrey: a byte 0 of 0x41 is not the shipped form, and
	// FourGrey refuses it.
	low, err := boot.TableRefresh(&display, uc8179.DefaultSetup, &t, oldRow, newRow)
	say(ladder.AppendP3OK(line[:0], low, ladder.P3Byte0, run.N, err))
}

// bootPanelLines drives the panel lines for a power-up from off: CS high,
// D/C, SCK, MOSI and RES low.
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
		Frequency: spiHz, SCK: pinSCK, SDO: pinMOSI, SDI: machine.NoPin, CS: machine.NoPin, Mode: 0,
	})
}
