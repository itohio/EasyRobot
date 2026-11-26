// Package panel is the Elecrow CrowPanel 4.2" board's support code (ESP32-S3,
// 400×300 black and white): the five keys, and the names the abu plugin's board
// image imports from the e-paper driver (x/devices/epd/uc8179). The firmware
// lives in cmd, the demo in demo and the bring-up experiments in bringup.
package panel

import "github.com/itohio/EasyRobot/x/devices/epd/uc8179"

// Button is one of the five panel keys. The CrowPanel wires each to ground
// with the pin's pull-up on, so a pressed key reads low: menu GPIO2, exit
// GPIO1, rotary down GPIO4, confirm GPIO5, rotary up GPIO6.
type Button uint8

const (
	Menu Button = iota
	Exit
	Down
	Confirm
	Up
	ButtonCount
)

// EventKind is what happened to a button.
type EventKind uint8

const (
	Press EventKind = iota
	Release
)

// Event is one debounced change of one button. AtMs is the ms at which the
// raw level changed, the poll's clock when it first read the new level, not the
// ms of the poll that returned the event (that is 20 ms or more later, and
// later still when polls come late).
type Event struct {
	Button Button
	Kind   EventKind
	AtMs   uint32
}

// buttonDebounceMs is how long a level must hold before it counts.
const buttonDebounceMs = 20

// Buttons turns the five key pins into debounced Press and Release events.
// The pins are configured by the caller (input with pull-up). All state is
// in the value: no goroutine, no interrupt, no allocation.
type Buttons struct {
	pins     [ButtonCount]uc8179.InPin
	raw      [ButtonCount]bool   // last level read, true = pressed
	since    [ButtonCount]uint32 // ms when raw last changed
	stable   [ButtonCount]bool   // level held for buttonDebounceMs
	reported [ButtonCount]bool   // level the last returned event announced
}

// NewButtons returns a reader that starts with every button released.
func NewButtons(pins [ButtonCount]uc8179.InPin) *Buttons {
	return &Buttons{pins: pins}
}

// Poll samples the pins at nowMs, a millisecond clock that may wrap, and
// returns at most one event, stamped with the ms its level changed. A level counts once it has held for 20 ms; a held
// button gives one Press, then one Release when let go. A button that is down
// at the first Poll counts as pressed after 20 ms. When several buttons change
// on the same call, one event comes per call, the lowest-numbered button
// first, and the others follow on the next calls.
func (b *Buttons) Poll(nowMs uint32) (Event, bool) {
	for i := range b.pins {
		pressed := !b.pins[i].Get()
		if pressed != b.raw[i] {
			b.raw[i] = pressed
			b.since[i] = nowMs
		} else if pressed != b.stable[i] && nowMs-b.since[i] >= buttonDebounceMs {
			b.stable[i] = pressed
		}
	}
	for i := range b.stable {
		if b.stable[i] != b.reported[i] {
			b.reported[i] = b.stable[i]
			kind := Press
			if !b.stable[i] {
				kind = Release
			}
			return Event{Button(i), kind, b.since[i]}, true
		}
	}
	return Event{}, false
}
