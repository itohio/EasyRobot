// Package panel is the Elecrow CrowPanel 4.2" board's support code (ESP32-S3,
// 400×300 black and white): the five keys. The e-paper driver is
// x/devices/epd/uc8179. The firmware lives in cmd, the demo in demo and the
// bring-up experiments in bringup.
package panel

import (
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
	"github.com/itohio/tinygui/gesture"
)

// Button is one of the five panel keys. The CrowPanel wires each to ground
// with the pin's pull-up on, so a pressed key reads low: menu GPIO2, exit
// GPIO1, rotary down GPIO4, confirm GPIO5, rotary up GPIO6.
type Button uint8

const (
	// Menu is the menu key (GPIO2).
	Menu Button = iota
	// Exit is the exit key (GPIO1).
	Exit
	// Down is the rotary-down key (GPIO4).
	Down
	// Confirm is the confirm key (GPIO5).
	Confirm
	// Up is the rotary-up key (GPIO6).
	Up
	// ButtonCount is the number of keys, not a key: the length of the pins array NewButtons takes.
	ButtonCount
)

// EventKind is what happened to a button.
type EventKind uint8

const (
	// Press is the event of a key that went down: its pin read low for the debounce time.
	Press EventKind = iota
	// Release is the event of a pressed key that was let go: its pin read high for the debounce time.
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

// Buttons turns the five key pins into debounced Press and Release events.
// The pins are configured by the caller (input with pull-up). The debounce is
// tinygui's gesture.Debouncer: a level counts once it has held for
// gesture.DefaultDebounceMs (20 ms); this type reads the pins and maps the
// edges to the panel's Event. All state is in the value: no goroutine, no
// interrupt, no allocation.
type Buttons struct {
	pins [ButtonCount]uc8179.InPin
	deb  *gesture.Debouncer
}

// NewButtons returns a reader that starts with every button released.
func NewButtons(pins [ButtonCount]uc8179.InPin) *Buttons {
	return &Buttons{pins: pins, deb: gesture.NewDebouncer(int(ButtonCount), gesture.DefaultDebounceMs)}
}

// Poll samples the pins at nowMs, a millisecond clock that may wrap, and
// returns at most one event, stamped with the ms its level changed. A level
// counts once it has held for 20 ms; a held button gives one Press, then one
// Release when let go. A button that is down at the first Poll counts as
// pressed after 20 ms. When several buttons change on the same call, one event
// comes per call, the lowest-numbered button first, and the others follow on
// the next calls.
func (b *Buttons) Poll(nowMs uint32) (Event, bool) {
	var down uint8
	for i := range b.pins {
		if !b.pins[i].Get() { // pull-up: a pressed key reads low
			down |= 1 << i
		}
	}
	e, ok := b.deb.Poll(down, nowMs)
	if !ok {
		return Event{}, false
	}
	kind := Press
	if !e.Pressed {
		kind = Release
	}
	return Event{Button(e.Button), kind, e.AtMs}, true
}
