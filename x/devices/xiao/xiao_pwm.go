//go:build sam && xiao

// Package xiao provides XIAO-specific device implementations.
// XIAO is based on SAM D21 microcontroller which uses TCC (Timer/Counter Controller) for PWM.
package xiao

import (
	"errors"
	"machine"
	"sync"

	"github.com/itohio/EasyRobot/x/devices"
)

var (
	// ErrPinNotSupported is returned by Channel for a pin with no TCC mapping, or one the TCC refuses.
	ErrPinNotSupported = errors.New("pin does not support PWM")
	// ErrInvalidChannel is returned by Channel for a pin that is not a devices.TinyGoPin.
	ErrInvalidChannel = errors.New("invalid PWM channel")
)

// PinTCCMapping names the TCC peripheral that drives a pin. The compare channel is not stored: it is fixed by the pin
// (TCC.Channel finds it and muxes the pin), and getting it from the pin is what keeps it right.
type PinTCCMapping struct {
	TCC *machine.TCC
}

// XIAOPWMDevice provides PWM functionality for XIAO board using TCC peripherals.
type XIAOPWMDevice struct {
	mu         sync.Mutex
	frequency  uint32
	channels   map[machine.Pin]*XIAOPWMChannel
	tccMap     map[machine.Pin]PinTCCMapping
	configured map[*machine.TCC]bool
}

// XIAOPWMChannel represents a single PWM channel on XIAO.
type XIAOPWMChannel struct {
	device  *XIAOPWMDevice
	pin     machine.Pin
	mapping PinTCCMapping
	channel uint8 // the TCC compare channel of the pin, from TCC.Channel
}

// NewPWMDevice creates a new PWM device for XIAO board.
func NewPWMDevice() devices.PWMDevice {
	return &XIAOPWMDevice{
		channels:   make(map[machine.Pin]*XIAOPWMChannel),
		tccMap:     getXIAOTCCMapping(),
		configured: make(map[*machine.TCC]bool),
	}
}

// GetMapping returns the TCC mapping for a pin (for backward compatibility).
// This is exported for use by legacy code that needs direct TCC access.
func (d *XIAOPWMDevice) GetMapping(pin machine.Pin) (PinTCCMapping, bool) {
	mapping, ok := d.tccMap[pin]
	return mapping, ok
}

// getXIAOTCCMapping returns the TCC that drives each XIAO pin. The SAM D21 routes a pin to a TCC output on peripheral function E or F
// (SAM D21 datasheet, I/O multiplexing table; TinyGo's machine.pinTimerMapping holds the same facts, and TCC.Channel refuses a pin
// that is not on the TCC, so a wrong entry here is an error, not a silent wrong output).
//
//	pin  SAM D21  function E        function F        used here
//	D1   PA04     TCC0 WO[0]                          TCC0 ch 0
//	D9   PA05     TCC0 WO[1]                          TCC0 ch 1
//	D2   PA10     TCC1 WO[0]        TCC0 WO[2]        TCC0 ch 2
//	D3   PA11     TCC1 WO[1]        TCC0 WO[3]        TCC0 ch 3
//	D10  PA06     TCC1 WO[0]                          TCC1 ch 0
//	D8   PA07     TCC1 WO[1]                          TCC1 ch 1
//	D4   PA08     TCC0 WO[0]        TCC1 WO[2]        TCC1 ch 2
//	D5   PA09     TCC0 WO[1]        TCC1 WO[3]        TCC1 ch 3
//
// D0 (PA02) and D6, D7 (PB08, PB09) have no TCC output (a TC or the DAC only) and are not listed. A0, A1 and A2 are the same pins as D0,
// D1 and D2 (PA02, PA04, PA10); the table keys are the D names only.
// The choices make every pin its own compare channel (a channel shared by two pins has one duty cycle). D8, D9 and D10 are the pins the
// manipulator firmware drives.
func getXIAOTCCMapping() map[machine.Pin]PinTCCMapping {
	return map[machine.Pin]PinTCCMapping{
		machine.D1:  {machine.TCC0},
		machine.D9:  {machine.TCC0},
		machine.D2:  {machine.TCC0},
		machine.D3:  {machine.TCC0},
		machine.D10: {machine.TCC1},
		machine.D8:  {machine.TCC1},
		machine.D4:  {machine.TCC1},
		machine.D5:  {machine.TCC1},
	}
}

// Configure initializes the PWM device with the specified frequency.
// Default frequency is 50Hz (common for servos).
func (d *XIAOPWMDevice) Configure(frequency uint32) error {
	if frequency == 0 {
		frequency = 50 // Default: 50Hz for servos
	}

	d.mu.Lock()
	defer d.mu.Unlock()

	d.frequency = frequency

	// Configure all TCC peripherals that are in use
	tccConfigured := make(map[*machine.TCC]bool)

	// Configure TCCs for all pins in the mapping (even if not yet used)
	for _, mapping := range d.tccMap {
		if !tccConfigured[mapping.TCC] {
			err := d.configureTCC(mapping.TCC, frequency)
			if err != nil {
				return err
			}
			tccConfigured[mapping.TCC] = true
		}
	}

	return nil
}

// timerPeriod is the TCC period for a frequency: TinyGo's PWMConfig.Period is in nanoseconds.
func timerPeriod(frequency uint32) uint64 { return 1000000000 / uint64(frequency) }

// configureTCC configures a TCC peripheral for PWM operation at frequency; TinyGo picks the prescaler from the period.
func (d *XIAOPWMDevice) configureTCC(tcc *machine.TCC, frequency uint32) error {
	if err := tcc.Configure(machine.PWMConfig{Period: timerPeriod(frequency)}); err != nil {
		return err
	}
	d.configured[tcc] = true
	return nil
}

// SetFrequency changes the PWM frequency for all channels. The duty of a channel is a fraction of the period, so it is set again to
// keep the pulse width in microseconds only by the caller; this does not rewrite the compare values.
func (d *XIAOPWMDevice) SetFrequency(frequency uint32) error {
	if frequency == 0 {
		return devices.ErrInvalidValue
	}

	d.mu.Lock()
	defer d.mu.Unlock()

	if d.frequency == frequency {
		return nil // Already at this frequency
	}

	for tcc := range d.configured {
		if err := d.configureTCC(tcc, frequency); err != nil {
			return err
		}
	}
	d.frequency = frequency
	return nil
}

// Channel returns a PWM channel for the specified pin: a devices.TinyGoPin of a pin in the table above.
func (d *XIAOPWMDevice) Channel(pin devices.Pin) (devices.PWM, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	p, ok := pin.(devices.TinyGoPin)
	if !ok {
		return nil, ErrInvalidChannel
	}
	machinePin := p.Pin

	mapping, ok := d.tccMap[machinePin]
	if !ok {
		return nil, ErrPinNotSupported
	}
	if ch, exists := d.channels[machinePin]; exists {
		return ch, nil
	}

	if d.frequency == 0 {
		d.frequency = 50 // Default frequency
	}
	if !d.configured[mapping.TCC] {
		if err := d.configureTCC(mapping.TCC, d.frequency); err != nil {
			return nil, err
		}
	}
	// TCC.Channel muxes the pin to the TCC and returns its compare channel; a pin that is not on this TCC is refused.
	channel, err := mapping.TCC.Channel(machinePin)
	if err != nil {
		return nil, ErrPinNotSupported
	}

	ch := &XIAOPWMChannel{device: d, pin: machinePin, mapping: mapping, channel: channel}
	d.channels[machinePin] = ch
	return ch, nil
}

// Set sets the duty cycle (0.0 to 1.0) as a fraction of the TCC's period (its Top).
func (ch *XIAOPWMChannel) Set(duty float32) error {
	if duty < 0.0 || duty > 1.0 {
		return devices.ErrInvalidValue
	}
	tcc := ch.mapping.TCC
	tcc.Set(ch.channel, uint32(float32(tcc.Top())*duty))
	return nil
}

// SetMicroseconds sets the pulse width in microseconds.
// Commonly used for servo control (typically 500-2500 microseconds for servos).
func (ch *XIAOPWMChannel) SetMicroseconds(us uint32) error {
	if ch.device.frequency == 0 {
		return devices.ErrInvalidState
	}

	// Calculate duty cycle from microseconds
	// Period in microseconds = 1,000,000 / frequency
	periodUs := uint32(1000000 / ch.device.frequency)

	if us > periodUs {
		return devices.ErrInvalidValue
	}

	// Duty = us / periodUs
	duty := float32(us) / float32(periodUs)

	return ch.Set(duty)
}

// Stop stops the PWM output (sets duty to 0).
func (ch *XIAOPWMChannel) Stop() error {
	return ch.Set(0.0)
}
