//go:build xiao_rp2040

package xiao

import (
	"errors"
	"machine"
	"sync"

	"github.com/itohio/EasyRobot/x/devices"
)

var (
	// ErrPinNotSupported is returned for a pin that is not a TinyGoPin or has no PWM slice.
	ErrPinNotSupported = errors.New("pin does not support PWM")
)

// slice is the part of TinyGo's machine.PWM0..PWM7 this device uses (machine_rp2_pwm.go: Configure :83, Channel :90,
// Top :137, Set :177).
type slice interface {
	Configure(config machine.PWMConfig) error
	Channel(pin machine.Pin) (uint8, error)
	Top() uint32
	Set(channel uint8, value uint32)
}

// RP2040PWMDevice drives servos from the RP2040's eight PWM slices. A slice has two outputs, A and B, that share one
// period; the arm's pads D8 (GPIO2) and D10 (GPIO3) are the A and B of slice 1, and every servo runs at 50 Hz, so
// sharing is harmless. Each output keeps its own pulse width.
type RP2040PWMDevice struct {
	mu         sync.Mutex
	frequency  uint32
	slices     [8]slice
	configured [8]bool
	channels   map[machine.Pin]*rp2040Channel
}

type rp2040Channel struct {
	device  *RP2040PWMDevice
	slice   slice
	channel uint8
}

// NewPWMDevice returns the RP2040 servo PWM device.
func NewPWMDevice() devices.PWMDevice {
	return &RP2040PWMDevice{
		slices:   [8]slice{machine.PWM0, machine.PWM1, machine.PWM2, machine.PWM3, machine.PWM4, machine.PWM5, machine.PWM6, machine.PWM7},
		channels: make(map[machine.Pin]*rp2040Channel),
	}
}

// periodNs is TinyGo's PWMConfig.Period for a frequency: nanoseconds.
func periodNs(frequency uint32) uint64 { return 1000000000 / uint64(frequency) }

// Configure sets the frequency every slice will use (50 Hz is the servo rate). A slice is configured when its first
// channel is requested.
func (d *RP2040PWMDevice) Configure(frequency uint32) error {
	if frequency == 0 {
		frequency = 50
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.setFrequency(frequency)
}

// SetFrequency changes the frequency of every configured slice. A channel's level is a count, not a pulse width, so the
// caller sets the pulse widths again.
func (d *RP2040PWMDevice) SetFrequency(frequency uint32) error {
	if frequency == 0 {
		return devices.ErrInvalidValue
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.setFrequency(frequency)
}

func (d *RP2040PWMDevice) setFrequency(frequency uint32) error {
	d.frequency = frequency
	for i, on := range d.configured {
		if on {
			if err := d.slices[i].Configure(machine.PWMConfig{Period: periodNs(frequency)}); err != nil {
				return err
			}
		}
	}
	return nil
}

// Channel returns the output of a pin: its slice is configured on the first request, and a second request for the same pin
// returns the same channel.
func (d *RP2040PWMDevice) Channel(pin devices.Pin) (devices.PWM, error) {
	p, ok := pin.(devices.TinyGoPin)
	if !ok {
		return nil, ErrPinNotSupported
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if ch, ok := d.channels[p.Pin]; ok {
		return ch, nil
	}
	n, err := machine.PWMPeripheral(p.Pin)
	if err != nil || int(n) >= len(d.slices) {
		return nil, ErrPinNotSupported
	}
	if d.frequency == 0 {
		d.frequency = 50
	}
	if !d.configured[n] {
		if err := d.slices[n].Configure(machine.PWMConfig{Period: periodNs(d.frequency)}); err != nil {
			return nil, err
		}
		d.configured[n] = true
	}
	c, err := d.slices[n].Channel(p.Pin)
	if err != nil {
		return nil, ErrPinNotSupported
	}
	ch := &rp2040Channel{device: d, slice: d.slices[n], channel: c}
	d.channels[p.Pin] = ch
	return ch, nil
}

// Set sets the duty cycle (0.0 to 1.0) as a share of the slice's counts.
func (c *rp2040Channel) Set(duty float32) error {
	if duty < 0 || duty > 1 {
		return devices.ErrInvalidValue
	}
	top := c.slice.Top()
	level := uint32(float32(top+1) * duty)
	if level > top {
		level = top
	}
	c.slice.Set(c.channel, level)
	return nil
}

// SetMicroseconds sets the pulse width: PulseCounts of the slice's top, at the device's frequency.
func (c *rp2040Channel) SetMicroseconds(us uint32) error {
	if c.device.frequency == 0 {
		return devices.ErrInvalidState
	}
	level, err := PulseCounts(us, 1000000/c.device.frequency, c.slice.Top())
	if err != nil {
		return err
	}
	c.slice.Set(c.channel, level)
	return nil
}

// Stop sets the output low.
func (c *rp2040Channel) Stop() error {
	c.slice.Set(c.channel, 0)
	return nil
}
