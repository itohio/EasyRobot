//go:build !tinygo && linux

// Package devices provides Raspberry Pi hardware interface implementations.
// This file implements PWM (Pulse Width Modulation) using Linux sysfs PWM interface.
package devices

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"time"
)

var (
	// ErrPinNotSupported is returned when a pin does not support PWM
	ErrPinNotSupported = fmt.Errorf("pin does not support PWM")
	// ErrPWMNotConfigured is returned when PWM is used before configuration
	ErrPWMNotConfigured = fmt.Errorf("PWM device not configured")
)

// defaultPWMSysfsRoot is where the kernel lists the PWM controllers.
const defaultPWMSysfsRoot = "/sys/class/pwm"

// PWMRoute is where a GPIO pin's PWM output is in sysfs: the PWM controller /sys/class/pwm/pwmchip<Chip> and the
// channel of it, pwm<Channel>.
type PWMRoute struct {
	Chip    int // PWM chip number (usually 0)
	Channel int // PWM channel number (0 or 1 on a Raspberry Pi)
}

// raspberryPiPWMPins maps GPIO pin numbers to PWM chip and channel.
// Raspberry Pi hardware PWM pins (BCM numbering):
// - GPIO 12, 18 -> PWM0 (channel 0) - Hardware PWM
// - GPIO 13, 19 -> PWM1 (channel 1) - Hardware PWM
// Note: GPIO 12/13 and 18/19 are alternate functions on the same PWM channels.
// GPIO 18 and 19 are more commonly available and recommended.
// PWM must be enabled in device tree (typically enabled by default on newer Raspberry Pi OS).
var raspberryPiPWMPins = map[int]PWMRoute{
	12: {Chip: 0, Channel: 0}, // PWM0
	18: {Chip: 0, Channel: 0}, // PWM0 (alternate)
	13: {Chip: 0, Channel: 1}, // PWM1
	19: {Chip: 0, Channel: 1}, // PWM1 (alternate)
}

// LinuxPWMDevice provides PWM functionality for Linux (Raspberry Pi) using sysfs PWM interface.
type LinuxPWMDevice struct {
	sysfsRoot  string              // directory of the pwmchipN directories
	sleep      func(time.Duration) // waits for sysfs to create an exported channel's directory
	mu         sync.Mutex
	pins       map[int]PWMRoute // GPIO pin number to its PWM chip and channel
	frequency  uint32           // Frequency in Hz
	channels   map[*LinuxPin]*LinuxPWMChannel
	configured bool
}

// LinuxPWMChannel represents a single PWM channel on Linux.
type LinuxPWMChannel struct {
	device   *LinuxPWMDevice
	pin      *LinuxPin
	chip     int
	channel  int
	periodNs int64 // Period in nanoseconds
	enabled  bool
}

// NewPWMDevice creates a new PWM device for Linux (Raspberry Pi): GPIO 12, 13, 18 and 19.
func NewPWMDevice() PWMDevice {
	return NewPWMDeviceWithPins(raspberryPiPWMPins)
}

// NewPWMDeviceWithPins creates a new PWM device for a Linux board whose PWM pins are the ones in pins: a GPIO pin number
// to the PWM chip and channel it is on. A pin not in pins is refused by Channel with ErrPinNotSupported. The device
// keeps its own copy of pins.
func NewPWMDeviceWithPins(pins map[int]PWMRoute) PWMDevice {
	own := make(map[int]PWMRoute, len(pins))
	for pin, route := range pins {
		own[pin] = route
	}
	return &LinuxPWMDevice{
		sysfsRoot: defaultPWMSysfsRoot,
		sleep:     time.Sleep,
		pins:      own,
		channels:  make(map[*LinuxPin]*LinuxPWMChannel),
	}
}

// Configure configures the PWM device with the specified frequency.
func (d *LinuxPWMDevice) Configure(frequency uint32) error {
	d.mu.Lock()
	defer d.mu.Unlock()

	if frequency == 0 {
		return fmt.Errorf("frequency must be greater than 0")
	}

	d.frequency = frequency
	d.configured = true

	// Update all existing channels with the new frequency
	for _, ch := range d.channels {
		periodNs := int64(1e9 / float64(frequency))
		if err := ch.setPeriod(periodNs); err != nil {
			return fmt.Errorf("failed to update channel period: %w", err)
		}
		ch.periodNs = periodNs
	}

	return nil
}

// SetFrequency changes the PWM frequency for all channels.
func (d *LinuxPWMDevice) SetFrequency(frequency uint32) error {
	return d.Configure(frequency)
}

// Channel returns a PWM channel for the specified pin.
func (d *LinuxPWMDevice) Channel(pin Pin) (PWM, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	if !d.configured {
		return nil, ErrPWMNotConfigured
	}

	linuxPin, ok := pin.(*LinuxPin)
	if !ok {
		return nil, fmt.Errorf("pin must be a LinuxPin")
	}

	// Check if channel already exists
	if ch, exists := d.channels[linuxPin]; exists {
		return ch, nil
	}

	// Get GPIO pin number
	pinNum := linuxPin.PinNum()

	// Check if pin supports PWM
	route, ok := d.pins[pinNum]
	if !ok {
		return nil, fmt.Errorf("GPIO %d does not support hardware PWM: %w", pinNum, ErrPinNotSupported)
	}

	// Create channel
	channel := &LinuxPWMChannel{
		device:   d,
		pin:      linuxPin,
		chip:     route.Chip,
		channel:  route.Channel,
		periodNs: int64(1e9 / float64(d.frequency)),
	}

	// Export PWM channel
	if err := channel.export(); err != nil {
		return nil, fmt.Errorf("failed to export PWM channel: %w", err)
	}

	// Set period
	if err := channel.setPeriod(channel.periodNs); err != nil {
		channel.unexport()
		return nil, fmt.Errorf("failed to set PWM period: %w", err)
	}

	// Store channel
	d.channels[linuxPin] = channel

	return channel, nil
}

// chipPath is a file of the channel's PWM controller.
func (ch *LinuxPWMChannel) chipPath(name string) string {
	return filepath.Join(ch.device.sysfsRoot, fmt.Sprintf("pwmchip%d", ch.chip), name)
}

// channelPath is a file of the channel itself, which exists once the channel is exported.
func (ch *LinuxPWMChannel) channelPath(name string) string {
	return ch.chipPath(filepath.Join(fmt.Sprintf("pwm%d", ch.channel), name))
}

// export exports the PWM channel via sysfs.
func (ch *LinuxPWMChannel) export() error {
	exportPath := ch.chipPath("export")

	// Check if already exported
	pwmPath := ch.chipPath(fmt.Sprintf("pwm%d", ch.channel))
	if _, err := os.Stat(pwmPath); err == nil {
		// Already exported
		return nil
	}

	// Export the channel
	if err := os.WriteFile(exportPath, []byte(strconv.Itoa(ch.channel)), 0); err != nil {
		return fmt.Errorf("failed to export PWM channel %d: %w", ch.channel, err)
	}

	// Wait for sysfs to create the directory
	ch.device.sleep(100 * time.Millisecond)

	return nil
}

// unexport unexports the PWM channel via sysfs.
func (ch *LinuxPWMChannel) unexport() error {
	return os.WriteFile(ch.chipPath("unexport"), []byte(strconv.Itoa(ch.channel)), 0)
}

// setPeriod sets the PWM period in nanoseconds.
func (ch *LinuxPWMChannel) setPeriod(periodNs int64) error {
	return os.WriteFile(ch.channelPath("period"), []byte(strconv.FormatInt(periodNs, 10)), 0)
}

// setDutyCycle sets the PWM duty cycle in nanoseconds.
func (ch *LinuxPWMChannel) setDutyCycle(dutyNs int64) error {
	if dutyNs < 0 {
		dutyNs = 0
	}
	if dutyNs > ch.periodNs {
		dutyNs = ch.periodNs
	}

	return os.WriteFile(ch.channelPath("duty_cycle"), []byte(strconv.FormatInt(dutyNs, 10)), 0)
}

// enable enables the PWM channel.
func (ch *LinuxPWMChannel) enable() error {
	if ch.enabled {
		return nil
	}

	enablePath := ch.channelPath("enable")
	if err := os.WriteFile(enablePath, []byte("1"), 0); err != nil {
		return fmt.Errorf("failed to enable PWM channel: %w", err)
	}

	ch.enabled = true
	return nil
}

// disable disables the PWM channel.
func (ch *LinuxPWMChannel) disable() error {
	if !ch.enabled {
		return nil
	}

	enablePath := ch.channelPath("enable")
	if err := os.WriteFile(enablePath, []byte("0"), 0); err != nil {
		return fmt.Errorf("failed to disable PWM channel: %w", err)
	}

	ch.enabled = false
	return nil
}

// Set sets the duty cycle (0.0 to 1.0).
func (ch *LinuxPWMChannel) Set(duty float32) error {
	if duty < 0.0 {
		duty = 0.0
	}
	if duty > 1.0 {
		duty = 1.0
	}

	dutyNs := int64(float64(ch.periodNs) * float64(duty))

	if err := ch.setDutyCycle(dutyNs); err != nil {
		return err
	}

	return ch.enable()
}

// SetMicroseconds sets the pulse width in microseconds.
func (ch *LinuxPWMChannel) SetMicroseconds(us uint32) error {
	dutyNs := int64(us) * 1000 // Convert microseconds to nanoseconds

	if err := ch.setDutyCycle(dutyNs); err != nil {
		return err
	}

	return ch.enable()
}

// Stop stops the PWM output by disabling the channel; the duty cycle is left as set.
func (ch *LinuxPWMChannel) Stop() error {
	return ch.disable()
}

// Close closes the PWM channel and unexports it.
func (ch *LinuxPWMChannel) Close() error {
	ch.device.mu.Lock()
	defer ch.device.mu.Unlock()

	if err := ch.disable(); err != nil {
		return err
	}

	if err := ch.unexport(); err != nil {
		return err
	}

	// Remove from device's channel map
	delete(ch.device.channels, ch.pin)

	return nil
}
