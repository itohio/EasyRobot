//go:build sam && xiao

package main

import (
	"machine"

	"github.com/itohio/EasyRobot/x/devices/xiao"
)

var (
	uart = machine.Serial
	tx   = machine.UART_TX_PIN
	rx   = machine.UART_RX_PIN
)

// padTable is the XIAO SAMD21's pad → chip-pin table.
var padTable = xiao.PadsSAMD21

// Each line fails to compile if the table entry for the pad differs from TinyGo's own pin (board_xiao.go:12-22): the
// index is zero only when they agree.
var _ = [1]struct{}{}[int(machine.D0)-2]
var _ = [1]struct{}{}[int(machine.D1)-4]
var _ = [1]struct{}{}[int(machine.D2)-10]
var _ = [1]struct{}{}[int(machine.D3)-11]
var _ = [1]struct{}{}[int(machine.D4)-8]
var _ = [1]struct{}{}[int(machine.D5)-9]
var _ = [1]struct{}{}[int(machine.D6)-40]
var _ = [1]struct{}{}[int(machine.D7)-41]
var _ = [1]struct{}{}[int(machine.D8)-7]
var _ = [1]struct{}{}[int(machine.D9)-5]
var _ = [1]struct{}{}[int(machine.D10)-6]

// timerMapping provides backward compatibility for existing servo code.
// Maps XIAO pins to their TCC peripherals.
// TODO: Migrate servo controls to use xiao.NewPWMDevice() directly instead of this function
func timerMapping(pin machine.Pin) (*machine.TCC, bool) {
	// Use XIAO PWM device to get the mapping
	// Create a temporary device instance to access the mapping
	pwmDevice := xiao.NewPWMDevice().(*xiao.XIAOPWMDevice)
	mapping, ok := pwmDevice.GetMapping(pin)
	if !ok {
		return nil, false
	}
	return mapping.TCC, true
}
