//go:build xiao_rp2040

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

// padTable is the XIAO RP2040's pad → chip-pin table.
var padTable = xiao.PadsRP2040

// Each line fails to compile if the table entry for the pad differs from TinyGo's own pin (board_xiao-rp2040.go:12-22):
// the index is zero only when they agree.
var _ = [1]struct{}{}[int(machine.D0)-26]
var _ = [1]struct{}{}[int(machine.D1)-27]
var _ = [1]struct{}{}[int(machine.D2)-28]
var _ = [1]struct{}{}[int(machine.D3)-29]
var _ = [1]struct{}{}[int(machine.D4)-6]
var _ = [1]struct{}{}[int(machine.D5)-7]
var _ = [1]struct{}{}[int(machine.D6)-0]
var _ = [1]struct{}{}[int(machine.D7)-1]
var _ = [1]struct{}{}[int(machine.D8)-2]
var _ = [1]struct{}{}[int(machine.D9)-4]
var _ = [1]struct{}{}[int(machine.D10)-3]
