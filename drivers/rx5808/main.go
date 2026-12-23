//go:build tinygo

// Command rx5808 steps an RX5808 receiver through the eight Raceband channels, two seconds each, over three
// GPIO lines: DATA on pin 10, CLK on pin 11, the latch (LE) on pin 12. The module must have the SPI mod (see
// package rx5808). The bus has no read-back, so watch the receiver's video output to see it move.
//
// Build: tinygo build -target=waveshare-rp2040-zero -o rx5808.uf2 ./drivers/rx5808
//
//	tinygo build -target=esp32s3-generic -o rx5808.bin ./drivers/rx5808
package main

import (
	"machine"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/rx5808"
)

// line configures n as an output and returns it as an rx5808.Line (a machine.Pin is a devices.Pin through
// devices.NewTinyGoPin).
func line(n machine.Pin) rx5808.Line {
	n.Configure(machine.PinConfig{Mode: machine.PinOutput})
	return rx5808.PinLine(devices.NewTinyGoPin(n))
}

func main() {
	bus := rx5808.NewBitBang(line(10), line(11)) // paced at rx5808.DefaultHalfPeriod (1 µs) between edges
	rx := rx5808.New(bus.Device(line(12)), nil)
	for {
		for ch := 1; ch <= rx5808.ChannelsPerBand; ch++ {
			if err := rx.SetChannel("R", ch); err != nil {
				println("rx5808:", err.Error())
			} else {
				println("R", ch, rx.Frequency(), "MHz")
			}
			time.Sleep(2 * time.Second)
		}
	}
}
