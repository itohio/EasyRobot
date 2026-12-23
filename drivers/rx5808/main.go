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

	"github.com/itohio/EasyRobot/x/devices/rx5808"
)

// out is a machine.Pin as an rx5808.Line.
type out machine.Pin

func (o out) Set(high bool) error { machine.Pin(o).Set(high); return nil }

func line(n machine.Pin) out {
	n.Configure(machine.PinConfig{Mode: machine.PinOutput})
	return out(n)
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
