package encoder_test

import (
	"time"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/encoder"
)

// runEncoder is the use of an encoder on two pins of the platform (a devices.Pin each: devices.NewTinyGoPin(machine.Pin(n)) under TinyGo).
// A and B are the pins as the board wires them: clockwise counts up when the phases go 01, 11, 10, 00 (A, B); if a knob turns the wrong way,
// swap the two pins here.
func runEncoder(pinA, pinB devices.Pin) {
	// Create encoder with default configuration
	// Default: 2048 counts per revolution (512 PPR * 4x decoding)
	dev := encoder.New(pinA, pinB, encoder.DefaultConfig())

	// Or use custom configuration
	// dev := encoder.New(pinA, pinB, encoder.Config{
	// 	CountsPerRevolution: 4096, // 1024 PPR * 4x decoding
	// 	UpdateInterval:     50 * time.Millisecond,
	// })

	// Configure the encoder (sets up pins and interrupts)
	if err := dev.Configure(); err != nil {
		// handle error
		return
	}

	// Reset position to zero
	dev.Reset()

	// In your main loop, periodically read position and RPM
	for {
		// Read current position in counts
		position := dev.Position()
		println("Position:", position)

		// Read current RPM
		rpm := dev.RPM()
		println("RPM:", rpm)

		// Calculate revolutions from position
		revolutions := float64(position) / float64(dev.CountsPerRevolution())
		println("Revolutions:", revolutions)

		time.Sleep(100 * time.Millisecond)
	}
}

func ExampleNew() {
	_ = runEncoder // it loops forever on pins only a board has: the example is compiled, not run
}
