//go:build tinygo

package encoder

import (
	"machine"

	"github.com/itohio/EasyRobot/x/devices"
)

// configurePins makes both pins inputs with the pull-up the encoder's common-to-ground wiring needs. The pins must be devices.TinyGoPin
// (devices.NewTinyGoPin): that is the one Pin that can be configured.
func configurePins(pinA, pinB devices.Pin) error {
	for _, p := range [...]devices.Pin{pinA, pinB} {
		tp, ok := p.(devices.TinyGoPin)
		if !ok {
			return devices.ErrInvalidValue
		}
		tp.Configure(machine.PinConfig{Mode: machine.PinInputPullup})
	}
	return nil
}
