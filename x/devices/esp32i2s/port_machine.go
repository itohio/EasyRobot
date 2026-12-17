//go:build esp32s3 || esp32c6

package esp32i2s

import (
	"machine"

	"github.com/itohio/EasyRobot/x/devices/i2s"
	"github.com/itohio/EasyRobot/x/devices/sysfreq"
)

// NewMachine is the port on machine.I2S0 (TinyGo's I2S0: the only block it exposes, machine_esp32xx_i2s.go:99) with the two clock pins. Call
// it once; the stream is TinyGo's global and is not shared.
func NewMachine(pins Pins) (*Port, error) { return New(machineStream{}, pins) }

// machineStream adapts machine.I2S0 to stream: full duplex (I2SModeSourceReceiver), 32-bit stereo, master, the standard from the setup.
type machineStream struct{}

func (machineStream) Configure(s Setup) error {
	std := machine.I2StandardPhilips
	if s.LeftJustified {
		std = machine.I2SStandardMSB
	}
	return machine.I2S0.Configure(machine.I2SConfig{
		SCK:            machine.Pin(s.SCK),
		WS:             machine.Pin(s.WS),
		SDO:            machine.Pin(s.SDO),
		SDI:            machine.Pin(s.SDI),
		Mode:           machine.I2SModeSourceReceiver,
		Standard:       std,
		DataFormat:     machine.I2SDataFormat32bit,
		AudioFrequency: s.Rate,
		Stereo:         true,
	})
}

func (machineStream) ReadStereo(b []uint32) (int, error)  { return machine.I2S0.ReadStereo(b) }
func (machineStream) WriteStereo(b []uint32) (int, error) { return machine.I2S0.WriteStereo(b) }
func (machineStream) Enable(on bool)                      { machine.I2S0.Enable(on) }
func (machineStream) RouteMCLK(pin uint8) error {
	o, err := NewMCLKOut(gpioMatrix{}, thisChip, i2s.Pin(pin))
	if err != nil {
		return err
	}
	o.Route()
	return nil
}
func (machineStream) CPUHz() (uint32, error) { return sysfreq.Hz() }
