//go:build esp32s3 || esp32c6

package esp32i2s

import (
	"device/esp"
	"machine"
	"time"

	"github.com/itohio/EasyRobot/x/devices/i2s"
	"github.com/itohio/EasyRobot/x/devices/sysfreq"
)

// NewMachine is the port on machine.I2S0 (TinyGo's I2S0: the only block it exposes, machine_esp32xx_i2s.go:99) with the two clock pins. Call
// it once; the stream is TinyGo's global and is not shared.
func NewMachine(pins Pins) (*Port, error) { return New(machineStream{}, pins) }

// machineStream adapts machine.I2S0 to stream: full duplex (I2SModeSourceReceiver), 32-bit stereo, master.
type machineStream struct{}

// Configure gives TinyGo the Philips standard; it writes both directions' MSB shift from the one, and SetMSBShift then sets each of them as the
// lines declared.
func (machineStream) Configure(s Setup) error {
	return machine.I2S0.Configure(machine.I2SConfig{
		SCK:            machine.Pin(s.SCK),
		WS:             machine.Pin(s.WS),
		SDO:            machine.Pin(s.SDO),
		SDI:            machine.Pin(s.SDI),
		Mode:           machine.I2SModeSourceReceiver,
		Standard:       machine.I2StandardPhilips,
		DataFormat:     machine.I2SDataFormat32bit,
		AudioFrequency: s.Rate,
		Stereo:         true,
	})
}

func (machineStream) ReadStereo(b []uint32) (int, error)  { return machine.I2S0.ReadStereo(b) }
func (machineStream) WriteStereo(b []uint32) (int, error) { return machine.I2S0.WriteStereo(b) }
func (machineStream) Enable(on bool)                      { machine.I2S0.Enable(on) }

// SetMSBShift writes I2S_RX_CONF1_REG RX_MSB_SHIFT and I2S_TX_CONF1_REG TX_MSB_SHIFT (bit 29 each, TRM v1.8 pp. 1063, 1069) of I2S0 and nothing
// else. The stream is stopped, so the values reach the clock domains with the register update Start does (machine_esp32xx_i2s.go:551, 570).
func (machineStream) SetMSBShift(rx, tx bool) {
	esp.I2S0.SetRX_CONF1_RX_MSB_SHIFT(bit(rx))
	esp.I2S0.SetTX_CONF1_TX_MSB_SHIFT(bit(tx))
}

// SetRXWordSelect writes I2S_RX_CONF_REG I2S_RX_WS_IDLE_POL (bit 17, TRM v1.8 p.1062) of I2S0 and nothing else; the transmit side's is not touched.
func (machineStream) SetRXWordSelect(leftHigh bool) {
	esp.I2S0.SetRX_CONF_RX_WS_IDLE_POL(bit(leftHigh))
}

func bit(b bool) uint32 {
	if b {
		return 1
	}
	return 0
}

func (machineStream) RouteMCLK(pin uint8) error {
	o, err := NewMCLKOut(gpioMatrix{}, thisChip, i2s.Pin(pin))
	if err != nil {
		return err
	}
	o.Route()
	return nil
}
func (machineStream) CPUHz() (uint32, error) { return sysfreq.Hz() }

// Now is the runtime's monotonic clock, as a count of nanoseconds from the first call.
func (machineStream) Now() int64 { return int64(time.Since(epoch)) }

// epoch is the origin Now counts from; time.Since reads TinyGo's monotonic clock and allocates nothing.
var epoch = time.Now()
