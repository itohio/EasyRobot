//go:build rp2040 && digitalloop

package main

import (
	"github.com/itohio/EasyRobot/x/devices/i2s"
	"github.com/itohio/EasyRobot/x/devices/pcm1802"
	"github.com/itohio/EasyRobot/x/devices/pcm5102a"
)

// wiring says what the loop goes through, for the banner.
const wiring = "digital loop: the port reads its own data pin GP12, no converter, no cable (the chips named below are not in the loop)"

// declareChips makes the receive line the transmit line's pin, both in I2S framing: what the port sends it reads back, so the report shows
// the port's own noise floor and word alignment on both channels with nothing analog in the way. Build with -tags digitalloop.
func declareChips(port *i2s.RP2040) (*pcm1802.ADC, *pcm5102a.DAC, error) {
	adc, err := pcm1802.New(port, pcm1802.Config{DOUT: 12, MCLK: 14, Format: i2s.Philips})
	if err != nil {
		return nil, nil, err
	}
	dac, err := pcm5102a.New(port, pcm5102a.Config{DIN: 12})
	return adc, dac, err
}
