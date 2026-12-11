//go:build rp2040 && !digitalloop

package main

import (
	"github.com/itohio/EasyRobot/x/devices/i2s"
	"github.com/itohio/EasyRobot/x/devices/pcm1802"
	"github.com/itohio/EasyRobot/x/devices/pcm5102a"
)

// wiring says what the loop goes through, for the banner.
const wiring = "analog loop: DAC board out to ADC board in"

// declareChips puts the two converters on the port: the PCM1802 board's data out on GP13 (its FMT0 pad is open: left-justified) and the
// PCM5102A board's data in on GP12 (FMT low: I2S).
func declareChips(port *i2s.RP2040) (*pcm1802.ADC, *pcm5102a.DAC, error) {
	adc, err := pcm1802.New(port, pcm1802.Config{DOUT: 13, MCLK: 14, Format: i2s.LeftJustified})
	if err != nil {
		return nil, nil, err
	}
	dac, err := pcm5102a.New(port, pcm5102a.Config{DIN: 12})
	return adc, dac, err
}
