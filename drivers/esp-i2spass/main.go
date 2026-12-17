//go:build esp32s3

// Command esp-i2spass is the I2S pass-through of an ESP32-S3 with a PCM1802 ADC board and a PCM5102A DAC board: what the ADC receives goes
// out to the DAC unchanged. It is the ESP counterpart of drivers/i2spass and uses the same devices: x/devices/esp32i2s's Port over TinyGo's
// machine.I2S0, x/devices/sysclock for the CPU clock, x/devices/pcm1802 and x/devices/pcm5102a for the chips. The ADC's master clock
// (256 fs, SCKI) is the I2S block's own, routed to a pin (esp32i2s.MCLKOut), so it is locked to BCK and LRCK.
//
// Wiring (GPIO numbers; the pins avoid the S3's strapping pins 0, 3, 45, 46, the USB pins 19, 20 and the flash and PSRAM pins):
//
//	BCK   GPIO4    to both boards' BCK
//	LRCK  GPIO5    to both boards' LRCK
//	MCLK  GPIO6    to the PCM1802's SCKI
//	DOUT  GPIO7    from the PCM1802's DOUT
//	DIN   GPIO8    to the PCM5102A's DIN
//
// The precision of the sample clock is the program's choice (see the README): MaxErrorExact refuses any rate the divider does not make exactly,
// MaxErrorAudio (here) accepts up to 2,000 ppm. At 48 kHz both are exact on the ESP.
//
// Build: tinygo build -target=esp32s3-generic -o esp-i2spass.bin ./drivers/esp-i2spass
package main

import (
	"machine"
	"time"

	"github.com/itohio/EasyRobot/x/devices/esp32i2s"
	"github.com/itohio/EasyRobot/x/devices/i2s"
	"github.com/itohio/EasyRobot/x/devices/pcm1802"
	"github.com/itohio/EasyRobot/x/devices/pcm5102a"
	"github.com/itohio/EasyRobot/x/devices/sysclock"
)

// precision is the user's choice of how far the sample clock may be from the rate asked for: i2s.MaxErrorExact or i2s.MaxErrorAudio.
const precision = i2s.MaxErrorAudio

func say(s string) { machine.Serial.Write([]byte(s + "\n")) }

func fatal(what string, err error) {
	for {
		say("esp-i2spass: " + what + ": " + err.Error())
		time.Sleep(time.Second)
	}
}

func main() {
	time.Sleep(time.Second)                               // a host has time to open the port
	if err := sysclock.Set(sysclock.MHz240); err != nil { // TinyGo's S3 clock, set explicitly: the I2S source stays 160 MHz at every plan
		fatal("system clock", err)
	}
	port, err := esp32i2s.NewMachine(esp32i2s.Pins{SCK: 4, WS: 5})
	if err != nil {
		fatal("port", err)
	}
	if _, err = pcm1802.New(port, pcm1802.Config{DOUT: 7, MCLK: 6, Format: i2s.LeftJustified}); err != nil { // the board's FMT0 pad is open
		fatal("adc", err)
	}
	if _, err = pcm5102a.New(port, pcm5102a.Config{DIN: 8}); err != nil {
		fatal("dac", err)
	}
	cfg := i2s.DefaultConfig() // 48 kHz, 64-frame blocks
	cfg.MaxErrorPPM = precision
	if err = port.Configure(cfg); err != nil {
		fatal("configure", err)
	}
	if err = port.Start(); err != nil {
		fatal("start", err)
	}
	for {
		b, err := port.Take()
		if err != nil {
			fatal("take", err)
		}
		copy(b.TX, b.RX)
		if err = port.Release(b); err != nil {
			fatal("release", err)
		}
	}
}
