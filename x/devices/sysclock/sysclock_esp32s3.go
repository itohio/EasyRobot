//go:build esp32s3

package sysclock

import "machine"

// Set moves the S3's CPU clock to the plan: 80, 160 or 240 MHz. It writes no register itself: it calls TinyGo's machine.SetCPUFrequency
// (machine_esp32s3.go:43-64), which writes CPU_PER_CONF, after refusing a plan TinyGo would refuse. The I2S source stays 160 MHz at every plan
// (I2SSourceHz), so a running esp32i2s port keeps its rate. TinyGo's own timers and peripherals that derive from the CPU or APB clock are not
// corrected here (machine's apbClock is a constant, machine_esp32s3.go:17): this device moves the CPU clock, it does not re-derive them.
func Set(p Plan) error {
	if _, err := s3Setting(p); err != nil {
		return err
	}
	return machine.SetCPUFrequency(p.Hz)
}
