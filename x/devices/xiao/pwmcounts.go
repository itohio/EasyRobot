package xiao

import "github.com/itohio/EasyRobot/x/devices"

// PulseCounts converts a pulse width into the compare level of a PWM slice that counts 0..top once per period: the slice
// is high while its counter is below the level, and the counter takes top+1 values, so the level is us/periodUs of top+1
// (rounded down). A full-period pulse gives top, because the slice's level register is 16 bits and top+1 can be 65536.
// It uses integers only, so it allocates nothing and runs the same on a host and a Cortex-M0+.
func PulseCounts(us, periodUs, top uint32) (uint32, error) {
	if periodUs == 0 {
		return 0, devices.ErrInvalidState
	}
	if us > periodUs {
		return 0, devices.ErrInvalidValue
	}
	level := uint32(uint64(us) * (uint64(top) + 1) / uint64(periodUs))
	if level > top {
		level = top
	}
	return level, nil
}
