package bringup

import "time"

// OutPin is an output pin and InPin an input pin (machine.Pin satisfies both): this
// package declares its own, the same one-method interfaces the driver's, so that
// the pad and rail measurements need nothing from the driver.
type (
	OutPin interface {
		High()
		Low()
	}
	InPin interface{ Get() bool }
)

// Hiz reads BUSY with panel power off while the panel lines (SCK, MOSI, CS,
// D/C, RES) are released, so they cannot back-power the controller.
type Hiz struct {
	Busy    InPin
	Release func() // panel lines to inputs with no pull
	Restore func() // panel lines back to their driven modes
	Power   OutPin // panel 3.3 V enable, high = on
	Delay   func(time.Duration)
}

// HizResult holds the BUSY levels (true = high) of one Measure.
type HizResult struct {
	Before   bool // power on, lines driven
	PowerOff bool // 200 ms after power went off with the lines released
	PowerOn  bool // 200 ms after power came back and the lines were restored
}

// Measure samples BUSY, releases the panel lines, switches panel power off,
// then on again with the lines restored. It ends with power on.
func (h Hiz) Measure() HizResult {
	var res HizResult
	res.Before = h.Busy.Get()
	h.Release()
	h.Power.Low()
	h.Delay(railOff)
	res.PowerOff = h.Busy.Get()
	h.Power.High()
	h.Restore()
	h.Delay(railOff)
	res.PowerOn = h.Busy.Get()
	return res
}

// AppendHiz appends the hiz answer line, newline included:
// hiz before=<0|1> power_off=<0|1> power_on=<0|1> off_ms=200
func AppendHiz(dst []byte, r HizResult) []byte {
	dst = append(dst, "hiz before="...)
	dst = appendLevel(dst, r.Before)
	dst = append(dst, " power_off="...)
	dst = appendLevel(dst, r.PowerOff)
	dst = append(dst, " power_on="...)
	dst = appendLevel(dst, r.PowerOn)
	dst = append(dst, " off_ms="...)
	dst = appendUint(dst, uint(railOff/time.Millisecond))
	return append(dst, '\n')
}
