package bringup

import "time"

// railOff is how long panel power stays off, and how long it settles on again.
const railOff = 200 * time.Millisecond

// Rail reads the BUSY pin against its pull-down and the panel power switch,
// without resetting or talking to the controller.
type Rail struct {
	Busy     InPin
	PullDown func(on bool) // switches BUSY's internal pull-down
	Power    OutPin        // panel 3.3 V enable, high = on
	Delay    func(time.Duration)
}

// RailResult holds the BUSY levels (true = high) of one Measure.
type RailResult struct {
	Before   bool // plain input
	PullDown bool // 1 ms after the pull-down went on
	PowerOff bool // 200 ms after panel power went off
	PowerOn  bool // 200 ms after panel power came back
}

// Measure samples BUSY as a plain input, with the pull-down on, with panel
// power off and with it on again. It leaves the pull-down off and power on.
func (r Rail) Measure() RailResult {
	var res RailResult
	res.Before = r.Busy.Get()
	r.PullDown(true)
	r.Delay(time.Millisecond)
	res.PullDown = r.Busy.Get()
	r.PullDown(false)
	r.Power.Low()
	r.Delay(railOff)
	res.PowerOff = r.Busy.Get()
	r.Power.High()
	r.Delay(railOff)
	res.PowerOn = r.Busy.Get()
	return res
}

// AppendRail appends the rail answer line, newline included:
// rail before=<0|1> pulldown=<0|1> power_off=<0|1> power_on=<0|1> off_ms=200
func AppendRail(dst []byte, r RailResult) []byte {
	dst = append(dst, "rail before="...)
	dst = appendLevel(dst, r.Before)
	dst = append(dst, " pulldown="...)
	dst = appendLevel(dst, r.PullDown)
	dst = append(dst, " power_off="...)
	dst = appendLevel(dst, r.PowerOff)
	dst = append(dst, " power_on="...)
	dst = appendLevel(dst, r.PowerOn)
	dst = append(dst, " off_ms="...)
	dst = appendUint(dst, uint(railOff/time.Millisecond))
	return append(dst, '\n')
}

// appendLevel appends '1' for high and '0' for low (a copy of the driver
// package's, which probe.go and the other answer lines there still use until
// they move too).
func appendLevel(dst []byte, high bool) []byte {
	if high {
		return append(dst, '1')
	}
	return append(dst, '0')
}
