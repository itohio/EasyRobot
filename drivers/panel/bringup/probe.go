package bringup

import "github.com/itohio/EasyRobot/x/devices/epd/uc8179"

// ProbeResult is what the BUSY line did during a reset without a refresh.
// Levels are true when BUSY reads high.
type ProbeResult struct {
	Before       bool // BUSY before RES
	AfterRes     bool // BUSY when the wait after RES ended
	ResOK        bool // BUSY released within the wait after RES
	SwReset      bool // 0x12 was sent (only after RES released)
	AfterSwReset bool // BUSY when the wait after 0x12 ended
	SwResetOK    bool // BUSY released within the wait after 0x12
}

// Probe samples BUSY, pulses RES and waits for the release as FullFrame
// does, then sends 0x12 and waits again only if the first wait released.
// It writes no RAM and starts no refresh.
func Probe(d *uc8179.Device) ProbeResult {
	var r ProbeResult
	r.Before = d.Busy.Get()
	d.PulseReset()
	r.ResOK = d.WaitLow(uc8179.ResetTimeoutMs) == nil
	r.AfterRes = d.Busy.Get()
	if !r.ResOK {
		return r
	}
	d.SendCommand(uc8179.CmdRefresh)
	r.SwReset = true
	r.SwResetOK = d.WaitLow(uc8179.ResetTimeoutMs) == nil
	r.AfterSwReset = d.Busy.Get()
	return r
}

// AppendProbe appends the probe answer line, newline included:
// probe before=<0|1> after_res=<0|1> res_wait=<ok|timeout>
// after_swreset=<0|1|skipped> swreset_wait=<ok|timeout|skipped>
func AppendProbe(dst []byte, r ProbeResult) []byte {
	dst = append(dst, "probe before="...)
	dst = appendLevel(dst, r.Before)
	dst = append(dst, " after_res="...)
	dst = appendLevel(dst, r.AfterRes)
	dst = append(dst, " res_wait="...)
	dst = appendWait(dst, r.ResOK)
	dst = append(dst, " after_swreset="...)
	if r.SwReset {
		dst = appendLevel(dst, r.AfterSwReset)
	} else {
		dst = append(dst, "skipped"...)
	}
	dst = append(dst, " swreset_wait="...)
	if r.SwReset {
		dst = appendWait(dst, r.SwResetOK)
	} else {
		dst = append(dst, "skipped"...)
	}
	return append(dst, '\n')
}

func appendWait(dst []byte, ok bool) []byte {
	if ok {
		return append(dst, "ok"...)
	}
	return append(dst, "timeout"...)
}
