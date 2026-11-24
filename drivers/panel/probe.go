package panel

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
func (d *SSD1683) Probe() ProbeResult {
	var r ProbeResult
	r.Before = d.Busy.Get()
	d.pulseReset()
	r.ResOK = d.waitIdle(resetTimeoutMs) == nil
	r.AfterRes = d.Busy.Get()
	if !r.ResOK {
		return r
	}
	d.command(cmdSoftReset)
	r.SwReset = true
	r.SwResetOK = d.waitIdle(resetTimeoutMs) == nil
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

func appendLevel(dst []byte, high bool) []byte {
	if high {
		return append(dst, '1')
	}
	return append(dst, '0')
}

func appendWait(dst []byte, ok bool) []byte {
	if ok {
		return append(dst, "ok"...)
	}
	return append(dst, "timeout"...)
}
