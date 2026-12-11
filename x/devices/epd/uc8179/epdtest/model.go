package epdtest

import "time"

// TimeModel is a fake SPI with a timing model, wrapped around a Wire: each byte
// costs 8 bit-times at the clock the bus was last set to, and a refresh (0x12)
// holds BUSY low for 43 ms plus 19.8 ms a frame, the frame count read from the
// tables the device sent (PANEL-GRAY-2, section 2: 19.8 ms a frame and 43 ms
// fixed, measured on the glass with the 3 to 9 frame sweep). A model, not a
// measurement: for the 12-frame clearing drive it gives 281 ms against the
// 297 ms measured. The tables' frame count is the longest of their phase bytes'
// low six bits.
type TimeModel struct {
	Inner  SPI
	W      *Wire
	Hz     uint32
	SPI    time.Duration // SPI time so far
	Sets   []uint32      // every SetBaudRate
	Bytes  int           // bytes sent, commands included
	Frames int           // the longest phase of the tables sent
	Stuck  bool          // BUSY never pulls low on a refresh
	cmd    byte
	tables [5][]byte
}

// The model's constants: microseconds a frame and milliseconds fixed.
const (
	FrameUs = 19800
	FixedMs = 43
)

// SetBaudRate records a clock change (the bus method a device calls).
func (m *TimeModel) SetBaudRate(hz uint32) error {
	m.Hz = hz
	m.Sets = append(m.Sets, hz)
	return nil
}

// Tx times the bytes, records the tables and sets BUSY for a refresh.
func (m *TimeModel) Tx(p, r []byte) error {
	m.Bytes += len(p)
	m.SPI += time.Duration(int64(len(p)) * 8 * int64(time.Second) / int64(m.Hz))
	if !m.W.DC {
		for _, c := range p {
			m.cmd = c
			if c == 0x12 {
				m.W.LowAfter[0x12] = m.RefreshMs()
				if m.Stuck {
					m.W.LowAfter[0x12] = 0
				}
			}
		}
	} else if m.cmd >= 0x20 && m.cmd <= 0x24 {
		m.tables[m.cmd-0x20] = append(m.tables[m.cmd-0x20][:0], p...)
	}
	return m.Inner.Tx(p, r)
}

// RefreshMs is the modelled BUSY-low time of a refresh with the tables sent.
func (m *TimeModel) RefreshMs() int {
	frames := 0
	for _, t := range m.tables {
		if len(t) > 1 {
			frames = max(frames, int(t[1]&0x3F))
		}
	}
	m.Frames = frames
	return FixedMs + (frames*FrameUs+500)/1000
}
