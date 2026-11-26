package uc8179

import "errors"

// Mode picks the drive tables of a fast update: how many controller frames
// the clearing drive (a black pixel going white, BW) and the black drive (a
// white pixel going black, WB) run. Fewer frames are faster and leave a
// fainter trace; the zero value is the path the demo has always used. The
// cost beside each is the model of PANEL-GRAY-2 (43 ms fixed plus 19.8 ms a
// frame of BUSY low, measured by us over 3 to 9 frames, 10 MHz bus, a small
// window): a model, not a measurement. Today's 12-frame clearing drive was
// measured at 297 ms against the model's 281 ms.
type Mode uint8

const (
	// ModeDefault: 12-frame clearing, 3-frame black (the e99beb3e step
	// tables). 297 ms measured; the cleanest trace.
	ModeDefault Mode = iota
	// ModeFast3: 3 frames each way. About 102 ms, 9.7 updates a second.
	ModeFast3
	// ModeFast2: 2 frames each way. About 83 ms, 12 updates a second.
	ModeFast2
	// ModeFast1: 1 frame each way. About 63 ms, 16 updates a second; the
	// faintest drive, so the most ghosting. Not tried on the glass.
	ModeFast1
)

// modeCount is how many modes there are.
const modeCount = ModeFast1 + 1

// frames is the clearing and black drive lengths of m.
func (m Mode) frames() (clear, black byte) {
	switch m {
	case ModeFast3:
		return 3, 3
	case ModeFast2:
		return 2, 2
	case ModeFast1:
		return 1, 1
	}
	return pathClearFrames, pathStepFrames
}

// fill writes the five tables of m, 0x20–0x24 (VCOM, WW, BW, WB, BB), into t:
// VCOM, WW and BB run the shorter of the two drives (the black drive's length
// for the default, as ever), BW is the clearing drive (bit 7), WB the black
// drive (bit 6); each is one group of six, `01 phase 00 00 00 01`: header 0x01, one phase of
// the level and frames in bits 7–6 and 5–0, repeat 1, the rest of its 42 bytes
// zero.
// The default is pathDUTables byte for byte. It writes into the caller's buffer
// instead of returning the 210 bytes: the returned array was inlined into the
// demo's update closure and cost 3.5 KB of flash.
func (m Mode) fill(t *[5][42]byte) {
	if m == ModeDefault {
		*t = pathDUTables
		return
	}
	clear, black := m.frames()
	hold := min(clear, black)
	*t = [5][42]byte{}
	for i, phase := range [5]byte{hold, hold, 0x80 | clear, 0x40 | black, hold} {
		t[i][0], t[i][1], t[i][5] = 0x01, phase, 0x01
	}
}

// ErrMode means the mode is not one of the constants.
var ErrMode = errors.New("panel: unknown mode")

// Config is what a FastUpdater is set up with, in the shape of TinyGo's
// drivers (waveshare-epd/epd2in9v2): the mode is a field. The zero Config is
// ModeDefault at the 4 MHz default clock, the path the demo has always used.
type Config struct {
	Mode  Mode
	SPIHz uint32 // 0 is SPIHzDefault; above SPIHzMax is ErrSPIClock
}

// Config is what the updater was last configured with.
func (u *FastUpdater) Config() Config { return u.cfg }

// Configure puts the updater and the driver in cfg: the mode for the next
// updates and the SPI clock of d's bus. A cfg that is refused (an unknown
// mode, a clock the bus cannot take) changes nothing. It sends nothing to the
// controller, so the supplies stay on and no update is lost.
func (u *FastUpdater) Configure(d *SSD1683, cfg Config) error {
	if cfg.Mode >= modeCount {
		return ErrMode
	}
	if err := d.SetSPIHz(cfg.SPIHz); err != nil {
		return err
	}
	u.cfg = cfg
	return nil
}

// SetMode changes the mode by re-running Configure with the stored Config, so
// there is one path that sets the updater up.
func (u *FastUpdater) SetMode(d *SSD1683, m Mode) error {
	cfg := u.cfg
	cfg.Mode = m
	return u.Configure(d, cfg)
}
