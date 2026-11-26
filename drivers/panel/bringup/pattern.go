package bringup

import "github.com/itohio/EasyRobot/drivers/panel"

// HalfBlackRow fills one row of the test frame: the left 200 columns black,
// the right 200 white. Every row is the same, so y is unused.
func HalfBlackRow(_ int, dst []byte) {
	half := panel.RowBytes / 2
	for i := range dst[:half] {
		dst[i] = 0x00
	}
	for i := range dst[half:] {
		dst[half+i] = 0xFF
	}
}
