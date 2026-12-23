package camera

import (
	"testing"

	newcamera "github.com/itohio/EasyRobot/x/devices/camera"
)

// The old path's error names are the same values as the new package's, so errors.Is works across the two paths (forward.go).
func TestForwardedErrorsAreTheNewPackagesValues(t *testing.T) {
	for _, c := range []struct {
		name     string
		old, now error
	}{
		{"ErrTimeout", ErrTimeout, newcamera.ErrTimeout},
		{"ErrBufSize", ErrBufSize, newcamera.ErrBufSize},
		{"ErrBufAlign", ErrBufAlign, newcamera.ErrBufAlign},
		{"ErrFormat", ErrFormat, newcamera.ErrFormat},
		{"ErrNoDevice", ErrNoDevice, newcamera.ErrNoDevice},
		{"ErrNoControls", ErrNoControls, newcamera.ErrNoControls},
		{"ErrOverflow", ErrOverflow, newcamera.ErrOverflow},
		{"ErrIncomplete", ErrIncomplete, newcamera.ErrIncomplete},
	} {
		if c.old != c.now {
			t.Errorf("%s is not the new package's value", c.name)
		}
	}
}
