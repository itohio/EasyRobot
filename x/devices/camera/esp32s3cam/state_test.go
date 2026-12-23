package esp32s3cam

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// After Close the sensor is powered down and XCLK stopped; a Capture would arm LCD_CAM and wait out its whole timeout for a frame that cannot come.
func TestACameraAfterCloseIsRefused(t *testing.T) {
	if err := checkOpen(false); err != nil {
		t.Fatalf("an open camera: %v, want nil", err)
	}
	if err := checkOpen(true); !errors.Is(err, devices.ErrInvalidState) {
		t.Fatalf("a closed camera: %v, want ErrInvalidState", err)
	}
}

// Identify restarts XCLK and reconfigures the I2C bus, which an open Camera is using, and shares one package-level bus: it is for before Open.
func TestIdentifyIsRefusedWhileACameraIsOpen(t *testing.T) {
	if err := checkIdentify(false); err != nil {
		t.Fatalf("no camera open: %v, want nil", err)
	}
	if err := checkIdentify(true); !errors.Is(err, devices.ErrInvalidState) {
		t.Fatalf("a camera open: %v, want ErrInvalidState", err)
	}
}
