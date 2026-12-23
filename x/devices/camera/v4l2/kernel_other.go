//go:build !linux || tinygo

package v4l2

import (
	"context"
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
)

// Capture refuses: V4L2 exists on Linux only.
func Capture(_ context.Context, path string, _ Config, _ Sink) error {
	return fmt.Errorf("%w: V4L2 capture of %s needs Linux: %w", ErrUnavailable, path, devices.ErrNotSupported)
}
