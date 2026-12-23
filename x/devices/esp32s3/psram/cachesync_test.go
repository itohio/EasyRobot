package psram_test

import (
	"github.com/itohio/EasyRobot/x/devices/camera/esp32s3cam"
	"github.com/itohio/EasyRobot/x/devices/esp32s3/psram"
)

// *Device is its own CacheSync: the camera takes it with no adapter.
var _ esp32s3cam.CacheSync = (*psram.Device)(nil)
