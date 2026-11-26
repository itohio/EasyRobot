package panel

import "github.com/itohio/EasyRobot/x/devices/epd/uc8179"

// The CrowPanel's e-paper driver lives in package uc8179
// (x/devices/epd/uc8179), where the controller is Device, not SSD1683. These
// three names are the ones the abu plugin's board image imports; they are the
// same types, not copies. Everything else that was here has moved to its users
// (uc8179.X), and the plugin's next repin retires these too.
type (
	SSD1683     = uc8179.Device
	Boot        = uc8179.Boot
	FastUpdater = uc8179.FastUpdater
)
