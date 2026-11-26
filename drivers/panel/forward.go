package panel

import "github.com/itohio/EasyRobot/x/devices/epd/uc8179"

// The CrowPanel's e-paper driver now lives in package uc8179
// (x/devices/epd/uc8179), where the controller is Device, not SSD1683. These are
// the names this package has always had, kept for the code that imports them
// (the board images, the demo, the experiments) until it moves over; they are
// the same types and values, not copies.

type (
	SSD1683     = uc8179.Device
	OutPin      = uc8179.OutPin
	InPin       = uc8179.InPin
	SPI         = uc8179.SPI
	Setup       = uc8179.Setup
	Boot        = uc8179.Boot
	FastUpdater = uc8179.FastUpdater
	GreyTimes   = uc8179.GreyTimes
	Mode        = uc8179.Mode
	Config      = uc8179.Config
)

const (
	Width               = uc8179.Width
	Height              = uc8179.Height
	RowBytes            = uc8179.RowBytes
	CmdDataOld          = uc8179.CmdDataOld
	CmdDataNew          = uc8179.CmdDataNew
	CmdPowerOn          = uc8179.CmdPowerOn
	CmdRefresh          = uc8179.CmdRefresh
	CmdAutoSequence     = uc8179.CmdAutoSequence
	CheckA5             = uc8179.CheckA5
	CmdPartialWindow    = uc8179.CmdPartialWindow
	CmdPartialIn        = uc8179.CmdPartialIn
	CmdPartialOut       = uc8179.CmdPartialOut
	ResetTimeoutMs      = uc8179.ResetTimeoutMs
	RefreshTimeoutMs    = uc8179.RefreshTimeoutMs
	VCOMIntervalPartial = uc8179.VCOMIntervalPartial
	PathStepFrames      = uc8179.PathStepFrames
	PathClearFrames     = uc8179.PathClearFrames
	ModeDefault         = uc8179.ModeDefault
	ModeFast3           = uc8179.ModeFast3
	ModeFast2           = uc8179.ModeFast2
	ModeFast1           = uc8179.ModeFast1
	SPIHzDefault        = uc8179.SPIHzDefault
	SPIHzMax            = uc8179.SPIHzMax
)

var (
	ErrBusy          = uc8179.ErrBusy
	DefaultSetup     = uc8179.DefaultSetup
	ErrMode          = uc8179.ErrMode
	ErrSPIClock      = uc8179.ErrSPIClock
	ErrSPIClockFixed = uc8179.ErrSPIClockFixed
	AppendFull       = uc8179.AppendFull
	PathDUTables     = uc8179.PathDUTables
	WhiteRow         = uc8179.WhiteRow
	SetPTL           = uc8179.SetPTL
	FastPTL          = uc8179.FastPTL
	AppendUint       = uc8179.AppendUint
	AppendLevel      = uc8179.AppendLevel
	AppendMs         = uc8179.AppendMs
)
