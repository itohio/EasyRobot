package uc8179

import "errors"

// The device's own API: what the demo and a board image call, in the shape of
// TinyGo's display drivers (Size, Configure with a Config, the mode a field of
// it) where the frame model fits. There is no SetPixel and no Display of a
// buffer: a frame here is two row callbacks, old and new, filled a row at a
// time, because the device holds no framebuffer.
//
// The update methods need Device.Boot (the panel's power-up) and Device.Fast
// (the fast-update state), which the caller sets. They call the FastUpdater of
// the same names with them; FastUpdater stays exported, for the code that keeps
// its own.
//
// The modes are the Mode constants: ModeDefault, the vendor's DU drive cut to
// 12 frames clearing and 3 black, and ModeFast3, ModeFast2 and ModeFast1, the
// same drive in 3, 2 and 1 frames. The vendor's full update is Boot.FullFrame
// and the four-grey refresh is GreyRefresh.

// ErrNoUpdater means an update method was called on a Device whose Boot or Fast
// is nil.
var ErrNoUpdater = errors.New("uc8179: Device.Boot and Device.Fast are not set")

// Size is the glass: 400 by 300 pixels.
func (d *Device) Size() (x, y int16) { return Width, Height }

// Config is what the device was last configured with.
func (d *Device) Config() Config {
	if d.Fast == nil {
		return Config{}
	}
	return d.Fast.Config()
}

// Configure sets the mode for the next updates and the SPI clock of the bus
// (see FastUpdater.Configure); it sends nothing to the controller.
func (d *Device) Configure(cfg Config) error {
	if d.Fast == nil {
		return ErrNoUpdater
	}
	return d.Fast.Configure(d, cfg)
}

// SetMode changes the mode by re-running Configure with the stored Config.
func (d *Device) SetMode(m Mode) error {
	if d.Fast == nil {
		return ErrNoUpdater
	}
	return d.Fast.SetMode(d, m)
}

// Update is FastUpdater.Update: one whole-window fast update from the frame on
// the glass (old) to the next (new), in the current mode.
func (d *Device) Update(old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
	if d.Boot == nil || d.Fast == nil {
		return 0, ErrNoUpdater
	}
	return d.Fast.Update(*d.Boot, d, old, new)
}

// UpdateUI is FastUpdater.UpdateUI: Update with the interface's longer black
// drive.
func (d *Device) UpdateUI(old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
	if d.Boot == nil || d.Fast == nil {
		return 0, ErrNoUpdater
	}
	return d.Fast.UpdateUI(*d.Boot, d, old, new)
}

// UpdateChanged is FastUpdater.UpdateChanged: an update that writes only the
// window the two frames differ in.
func (d *Device) UpdateChanged(old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
	if d.Boot == nil || d.Fast == nil {
		return 0, ErrNoUpdater
	}
	return d.Fast.UpdateChanged(*d.Boot, d, old, new)
}

// GreyRefresh is FastUpdater.GreyRefresh: the four-grey refresh as the function
// a Show takes. A Device without Boot or Fast gets a function that returns
// ErrNoUpdater.
func (d *Device) GreyRefresh() func(tables *[5][42]byte, planeOld, planeNew func(y int, dst []byte)) error {
	if d.Boot == nil || d.Fast == nil {
		return func(*[5][42]byte, func(int, []byte), func(int, []byte)) error { return ErrNoUpdater }
	}
	return d.Fast.GreyRefresh(*d.Boot, d)
}

// ResetUpdates is FastUpdater.Reset: say that the controller is no longer
// powered and set up, after anything that cut the panel's power (a full refresh
// included); the next update powers up.
func (d *Device) ResetUpdates() {
	if d.Fast != nil {
		d.Fast.Reset()
	}
}
