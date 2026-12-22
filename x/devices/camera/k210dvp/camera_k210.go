//go:build k210

package k210dvp

import (
	"device/kendryte"
	"machine"
	"time"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices/camera"
	"github.com/itohio/EasyRobot/x/devices/camera/sensor"
	"github.com/itohio/EasyRobot/x/devices/camera/sensor/ov2640"
)

// Pins are the K210 FPIOA pins of the camera's control signals. The eight
// data lines are the K210's dedicated DVP pins and need no mapping.
type Pins struct {
	SDA, SCL          machine.Pin // SCCB
	RST, PWDN, XCLK   machine.Pin // driven by the DVP
	VSYNC, HREF, PCLK machine.Pin // from the sensor
}

const (
	defaultXCLK = 24_000_000
	sccbHz      = 100_000
)

var clocks Clocks

// ClockInfo returns the clock rates of the last Identify/Open (K210 only).
func ClockInfo() Clocks { return clocks }

func (p Pins) route() {
	p.SDA.SetFPIOAFunction(machine.FUNC_SCCB_SDA)
	p.SCL.SetFPIOAFunction(machine.FUNC_SCCB_SCLK)
	p.RST.SetFPIOAFunction(machine.FUNC_CMOS_RST)
	p.PWDN.SetFPIOAFunction(machine.FUNC_CMOS_PWDN)
	p.XCLK.SetFPIOAFunction(machine.FUNC_CMOS_XCLK)
	p.VSYNC.SetFPIOAFunction(machine.FUNC_CMOS_VSYNC)
	p.HREF.SetFPIOAFunction(machine.FUNC_CMOS_HREF)
	p.PCLK.SetFPIOAFunction(machine.FUNC_CMOS_PCLK)
}

// powerUp routes the pins, starts the DVP, XCLK and SCCB, and power-cycles
// the sensor.
func powerUp(cfg camera.Config, pins Pins) {
	pins.route()
	xclk := cfg.XCLK
	if xclk == 0 {
		xclk = defaultXCLK
	}
	clocks.SCCB = dvpInit(sccbHz)
	clocks.XCLK = setXCLK(xclk)
	clocks.PLL0, clocks.ACLK, clocks.APB1 = pll0Hz(), aclkHz(), apb1Hz()
	sensorPowerCycle()
}

// Identify powers the sensor up and reads its id over SCCB, without
// configuring it.
func Identify(cfg camera.Config, pins Pins) (sensor.ID, error) {
	powerUp(cfg, pins)
	return sensor.Identify(sccbBus{})
}

// The K210 DVP path captures Y8, RGB565 and RGB888Planar (the DVP's AI
// output, the KPU's input layout) at widths that are multiples of 32, and
// OV2640 JPEG at any sensor size up to 1600×1200; other formats and
// sizes give ErrFormat. Buffers must be 8-byte aligned (ErrBufAlign).
var _ camera.Backend = (*Camera)(nil)

// JPEG capture: the sensor sends one 256-byte chunk per line (HREF timed by
// the sensor, ov2640 Options.JPEGSensorHREF) and the DVP stores up to 1023
// lines, so a JPEG frame can be at most JPEGBufSize bytes; Capture needs a
// buffer of that size. Lower the quality (ov2640 Sensor.SetQuality) if
// frames come back ErrIncomplete.
const (
	jpegChunk   = 256
	jpegLines   = dvpMaxLines
	JPEGBufSize = jpegChunk * jpegLines
)

// Camera is an opened K210 DVP camera.
type Camera struct {
	cfg    camera.Config
	id     sensor.ID
	dev    sensor.Sensor
	seq    uint32
	planes []byte // G and B planes for Y8 (the DVP's AI output writes three)

	outputs  uint32 // DVP_CFG output bits of the configured format, restored when a capture is armed again
	pending  bool   // a Start is waiting for its Wait
	pendData []byte // the pending capture's buffer, uncached alias
	pendN    int    // and its frame size
}

// Cached general SRAM (6 MiB at 0x8000_0000). It is also mapped uncached at
// 0x4000_0000; the DVP writes memory behind the D-cache, so the CPU reads
// frames through that alias.
const (
	sramStart      = 0x8000_0000
	sramEnd        = 0x8060_0000
	uncachedOffset = 0x4000_0000
)

// inSRAM reports whether b lies in cached general SRAM. A previous
// Frame.Data (already the uncached alias) does not, and must not be handed
// to the DVP.
func inSRAM(b []byte) bool {
	p := uintptr(unsafe.Pointer(unsafe.SliceData(b)))
	return p >= sramStart && p+uintptr(len(b)) <= sramEnd
}

// uncached returns b's uncached alias; b must satisfy inSRAM.
func uncached(b []byte) []byte {
	p := uintptr(unsafe.Pointer(unsafe.SliceData(b))) - uncachedOffset
	return unsafe.Slice((*byte)(unsafe.Pointer(p)), len(b))
}

func physAddr(b []byte) uint32 { return uint32(uintptr(unsafe.Pointer(unsafe.SliceData(b)))) }

// powerDown stops the sensor clock and powers the sensor down.
func powerDown() {
	kendryte.DVP.CMOS_CFG.SetBits(kendryte.DVP_CMOS_CFG_POWER_DOWN)
	kendryte.DVP.CMOS_CFG.ClearBits(kendryte.DVP_CMOS_CFG_CLK_ENABLE)
}

// Open powers the sensor up, identifies it, configures it for cfg and sets
// the DVP up for that frame size. Formats: Y8 (sensor YUV422, the DVP keeps
// Y), RGB565, RGB888Planar (sensor RGB565, the DVP's AI output) and JPEG.
func Open(cfg camera.Config, pins Pins) (*Camera, error) {
	if err := checkDVPFormat(cfg); err != nil {
		return nil, err
	}
	id, err := Identify(cfg, pins)
	if err != nil {
		powerDown()
		return nil, err
	}
	var s sensor.Sensor
	switch id.Model {
	case sensor.OV2640:
		s = &ov2640.Sensor{Bus: sccbBus{}, Opts: ov2640.Options{
			ClockDouble: true, ClockDiv: 3, YUVLowByteFirst: true,
			JPEGSensorHREF: true, LineNS: ov2640.LineNS(clocks.XCLK),
		}}
	default:
		powerDown()
		return nil, camera.ErrNoDevice
	}
	c := &Camera{id: id, dev: s}
	if err := c.Reconfigure(cfg); err != nil {
		powerDown()
		return nil, err
	}
	return c, nil
}

// Reconfigure switches an open camera to cfg (cfg.XCLK is ignored): the
// sensor is re-initialised and the DVP set up for the new format and size,
// without powering the sensor down. The sensor's JPEG quality survives; its
// auto exposure and gain restart from their defaults, so the first frames
// after a switch ramp (about 6 on the UnitV). If the sensor's Init fails,
// the sensor is half programmed, so the camera is marked unusable: Capture
// returns ErrFormat until a successful Reconfigure; the same, with
// ErrTimeout, if a conversion that the sensor stopped mid-frame does not
// finish. A capture started with Start is abandoned, and the DVP does not
// write its buffer afterwards.
func (c *Camera) Reconfigure(cfg camera.Config) error {
	if err := checkDVPFormat(cfg); err != nil {
		return err
	}
	// The conversion in flight is finished before the sensor is
	// re-initialised: the DVP's size is about to change under it.
	idle := c.abandon()
	if err := c.dev.Init(cfg.Mode); err != nil {
		c.cfg = camera.Config{} // Capture refuses it
		return err
	}
	if !idle && !settle(c.engine(), settleTimeout) {
		c.cfg = camera.Config{}
		return camera.ErrTimeout
	}
	c.cfg = cfg
	switch cfg.Format {
	case sensor.Y8:
		if n := 2 * int(cfg.W) * int(cfg.H); len(c.planes) < n {
			c.planes = make([]byte, n)
		}
		dvpConfigure(kendryte.DVP_DVP_CFG_FORMAT_Y, cfg.W, cfg.H, true, false)
	case sensor.RGB888Planar:
		dvpConfigure(kendryte.DVP_DVP_CFG_FORMAT_RGB, cfg.W, cfg.H, true, false)
	case sensor.JPEG: // the display output stores bytes as they come: lines of jpegChunk
		dvpConfigure(kendryte.DVP_DVP_CFG_FORMAT_RGB, jpegChunk/2, jpegLines, false, true)
	default:
		dvpConfigure(kendryte.DVP_DVP_CFG_FORMAT_RGB, cfg.W, cfg.H, false, true)
	}
	c.outputs = kendryte.DVP.DVP_CFG.Get() & dvpOutputs
	return nil
}

// Sensor returns the identified sensor.
func (c *Camera) Sensor() sensor.ID { return c.id }

// Device returns the sensor device (for sensor-specific settings).
func (c *Camera) Device() sensor.Sensor { return c.dev }

// SetControls sets exposure, gain and white balance, if the sensor device
// supports them.
func (c *Camera) SetControls(ctl sensor.Controls) error {
	d, ok := c.dev.(sensor.Controller)
	if !ok {
		return camera.ErrNoControls
	}
	return d.SetControls(ctl)
}

// ReadControls reads the sensor's current exposure, gain and white balance.
func (c *Camera) ReadControls() (sensor.Controls, error) {
	d, ok := c.dev.(sensor.Controller)
	if !ok {
		return sensor.Controls{}, camera.ErrNoControls
	}
	return d.ReadControls()
}

func captureOne() error { return dvpCaptureOne(time.Second) }

// Capture grabs the next whole frame into buf (FrameSize(cfg) bytes, or
// JPEGBufSize for JPEG; 8-byte aligned, in cached SRAM: not a previous
// Frame.Data, which is the uncached alias). Frame.Data is buf's uncached
// alias. RGB565 comes out as little-endian 16-bit pixels in raster order;
// JPEG from FF D8 to FF D9, or ErrIncomplete.
func (c *Camera) Capture(buf []byte) (camera.Frame, error) {
	if c.pending {
		return camera.Frame{}, camera.ErrBusy
	}
	if err := readyToArm(c.engine()); err != nil {
		return camera.Frame{}, err // an abandoned capture's conversion is still running
	}
	n, err := c.setBuffer(buf)
	if err != nil {
		return camera.Frame{}, err
	}
	data := uncached(buf[:n])
	if c.cfg.Format == sensor.JPEG {
		// Cleared and read through the uncached alias, so no dirty cache
		// line is written back over the frame later.
		m, err := captureJPEG(data, captureOne)
		if err != nil {
			return camera.Frame{}, err
		}
		data = data[:m]
	} else if err := captureOne(); err != nil {
		return camera.Frame{}, err
	}
	return c.frame(data, n), nil
}

// setBuffer checks buf for the configured format and points the DVP at it;
// it returns the frame size.
func (c *Camera) setBuffer(buf []byte) (int, error) {
	if err := checkDVPFormat(c.cfg); err != nil {
		return 0, err // after a failed Reconfigure
	}
	n := camera.FrameSize(c.cfg)
	if c.cfg.Format == sensor.JPEG {
		n = JPEGBufSize
	}
	if len(buf) < n {
		return 0, camera.ErrBufSize
	}
	buf = buf[:n]
	if physAddr(buf)&7 != 0 || !inSRAM(buf) {
		return 0, camera.ErrBufAlign
	}
	switch c.cfg.Format {
	case sensor.Y8:
		kendryte.DVP.R_ADDR.Set(physAddr(buf))
		kendryte.DVP.G_ADDR.Set(physAddr(c.planes[:n]))
		kendryte.DVP.B_ADDR.Set(physAddr(c.planes[n : 2*n]))
	case sensor.RGB888Planar:
		p := n / 3
		kendryte.DVP.R_ADDR.Set(physAddr(buf[:p]))
		kendryte.DVP.G_ADDR.Set(physAddr(buf[p : 2*p]))
		kendryte.DVP.B_ADDR.Set(physAddr(buf[2*p:]))
	default:
		kendryte.DVP.RGB_ADDR.Set(physAddr(buf))
	}
	return n, nil
}

// frame finishes a captured frame in data (the uncached alias of its n-byte
// buffer) and numbers it.
func (c *Camera) frame(data []byte, n int) camera.Frame {
	if c.cfg.Format == sensor.RGB565 {
		// The DVP display output stores each pixel pair with the two 16-bit
		// pixels swapped within the 32-bit word (observed on the UnitV).
		words := unsafe.Slice((*uint32)(unsafe.Pointer(unsafe.SliceData(data))), n/4)
		for i, w := range words {
			words[i] = w>>16 | w<<16
		}
	}
	c.seq++
	return camera.Frame{Width: c.cfg.W, Height: c.cfg.H, Format: c.cfg.Format, Seq: c.seq, Data: data}
}

// Close stops the sensor clock and powers the sensor down.
func (c *Camera) Close() error {
	c.abandon()
	powerDown()
	return nil
}
