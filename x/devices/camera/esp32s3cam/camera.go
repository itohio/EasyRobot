package esp32s3cam

import (
	"runtime"
	"time"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/camera"
	"github.com/itohio/EasyRobot/x/devices/camera/sensor"
	"github.com/itohio/EasyRobot/x/devices/camera/sensor/ov3660"
	"github.com/itohio/EasyRobot/x/devices/esp32s3/gdma"
)

// RXChannel is the GDMA receive channel the camera is handed: what it needs of one, and nothing else. gdma.RX implements it; a test uses a fake.
// The camera attaches it once at Open, arms it once per frame, polls Status, and detaches it at Close. It never claims or releases the channel:
// that is the program's, through gdma.Chip.
type RXChannel interface {
	Attach(p gdma.Peripheral)
	Start(d []gdma.Desc, m gdma.Mem) error
	Status() gdma.Status
	EOFDesc() uint32
	Stop()
	Detach()
}

// SensorDriver is one row of the table Open picks the sensor driver from: the driver for sensors that identify as Model. A new sensor is a new
// row (Deps.Sensors), not an edit of Open.
type SensorDriver struct {
	Model sensor.Model
	// Supported reports whether the driver can do the mode; a mode it cannot do gives the shared camera.ErrFormat.
	Supported func(sensor.Mode) bool
	// New makes the driver on the sensor bus, for a sensor clock of xclkHz.
	New func(bus sensor.Bus, xclkHz uint32) sensor.Sensor
	// PowerDown puts the sensor into its low-power state through the bus, at Close and when Open fails after the sensor was identified; nil: none.
	PowerDown func(bus sensor.Bus, id sensor.ID)
}

// defaultSensors is the table when Deps.Sensors is empty: the OV3660, the only sensor brought up on a board here (the OV2640 driver exists in
// x/devices/camera/sensor/ov2640 and is added by a row when there is a board to bring it up on).
var defaultSensors = [...]SensorDriver{{
	Model:     sensor.OV3660,
	Supported: ov3660.Supported,
	New: func(bus sensor.Bus, xclkHz uint32) sensor.Sensor {
		return &ov3660.Sensor{Bus: bus, Opts: ov3660.Options{XCLKHz: xclkHz}}
	},
	PowerDown: ov3660PowerDown,
}}

const (
	// ov3660SystemCtrl0 is the OmniVision SYSTEM_CTROL0 register (0x3008) and ov3660SoftwarePowerDown the value that puts an OV3660 (or OV5640) into software
	// power-down: bit 6, with bit 1 kept at its reset value.
	ov3660SystemCtrl0       = 0x3008
	ov3660SoftwarePowerDown = 0x42
)

// ov3660PowerDown puts the sensor at id into software power-down.
func ov3660PowerDown(bus sensor.Bus, id sensor.ID) {
	bus.WriteReg16(id.Addr, ov3660SystemCtrl0, ov3660SoftwarePowerDown)
}

// Deps are what the program hands the camera. The camera claims nothing and configures no other device.
type Deps struct {
	// RX is the GDMA receive channel: the program claims it from gdma.Chip and passes gdma.Chip.RX(channel). Required by Open (Identify needs none).
	RX RXChannel
	// Mem is the cache maintenance for buffers in PSRAM (x/devices/esp32s3/psram.Device implements it). nil: internal SRAM buffers only.
	Mem CacheSync
	// Sensors is the table of sensor drivers; empty means the OV3660 alone.
	Sensors []SensorDriver
}

// hardware is the camera's own side of the chip: LCD_CAM, the pins, XCLK, the sensor bus and the memory map. The esp32s3 build implements it
// (lcdcam in lcdcam_esp32s3.go); a test fakes it, which is what makes the whole of Open and Capture run on a host. It is unexported: only this
// package's two implementations exist.
type hardware interface {
	powerUp(cfg camera.Config) error // XCLK and SCCB
	sccb() sensor.Bus
	powerDown()   // stop XCLK
	setup() error // route the pins, configure LCD_CAM
	probe() bool  // watch VSYNC for its level and a streaming sensor; false: no pulse
	waitFrameStart(deadline time.Time) bool
	prepare() // LCD_CAM: reset, record length
	start()   // LCD_CAM: start receiving
	stop()    // LCD_CAM: stop
	dmaCapable(b []byte) bool
}

// state is what a Camera is doing: idle (not open: Identify and Open allowed) or open (Capture, SetControls and Close allowed).
type state uint8

const (
	idle state = iota
	open
)

// Camera is an ESP32-S3 camera. Make one with New (esp32s3 only); it touches nothing until Identify or Open. The program owns the GDMA channel and
// the PSRAM it was given. A Camera is not safe for concurrent use.
//
// The ESP32-S3 backend captures Y8, YUV422, RGB565 and JPEG through LCD_CAM and one GDMA channel, in sizes the sensor driver accepts (OV3660: see
// ov3660.Sensor.Init). Buffers must be 4-byte aligned and in DMA-capable internal SRAM, or, with Deps.Mem, 32-byte aligned in PSRAM (ErrBufAlign
// otherwise). Capture waits for a VSYNC, so it takes about two frame periods.
type Camera struct {
	hw        hardware
	rx        RXChannel
	mem       CacheSync
	sensors   []SensorDriver
	state     state
	cfg       camera.Config
	id        sensor.ID
	drv       sensor.Sensor
	dmaStatus uint32        // GDMA IN_INT_RAW of the last capture
	timeout   time.Duration // per Capture: captureTimeout of the last SetControls
	seq       uint32
	descs     [maxNodes]gdma.Desc // in the Camera allocation: internal SRAM, word aligned
}

var _ camera.Backend = (*Camera)(nil)

func newCamera(hw hardware, d Deps) *Camera {
	c := &Camera{hw: hw, rx: d.RX, mem: d.Mem, sensors: d.Sensors, timeout: captureTimeout(sensor.Controls{AutoExposure: true})}
	if len(c.sensors) == 0 {
		c.sensors = defaultSensors[:]
	}
	return c
}

// needIdle and needOpen refuse a call in the wrong state, before it touches anything.
func (c *Camera) needIdle() error {
	if c.state != idle {
		return devices.ErrInvalidState
	}
	return nil
}

func (c *Camera) needOpen() error {
	if c.state != open {
		return devices.ErrInvalidState
	}
	return nil
}

// Identify starts XCLK and SCCB and reads the sensor id, without configuring the sensor. It needs the camera idle (before Open, or after Close):
// while the camera is open it would restart XCLK and reconfigure the I2C bus the camera is using, so it returns devices.ErrInvalidState then.
func (c *Camera) Identify(cfg camera.Config) (sensor.ID, error) {
	if err := c.needIdle(); err != nil {
		return sensor.ID{}, err
	}
	if err := c.hw.powerUp(cfg); err != nil {
		return sensor.ID{}, err
	}
	return sensor.Identify(c.hw.sccb())
}

// Open starts the sensor clock, identifies the sensor, picks its driver from the table, configures it for cfg, sets LCD_CAM up and attaches the
// GDMA channel. The camera must be idle (devices.ErrInvalidState otherwise) and have Deps.RX (devices.ErrInvalidValue). A sensor with no row in
// the table is camera.ErrNoDevice; a mode its driver cannot do is camera.ErrFormat. On any failure the sensor is powered down and the channel
// detached, and the camera is idle again.
func (c *Camera) Open(cfg camera.Config) error {
	if err := c.needIdle(); err != nil {
		return err
	}
	if c.rx == nil {
		return devices.ErrInvalidValue
	}
	switch cfg.Format {
	case sensor.Y8, sensor.YUV422, sensor.RGB565, sensor.JPEG:
	default:
		return camera.ErrFormat
	}
	if cfg.Format != sensor.JPEG && camera.FrameSize(cfg) > maxNodes*nodeBytes {
		return camera.ErrFormat
	}
	c.cfg, c.id, c.drv = cfg, sensor.ID{}, nil
	c.timeout = captureTimeout(sensor.Controls{AutoExposure: true})
	attached := false
	fail := func(err error) error {
		c.drv = nil
		if attached {
			c.rx.Detach()
		}
		c.powerDownSensor()
		return err
	}
	if err := c.hw.powerUp(cfg); err != nil {
		return fail(err)
	}
	id, err := sensor.Identify(c.hw.sccb())
	if err != nil {
		return fail(err)
	}
	c.id = id
	row := c.driverFor(id.Model)
	if row == nil {
		return fail(camera.ErrNoDevice)
	}
	if !row.Supported(cfg.Mode) { // the shared camera.ErrFormat, not the driver's own error
		return fail(camera.ErrFormat)
	}
	c.drv = row.New(c.hw.sccb(), xclkHz(cfg))
	if err := c.drv.Init(cfg.Mode); err != nil {
		return fail(err)
	}
	if err := c.hw.setup(); err != nil {
		return fail(err)
	}
	c.rx.Attach(gdma.PeriphLCDCAM)
	attached = true
	if !c.hw.probe() {
		return fail(camera.ErrTimeout)
	}
	c.state = open
	return nil
}

// powerDownSensor puts the sensor to sleep through its row, if the sensor was identified and its row has a way, then stops XCLK.
func (c *Camera) powerDownSensor() {
	if row := c.driverFor(c.id.Model); row != nil && row.PowerDown != nil {
		row.PowerDown(c.hw.sccb(), c.id)
	}
	c.hw.powerDown()
}

// driverFor is the table row for a sensor model, or nil.
func (c *Camera) driverFor(m sensor.Model) *SensorDriver {
	for i := range c.sensors {
		if c.sensors[i].Model == m {
			return &c.sensors[i]
		}
	}
	return nil
}

// Sensor returns the identified sensor.
func (c *Camera) Sensor() sensor.ID { return c.id }

// Device returns the sensor device (for sensor-specific settings, e.g. (*ov3660.Sensor).SetQuality) while the camera is open, else nil: after Close or a
// failed Open the sensor is powered down on a stopped bus, and a driver kept from before would write to it.
func (c *Camera) Device() sensor.Sensor {
	if c.state != open {
		return nil
	}
	return c.drv
}

// SetControls sets exposure, gain and white balance, if the sensor driver supports them. A manual exposure also lengthens Capture's wait for a
// frame (2 s plus three exposures). It is not atomic (the sensor driver's note): on an error part of the controls may have been written, and the
// capture timeout is left as it was.
func (c *Camera) SetControls(ctl sensor.Controls) error {
	if err := c.needOpen(); err != nil {
		return err
	}
	d, ok := c.drv.(sensor.Controller)
	if !ok {
		return camera.ErrNoControls
	}
	if err := d.SetControls(ctl); err != nil {
		return err
	}
	c.timeout = captureTimeout(ctl)
	return nil
}

// ReadControls reads the sensor's current exposure, gain and white balance.
func (c *Camera) ReadControls() (sensor.Controls, error) {
	if err := c.needOpen(); err != nil {
		return sensor.Controls{}, err
	}
	d, ok := c.drv.(sensor.Controller)
	if !ok {
		return sensor.Controls{}, camera.ErrNoControls
	}
	return d.ReadControls()
}

// Capture grabs the next whole frame into buf.
//   - Raw formats: buf needs FrameSize(cfg) bytes (PSRAM: rounded up to 32
//     within cap(buf)); RGB565 is swapped to little-endian in place (the
//     OV3660 sends it big-endian).
//   - JPEG: up to MaxJPEG bytes of buf are used; Frame.Data runs from FF D8
//     to FF D9 (a complete JPEG counts even when the sensor's padding after
//     the EOI overran the buffer). A JPEG larger than the buffer gives
//     ErrBufSize; a JPEG frame cut short (data arrived, but without its
//     FF D8 or FF D9 marker) gives ErrIncomplete.
//
// Capture blocks: it waits for the VSYNC pulse (yielding to other goroutines between polls, runtime.Gosched, until the pulse begins; tight from its
// start to its end, where arming latency matters) and then for the frame end (yielding between polls of the DMA status), for about two frame
// periods, or up to the timeout when no frame comes. It needs the
// camera open (devices.ErrInvalidState otherwise) and allocates nothing.
//
// buf must be 4-byte aligned in DMA-capable internal SRAM, or 32-byte aligned in memory Deps.Mem manages (PSRAM); otherwise ErrBufAlign. Nothing
// received in time (2 s; more after a long manual exposure, see SetControls), or a raw frame that does not end with exactly FrameSize(cfg) bytes,
// gives ErrTimeout; a GDMA FIFO overflow or underflow gives ErrOverflow (raw status: DMAStatus).
//
// buf belongs to the capture until Capture returns: nothing else (another goroutine, another DMA user) may read or write it meanwhile, or a PSRAM
// line it pulls into the D-cache would hide what the GDMA writes behind it. Frame.Data aliases buf and stays valid until the next Capture into it.
func (c *Camera) Capture(buf []byte) (camera.Frame, error) {
	if err := c.needOpen(); err != nil {
		return camera.Frame{}, err
	}
	c.dmaStatus = 0 // a Capture that returns before the DMA leaves 0, not the previous status
	jpeg := c.cfg.Format == sensor.JPEG
	n := camera.FrameSize(c.cfg)
	if jpeg {
		n = min(len(buf), MaxJPEG) &^ 3
		if n < nodeBytes {
			return camera.Frame{}, camera.ErrBufSize
		}
	} else if len(buf) < n {
		return camera.Frame{}, camera.ErrBufSize
	}
	p := uintptr(unsafe.Pointer(unsafe.SliceData(buf)))
	mem, cache := gdma.MemInternal, CacheSync(nil)
	switch {
	case p&3 != 0:
		return camera.Frame{}, camera.ErrBufAlign
	case c.hw.dmaCapable(buf[:n]):
	case c.mem == nil || p&(cacheLine-1) != 0:
		return camera.Frame{}, camera.ErrBufAlign
	default:
		// PSRAM: the chain covers whole cache lines (extLen).
		n = extLen(jpeg, n)
		if cap(buf) < n {
			return camera.Frame{}, camera.ErrBufAlign
		}
		mem, cache = gdma.MemExternal, c.mem
	}
	frameLen := camera.FrameSize(c.cfg)
	buf = buf[:n]
	if cache != nil && cache.WritebackInvalidate(buf[:n:n]) != nil {
		return camera.Frame{}, camera.ErrBufAlign
	}
	used, err := gdma.BuildChain(c.descs[:], buf, n, nodeBytes)
	if err != nil {
		return camera.Frame{}, err // unreachable: n is within maxNodes*nodeBytes and a multiple of 4
	}
	got, st, derr := c.capture(used, mem, time.Now().Add(c.timeout))
	c.dmaStatus = uint32(st)
	if cache != nil {
		m := (got + cacheLine - 1) &^ (cacheLine - 1)
		if err := cache.Invalidate(buf[:m:m]); err != nil {
			return camera.Frame{}, err // unreachable today: the same range passed WritebackInvalidate
		}
	}
	if derr != nil {
		return camera.Frame{}, derr
	}
	ended, err := dmaOutcome(st)
	if err != nil {
		return camera.Frame{}, err
	}
	data, err := frameResult(jpeg, buf, got, frameLen, ended)
	if err != nil {
		return camera.Frame{}, err
	}
	if c.cfg.Format == sensor.RGB565 {
		swap16(data)
	}
	c.seq++
	return camera.Frame{Width: c.cfg.W, Height: c.cfg.H, Format: c.cfg.Format, Seq: c.seq, Data: data}, nil
}

// capture runs one frame: it waits for a frame start, arms the channel and LCD_CAM, waits for the channel's status to end the frame or the
// deadline, stops both, and returns the bytes received and the final status (nothing, and 0, when no frame start came in time).
func (c *Camera) capture(used int, mem gdma.Mem, deadline time.Time) (int, gdma.Status, error) {
	if !c.hw.waitFrameStart(deadline) {
		return 0, 0, nil
	}
	c.hw.prepare()
	if err := c.rx.Start(c.descs[:used], mem); err != nil {
		return 0, 0, err
	}
	c.hw.start()
	waitDMA(c.rx, runtime.Gosched, time.Now, deadline)
	c.hw.stop()
	c.rx.Stop()
	st := c.rx.Status() // final status, incl. a fault after the EOF
	eof := uint32(0)
	if st.EOF() {
		eof = c.rx.EOFDesc()
	}
	return gdma.Received(c.descs[:], used, eof), st, nil
}

// DMAStatus is the GDMA RX status (IN_INT_RAW) the last Capture ended with, for diagnosis; 0 if that Capture returned before starting the DMA
// (ErrBufSize, ErrBufAlign) or saw no VSYNC before its deadline (ErrTimeout, nothing received): bit 0 IN_DONE, 1 SUC_EOF, 3 DSCR_ERR, 4
// DSCR_EMPTY, 5 FIFO watermark, 6/8 INFIFO_OVF_L1/L3, 7/9 INFIFO_UDF_L1/L3. Any of bits 6-9 makes Capture return ErrOverflow.
func (c *Camera) DMAStatus() uint32 { return c.dmaStatus }

// Close stops LCD_CAM and the GDMA channel, detaches the channel, powers the sensor down and stops XCLK. The camera is idle afterwards: Capture is
// refused, Identify and Open work again. The channel stays the program's to release. Closing a camera that is not open does nothing.
func (c *Camera) Close() error {
	if c.state != open {
		return nil
	}
	c.state = idle
	c.drv = nil
	c.hw.stop()
	c.rx.Stop()
	c.rx.Detach()
	c.powerDownSensor()
	return nil
}
