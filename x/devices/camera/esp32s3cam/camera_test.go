package esp32s3cam

import (
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/camera"
	"github.com/itohio/EasyRobot/x/devices/camera/sensor"
	"github.com/itohio/EasyRobot/x/devices/esp32s3/gdma"
)

// rig is a camera over fakes that log every call into one list, so a test checks the order across the three devices.
type rig struct {
	log    []string
	quiet  bool // say records nothing: the allocation test must not count the fakes' own appends
	hw     *fakeHW
	rx     *fakeRX
	mem    *fakeMem
	sensor *fakeSensor
	cam    *Camera
}

type fakeHW struct {
	r       *rig
	dmaRAM  bool // dmaCapable's answer
	noVSYNC bool // probe finds no pulse
	noFrame bool // waitFrameStart times out
	bus     fakeBus
}

func (h *fakeHW) powerUp(camera.Config) error   { h.r.say("hw.powerUp"); return nil }
func (h *fakeHW) sccb() sensor.Bus              { return &h.bus }
func (h *fakeHW) powerDown()                    { h.r.say("hw.powerDown") }
func (h *fakeHW) setup() error                  { h.r.say("hw.setup"); return nil }
func (h *fakeHW) probe() bool                   { h.r.say("hw.probe"); return !h.noVSYNC }
func (h *fakeHW) waitFrameStart(time.Time) bool { h.r.say("hw.waitFrameStart"); return !h.noFrame }
func (h *fakeHW) prepare()                      { h.r.say("hw.prepare") }
func (h *fakeHW) start()                        { h.r.say("hw.start") }
func (h *fakeHW) stop()                         { h.r.say("hw.stop") }
func (h *fakeHW) dmaCapable([]byte) bool        { return h.dmaRAM }

// fakeBus answers the sensor id probe with the OV3660's id (or the id set in pid/ver).
type fakeBus struct{ pid, ver uint8 }

func (b *fakeBus) ReadReg8(dev, reg uint8) (uint8, error) { return 0, errors.New("no device") }
func (b *fakeBus) WriteReg8(dev, reg, val uint8) error    { return errors.New("no device") }
func (b *fakeBus) ReadReg16(dev uint8, reg uint16) (uint8, error) {
	if reg == 0x300A {
		return b.pid, nil
	}
	return b.ver, nil
}
func (b *fakeBus) WriteReg16(dev uint8, reg uint16, val uint8) error { return nil }

type fakeRX struct {
	r        *rig
	statuses []gdma.Status // what Status returns, one per call; the last repeats
	n        int
	eof      uint32
	deliver  int // bytes the fake DMA "receives" into the chain on Start (written as descriptor lengths)
	chain    []gdma.Desc
	mem      gdma.Mem
}

func (x *fakeRX) Attach(p gdma.Peripheral) {
	x.r.say("rx.attach")
	if p != gdma.PeriphLCDCAM {
		x.r.say("rx.attach WRONG PERIPHERAL")
	}
}
func (x *fakeRX) Start(d []gdma.Desc, m gdma.Mem) error {
	x.r.say("rx.start")
	x.chain, x.mem = d, m
	rem := x.deliver
	for i := range d {
		n := min(rem, nodeBytes)
		d[i].DW0 |= uint32(n) << 12
		rem -= n
		if rem == 0 {
			x.eof = uint32(uintptr(unsafe.Pointer(&d[i])))
			break
		}
	}
	return nil
}
func (x *fakeRX) Status() gdma.Status {
	s := x.statuses[min(x.n, len(x.statuses)-1)]
	x.n++
	return s
}
func (x *fakeRX) EOFDesc() uint32 { return x.eof }
func (x *fakeRX) Stop()           { x.r.say("rx.stop") }
func (x *fakeRX) Detach()         { x.r.say("rx.detach") }

type fakeMem struct {
	r       *rig
	wb, inv []int // lengths of the ranges passed
	wbErr   error
}

func (m *fakeMem) WritebackInvalidate(b []byte) error {
	m.r.say("mem.writeback")
	m.wb = append(m.wb, len(b))
	return m.wbErr
}
func (m *fakeMem) Invalidate(b []byte) error {
	m.r.say("mem.invalidate")
	m.inv = append(m.inv, len(b))
	return nil
}

type fakeSensor struct {
	r    *rig
	init []sensor.Mode
}

func (s *fakeSensor) Name() string { return "fake" }
func (s *fakeSensor) Init(m sensor.Mode) error {
	s.r.say("sensor.init")
	s.init = append(s.init, m)
	return nil
}

var jpegCfg = camera.Config{Mode: sensor.Mode{Resolution: sensor.Resolution{W: 2048, H: 1536}, Format: sensor.JPEG}}

func (r *rig) say(s string) {
	if !r.quiet {
		r.log = append(r.log, s)
	}
}

// newRig builds a camera whose sensor table has one row for the OV3660's id, giving the fake sensor.
func newRig() *rig {
	r := &rig{}
	r.hw = &fakeHW{r: r, dmaRAM: true, bus: fakeBus{pid: 0x36, ver: 0x60}}
	r.rx = &fakeRX{r: r, statuses: []gdma.Status{0, 1 << 1}, deliver: 11}
	r.mem = &fakeMem{r: r}
	r.sensor = &fakeSensor{r: r}
	table := []SensorDriver{{
		Model:     sensor.OV3660,
		Supported: func(m sensor.Mode) bool { return m.W <= 2048 },
		New:       func(sensor.Bus, uint32) sensor.Sensor { return r.sensor },
	}}
	r.cam = newCamera(r.hw, Deps{RX: r.rx, Mem: r.mem, Sensors: table})
	return r
}

func (r *rig) open(t *testing.T) {
	t.Helper()
	if err := r.cam.Open(jpegCfg); err != nil {
		t.Fatalf("Open: %v", err)
	}
	r.log = r.log[:0]
}

// jpegBuf is a buffer for a JPEG capture whose first bytes are what the DMA "received": a minimal complete JPEG, so frameResult accepts it.
func jpegBuf(n int) []byte {
	b := make([]byte, n)
	copy(b, []byte{0xFF, 0xD8, 0xFF, 0xDA, 0, 2, 1, 2, 3, 0xFF, 0xD9})
	return b
}

// aligned32 is an n-byte buffer whose address is a multiple of the cache line, with room after it (cap) for the rounding Capture does.
func aligned32(n int) []byte {
	b := make([]byte, n+2*cacheLine)
	off := (cacheLine - int(uintptr(unsafePtr(b))&(cacheLine-1))) & (cacheLine - 1)
	return b[off : off+n : off+n+cacheLine]
}

func eq(t *testing.T, got, want []string) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("calls:\n got %v\nwant %v", got, want)
	}
}

// The order of one capture into internal SRAM: wait for the frame start, prepare LCD_CAM, arm the channel with the chain, start LCD_CAM, poll the
// channel, stop LCD_CAM and then the channel, read the final status.
func TestCaptureCallOrderInternalRAM(t *testing.T) {
	r := newRig()
	r.open(t)
	buf := jpegBuf(2 * nodeBytes)
	fr, err := r.cam.Capture(buf)
	if err != nil {
		t.Fatalf("Capture: %v", err)
	}
	eq(t, r.log, []string{"hw.waitFrameStart", "hw.prepare", "rx.start", "hw.start", "hw.stop", "rx.stop"})
	if r.rx.mem != gdma.MemInternal || len(r.rx.chain) != 2 {
		t.Errorf("Start got mem %d and %d descriptors, want internal and 2", r.rx.mem, len(r.rx.chain))
	}
	if len(fr.Data) != 11 || fr.Seq != 1 {
		t.Errorf("frame: %d bytes, seq %d", len(fr.Data), fr.Seq)
	}
	if r.rx.n < 3 {
		t.Errorf("Status read %d times, want the wait loop's polls (2) and the final read", r.rx.n)
	}
}

// PSRAM: the cache lines are written back and invalidated before anything starts, and the received part (rounded up to a line) is invalidated after
// the DMA has stopped.
func TestCaptureCacheOrderPSRAM(t *testing.T) {
	r := newRig()
	r.hw.dmaRAM = false
	r.open(t)
	buf := aligned32(4*nodeBytes + 100)
	copy(buf, []byte{0xFF, 0xD8, 0xFF, 0xDA, 0, 2, 1, 2, 3, 0xFF, 0xD9})
	r.rx.statuses = []gdma.Status{1 << 1}
	if _, err := r.cam.Capture(buf); err != nil {
		t.Fatalf("Capture: %v", err)
	}
	eq(t, r.log, []string{"mem.writeback", "hw.waitFrameStart", "hw.prepare", "rx.start", "hw.start", "hw.stop", "rx.stop", "mem.invalidate"})
	if r.rx.mem != gdma.MemExternal {
		t.Errorf("Start got mem %d, want external", r.rx.mem)
	}
	if r.mem.wb[0]%32 != 0 || r.mem.inv[0]%32 != 0 {
		t.Errorf("write-back %d and invalidate %d bytes: want whole cache lines", r.mem.wb[0], r.mem.inv[0])
	}
}

// A capture that fails still invalidates, so the cache never holds stale lines of the buffer.
func TestCaptureInvalidatesAlsoWhenNoFrameCame(t *testing.T) {
	r := newRig()
	r.hw.dmaRAM = false
	r.open(t)
	buf := aligned32(4 * nodeBytes)
	r.hw.noFrame = true
	if _, err := r.cam.Capture(buf); !errors.Is(err, camera.ErrTimeout) {
		t.Fatalf("Capture: %v, want ErrTimeout", err)
	}
	if got := r.log[len(r.log)-1]; got != "mem.invalidate" {
		t.Errorf("last call %q, want mem.invalidate; calls %v", got, r.log)
	}
}

func TestCaptureRefusesAFailedWriteback(t *testing.T) {
	r := newRig()
	r.hw.dmaRAM = false
	r.open(t)
	buf := aligned32(4 * nodeBytes)
	r.mem.wbErr = errors.New("not managed")
	if _, err := r.cam.Capture(buf); !errors.Is(err, camera.ErrBufAlign) {
		t.Fatalf("failed write-back: %v, want ErrBufAlign", err)
	}
	for _, c := range r.log {
		if c == "rx.start" {
			t.Fatalf("the DMA started after a failed write-back: %v", r.log)
		}
	}
}

func TestCaptureRefusesPSRAMWithoutCacheSync(t *testing.T) {
	r := newRig()
	r.hw.dmaRAM = false
	cam := newCamera(r.hw, Deps{RX: r.rx, Sensors: r.cam.sensors}) // no Mem
	if err := cam.Open(jpegCfg); err != nil {
		t.Fatal(err)
	}
	buf := aligned32(4 * nodeBytes)
	if _, err := cam.Capture(buf); !errors.Is(err, camera.ErrBufAlign) {
		t.Fatalf("PSRAM buffer with no CacheSync: %v, want ErrBufAlign", err)
	}
}

func TestCaptureWrongStates(t *testing.T) {
	r := newRig()
	if _, err := r.cam.Capture(make([]byte, 8192)); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("Capture before Open: %v, want ErrInvalidState", err)
	}
	r.open(t)
	if err := r.cam.Open(jpegCfg); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("Open while open: %v, want ErrInvalidState", err)
	}
	if _, err := r.cam.Identify(jpegCfg); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("Identify while open: %v, want ErrInvalidState", err)
	}
	if len(r.log) != 0 {
		t.Errorf("a refused call touched the hardware: %v", r.log)
	}
	if err := r.cam.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := r.cam.Capture(make([]byte, 8192)); !errors.Is(err, devices.ErrInvalidState) {
		t.Errorf("Capture after Close: %v, want ErrInvalidState", err)
	}
}

// Close stops LCD_CAM and the channel, gives the channel back (Detach) and powers the sensor down; a second Close does nothing.
func TestCloseDetachesAndCanBeReopened(t *testing.T) {
	r := newRig()
	r.open(t)
	if err := r.cam.Close(); err != nil {
		t.Fatal(err)
	}
	eq(t, r.log, []string{"hw.stop", "rx.stop", "rx.detach", "hw.powerDown"})
	r.log = r.log[:0]
	if err := r.cam.Close(); err != nil || len(r.log) != 0 {
		t.Fatalf("second Close: %v, calls %v, want nothing", err, r.log)
	}
	if _, err := r.cam.Identify(jpegCfg); err != nil {
		t.Fatalf("Identify after Close: %v, want the camera idle again", err)
	}
	r.open(t)
	if _, err := r.cam.Capture(jpegBuf(2 * nodeBytes)); err != nil {
		t.Fatalf("Capture after reopening: %v", err)
	}
}

// Open: power, identify, driver from the table, init, hardware set-up, channel attach, VSYNC probe.
func TestOpenOrder(t *testing.T) {
	r := newRig()
	if err := r.cam.Open(jpegCfg); err != nil {
		t.Fatal(err)
	}
	eq(t, r.log, []string{"hw.powerUp", "sensor.init", "hw.setup", "rx.attach", "hw.probe"})
	if got := r.cam.Sensor().Model; got != sensor.OV3660 {
		t.Errorf("Sensor %v", got)
	}
}

func TestOpenFailuresPowerDownAndRelease(t *testing.T) {
	r := newRig()
	r.hw.noVSYNC = true
	if err := r.cam.Open(jpegCfg); !errors.Is(err, camera.ErrTimeout) {
		t.Fatalf("no VSYNC: %v, want ErrTimeout", err)
	}
	eq(t, r.log, []string{"hw.powerUp", "sensor.init", "hw.setup", "rx.attach", "hw.probe", "rx.detach", "hw.powerDown"})
	r.hw.noVSYNC = false
	r.log = r.log[:0]
	if err := r.cam.Open(jpegCfg); err != nil {
		t.Fatalf("Open after a failed Open: %v, want the camera idle again", err)
	}
}

func TestOpenNeedsAChannel(t *testing.T) {
	r := newRig()
	cam := newCamera(r.hw, Deps{Sensors: r.cam.sensors})
	if err := cam.Open(jpegCfg); !errors.Is(err, devices.ErrInvalidValue) {
		t.Fatalf("Open without Deps.RX: %v, want ErrInvalidValue", err)
	}
	if len(r.log) != 0 {
		t.Errorf("touched the hardware: %v", r.log)
	}
	if _, err := cam.Identify(jpegCfg); err != nil {
		t.Errorf("Identify needs no channel: %v", err)
	}
}

// The sensor table: an unknown model is ErrNoDevice, a mode the row's driver cannot do is ErrFormat, and a row added by the caller is opened.
func TestSensorTable(t *testing.T) {
	r := newRig()
	r.hw.bus = fakeBus{pid: 0x56, ver: 0x40} // an OV5640: no row
	if err := r.cam.Open(jpegCfg); !errors.Is(err, camera.ErrNoDevice) {
		t.Fatalf("model without a row: %v, want ErrNoDevice", err)
	}
	if got := r.log[len(r.log)-1]; got != "hw.powerDown" {
		t.Errorf("last call %q, want hw.powerDown", got)
	}
	// the caller registers a row for it
	fake5640 := &fakeSensor{r: r}
	r.cam = newCamera(r.hw, Deps{RX: r.rx, Sensors: append(r.cam.sensors, SensorDriver{
		Model:     sensor.OV5640,
		Supported: func(sensor.Mode) bool { return true },
		New:       func(sensor.Bus, uint32) sensor.Sensor { return fake5640 },
	})})
	r.log = r.log[:0]
	if err := r.cam.Open(jpegCfg); err != nil {
		t.Fatalf("Open with a registered model: %v", err)
	}
	if len(fake5640.init) != 1 || fake5640.init[0] != jpegCfg.Mode {
		t.Errorf("the registered driver was initialised with %v, want the mode once", fake5640.init)
	}
	if r.cam.Device() != sensor.Sensor(fake5640) {
		t.Error("Device is not the registered driver")
	}
	// a row that cannot do the mode
	r.hw.bus = fakeBus{pid: 0x36, ver: 0x60}
	big := jpegCfg
	big.W, big.H = 4096, 3072
	r.cam.Close()
	if err := r.cam.Open(big); !errors.Is(err, camera.ErrFormat) {
		t.Fatalf("mode the driver refuses: %v, want ErrFormat", err)
	}
}

// Capture allocates nothing.
func TestCaptureDoesNotAllocate(t *testing.T) {
	r := newRig()
	r.open(t)
	r.quiet = true
	r.rx.statuses = []gdma.Status{1 << 1}
	buf := jpegBuf(2 * nodeBytes)
	if allocs := testing.AllocsPerRun(20, func() { r.cam.Capture(buf) }); allocs != 0 {
		t.Errorf("Capture allocates %v times per call, want 0", allocs)
	}
}

// The camera names no GDMA register: the controller has one owner (x/devices/esp32s3/gdma, rules 40-43).
func TestCameraSourceNamesNoGDMARegister(t *testing.T) {
	for _, name := range sourceFiles(t) {
		for no, line := range strings.Split(codeOf(t, name), "\n") {
			// spelled in pieces so that this file does not trip the gate itself
			for _, bad := range []string{"es" + "p.DMA", "es" + "p.IRQ_DMA", "DMA" + "_CLK_EN", "DMA" + "_RST", "0x6003" + "f000", "0x6003" + "F000"} {
				if strings.Contains(line, bad) {
					t.Errorf("%s:%d names %q", name, no+1, bad)
				}
			}
		}
	}
}

// Device is the driver of the sensor on the open camera: after Close or a failed Open the sensor is powered down on a stopped bus, and a caller
// holding its driver would write to a dead SCCB.
func TestDeviceIsNilUnlessOpen(t *testing.T) {
	r := newRig()
	if r.cam.Device() != nil {
		t.Error("Device before Open is not nil")
	}
	r.hw.noVSYNC = true
	if err := r.cam.Open(jpegCfg); err == nil {
		t.Fatal("Open without VSYNC succeeded")
	}
	if r.cam.Device() != nil {
		t.Error("Device after a failed Open is not nil")
	}
	r.hw.noVSYNC = false
	r.open(t)
	if r.cam.Device() != sensor.Sensor(r.sensor) {
		t.Error("Device while open is not the driver")
	}
	r.cam.Close()
	if r.cam.Device() != nil {
		t.Error("Device after Close is not nil")
	}
}

// Putting a sensor to sleep is the sensor's knowledge, not the chip file's: the row says how, and Close and a failed Open call it before XCLK stops.
func TestSensorRowPowersTheSensorDown(t *testing.T) {
	r := newRig()
	var got []sensor.ID
	r.cam.sensors[0].PowerDown = func(b sensor.Bus, id sensor.ID) {
		r.say("sensor.powerDown")
		got = append(got, id)
		if b == nil {
			t.Error("PowerDown got no bus")
		}
	}
	r.open(t)
	r.cam.Close()
	eq(t, r.log, []string{"hw.stop", "rx.stop", "rx.detach", "sensor.powerDown", "hw.powerDown"})
	if len(got) != 1 || got[0].Model != sensor.OV3660 {
		t.Errorf("PowerDown ids %v, want the OV3660's once", got)
	}
	r.log = r.log[:0]
	r.hw.noVSYNC = true
	if err := r.cam.Open(jpegCfg); !errors.Is(err, camera.ErrTimeout) {
		t.Fatalf("Open: %v", err)
	}
	tail := r.log[len(r.log)-3:]
	eq(t, tail, []string{"rx.detach", "sensor.powerDown", "hw.powerDown"})
	// a sensor with no row is not powered down through one, and Open that fails before the id is known calls none
	r.log = r.log[:0]
	r.hw.bus = fakeBus{pid: 0x56, ver: 0x40}
	if err := r.cam.Open(jpegCfg); !errors.Is(err, camera.ErrNoDevice) {
		t.Fatalf("Open: %v", err)
	}
	for _, c := range r.log {
		if c == "sensor.powerDown" {
			t.Errorf("a sensor without a row was powered down through another row: %v", r.log)
		}
	}
}

// The OV3660 row's power-down is the SYSTEM_CTROL0 write (0x3008 = 0x42), to the address that answered.
func TestOV3660RowPowerDownWritesSystemCtrl0(t *testing.T) {
	var b recordBus
	row := defaultSensors[0]
	row.PowerDown(&b, sensor.ID{Model: sensor.OV3660, Addr: 0x3C})
	if len(b.w) != 1 || b.w[0] != (write16{0x3C, 0x3008, 0x42}) {
		t.Fatalf("writes %+v, want one: addr 0x3C reg 0x3008 value 0x42", b.w)
	}
}

type write16 struct {
	dev uint8
	reg uint16
	val uint8
}

type recordBus struct {
	fakeBus
	w []write16
}

func (b *recordBus) WriteReg16(dev uint8, reg uint16, val uint8) error {
	b.w = append(b.w, write16{dev, reg, val})
	return nil
}
