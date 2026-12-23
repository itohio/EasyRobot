package psram

import "github.com/itohio/EasyRobot/x/devices"

// Device is the PSRAM of one chip: its mapped region, the mode registers read
// back at Init, the arena Alloc hands out of, and the cache maintenance bound
// to that region. *Device is its own esp32s3cam.CacheSync, so a camera takes it
// as it is.
//
// There is one Device per program, created by main: the hardware is one chip,
// and a second New().Init() would reconfigure live memory under the first.
// Nothing here can see that without a package variable (which is the state the
// Device replaces), so it is the program's rule, kept in review like the
// owner's hand-in of resources.
type Device struct {
	hw     hardware
	inited bool
	region Region
	regs   ModeRegs
	arena  Arena
}

// syncOp names one cache-maintenance operation.
type syncOp uint8

const (
	opWriteback syncOp = iota
	opInvalidate
	opWritebackInvalidate
)

// hardware is what the chip provides: bringing the memory up, and the cache
// maintenance over a range the Device has already checked against its region.
// The ESP32-S3 implements it in psram_esp32s3.go; the host tests use a fake.
type hardware interface {
	bringUp() (ModeRegs, Region, error)
	maintain(op syncOp, p, n uint32)
}

func newDevice(hw hardware) *Device { return &Device{hw: hw} }

// Init brings the PSRAM up and maps it. It runs once per Device; a second call
// returns devices.ErrInvalidState and touches nothing. A failed Init leaves the
// Device unmapped and may be retried. The mode registers read back are returned
// even when the chip is not recognised.
func (d *Device) Init() (ModeRegs, error) {
	if d.inited {
		return ModeRegs{}, devices.ErrInvalidState
	}
	regs, r, err := d.hw.bringUp()
	if err != nil {
		return regs, err
	}
	d.regs, d.region, d.arena, d.inited = regs, r, NewArena(r), true
	return regs, nil
}

// Size returns the mapped size in bytes (0 before a good Init).
func (d *Device) Size() uint32 { return d.region.size }

// Region returns the mapped memory (empty before a good Init).
func (d *Device) Region() Region { return d.region }

// Alloc returns n bytes of the Device's arena: cache-line aligned, capacity
// rounded up to whole cache lines. ErrNoInit before Init, ErrFull when spent.
func (d *Device) Alloc(n int) ([]byte, error) { return d.arena.Alloc(n) }

// Used returns the bytes Alloc has handed out.
func (d *Device) Used() uint32 { return d.arena.Used() }

// Reset makes the whole arena available again (callers must drop old slices).
func (d *Device) Reset() { d.arena.Reset() }

// Writeback writes dirty cache lines of b to PSRAM. Call before a DMA engine
// reads b.
func (d *Device) Writeback(b []byte) error { return d.sync(b, opWriteback) }

// Invalidate drops cached lines of b, without writing them back, so the CPU
// re-reads PSRAM. Call after a DMA engine wrote b, before reading it.
func (d *Device) Invalidate(b []byte) error { return d.sync(b, opInvalidate) }

// WritebackInvalidate does both; call before handing b to a DMA engine that
// writes it, so no dirty line is evicted over the DMA's data later.
func (d *Device) WritebackInvalidate(b []byte) error { return d.sync(b, opWritebackInvalidate) }

// sync acts on len(b) rounded up to whole cache lines (Region.syncRange) of the
// Device's own region: memory outside it is refused and never reaches the chip.
func (d *Device) sync(b []byte, op syncOp) error {
	p, n, err := d.region.syncRange(b)
	if err == nil && n > 0 {
		d.hw.maintain(op, p, n)
	}
	return err
}
