package psram

// Device is the PSRAM of one chip: its mapped region, the mode registers read
// back at Init, the arena handed out by Alloc, and the cache maintenance bound
// to that region. One Device per program, created by main.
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

// hardware is what the chip provides: bringing the memory up and the cache
// maintenance over an already validated range.
type hardware interface {
	bringUp() (ModeRegs, Region, error)
	maintain(op syncOp, p, n uint32)
}

func newDevice(hw hardware) *Device { return &Device{hw: hw} }

func (d *Device) Init() (ModeRegs, error)            { return ModeRegs{}, nil }
func (d *Device) Size() uint32                       { return 0 }
func (d *Device) Region() Region                     { return Region{} }
func (d *Device) Alloc(n int) ([]byte, error)        { return nil, nil }
func (d *Device) Used() uint32                       { return 0 }
func (d *Device) Reset()                             {}
func (d *Device) Writeback(b []byte) error           { return nil }
func (d *Device) Invalidate(b []byte) error          { return nil }
func (d *Device) WritebackInvalidate(b []byte) error { return nil }
