package psram

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// fakeHW stands in for the chip: bringUp maps a host buffer, maintain records
// what it was asked to do.
type fakeHW struct {
	region Region
	regs   ModeRegs
	err    error
	ups    int
	ops    []syncCall
}

type syncCall struct {
	op   syncOp
	p, n uint32
}

func (f *fakeHW) bringUp() (ModeRegs, Region, error) {
	f.ups++
	return f.regs, f.region, f.err
}

func (f *fakeHW) maintain(op syncOp, p, n uint32) { f.ops = append(f.ops, syncCall{op, p, n}) }

func initedDevice(t *testing.T, size int) (*Device, *fakeHW, []byte) {
	t.Helper()
	r, buf := hostRegion(t, size)
	hw := &fakeHW{region: r, regs: ModeRegs{MR1: vendorAPMemory, MR2: 0x03}}
	d := newDevice(hw)
	if _, err := d.Init(); err != nil {
		t.Fatalf("Init: %v", err)
	}
	return d, hw, buf
}

// Two Devices keep separate arenas: what one hands out does not move the
// other's cursor.
func TestTwoDevicesKeepSeparateArenas(t *testing.T) {
	a, _, abuf := initedDevice(t, 4096)
	b, _, bbuf := initedDevice(t, 4096)
	x, err := a.Alloc(100)
	if err != nil || len(x) != 100 || &x[0] != &abuf[0] {
		t.Fatalf("a.Alloc(100): len %d err %v", len(x), err)
	}
	if a.Used() != 128 || b.Used() != 0 {
		t.Fatalf("used a %d b %d, want 128 and 0", a.Used(), b.Used())
	}
	y, err := b.Alloc(64)
	if err != nil || len(y) != 64 || &y[0] != &bbuf[0] {
		t.Fatalf("b.Alloc(64): len %d err %v", len(y), err)
	}
	if a.Used() != 128 || b.Used() != 64 {
		t.Fatalf("used a %d b %d, want 128 and 64", a.Used(), b.Used())
	}
	a.Reset()
	if a.Used() != 0 || b.Used() != 64 {
		t.Fatalf("after a.Reset: a %d b %d, want 0 and 64", a.Used(), b.Used())
	}
}

// A second Init is refused and does not touch the hardware again.
func TestSecondInitIsRefused(t *testing.T) {
	d, hw, _ := initedDevice(t, 4096)
	if _, err := d.Init(); !errors.Is(err, devices.ErrInvalidState) {
		t.Fatalf("second Init: %v, want ErrInvalidState", err)
	}
	if hw.ups != 1 {
		t.Fatalf("bringUp ran %d times, want 1", hw.ups)
	}
}

// A failed Init leaves the Device unusable and retryable: no region, no arena.
func TestFailedInitLeavesNothingMapped(t *testing.T) {
	hw := &fakeHW{err: ErrNotFound}
	d := newDevice(hw)
	if _, err := d.Init(); err != ErrNotFound {
		t.Fatalf("Init: %v, want ErrNotFound", err)
	}
	if d.Size() != 0 || d.Region().Size() != 0 {
		t.Fatalf("size %d after a failed Init", d.Size())
	}
	if _, err := d.Alloc(32); err != ErrNoInit {
		t.Fatalf("Alloc before a good Init: %v, want ErrNoInit", err)
	}
	r, _ := hostRegion(t, 4096)
	hw.err, hw.region = nil, r
	if _, err := d.Init(); err != nil {
		t.Fatalf("retry Init: %v", err)
	}
}

func TestSizeAndRegion(t *testing.T) {
	d, _, buf := initedDevice(t, 8192)
	if d.Size() != 8192 || d.Region().Size() != 8192 || len(d.Region().Bytes()) != 8192 || &d.Region().Bytes()[0] != &buf[0] {
		t.Fatalf("size %d region %d", d.Size(), d.Region().Size())
	}
}

// The sync methods act on the Device's own region: a slice outside it is
// refused and never reaches the hardware; a slice inside reaches it with the
// rounded range and the right operation.
func TestSyncMethodsAreBoundToTheRegion(t *testing.T) {
	d, hw, buf := initedDevice(t, 8192)
	base := uint32(d.Region().Base())
	outside := make([]byte, 64)
	for name, f := range map[string]func([]byte) error{
		"Writeback": d.Writeback, "Invalidate": d.Invalidate, "WritebackInvalidate": d.WritebackInvalidate} {
		if err := f(outside); err != ErrBounds {
			t.Errorf("%s outside the region: %v, want ErrBounds", name, err)
		}
	}
	if len(hw.ops) != 0 {
		t.Fatalf("hardware reached for memory outside the region: %v", hw.ops)
	}
	if err := d.Writeback(buf[64:192]); err != nil {
		t.Fatal(err)
	}
	if err := d.Invalidate(buf[32:40]); err != nil {
		t.Fatal(err)
	}
	if err := d.WritebackInvalidate(buf[:100:128]); err != nil {
		t.Fatal(err)
	}
	want := []syncCall{{opWriteback, base + 64, 128}, {opInvalidate, base + 32, 32}, {opWritebackInvalidate, base, 128}}
	if len(hw.ops) != len(want) {
		t.Fatalf("ops %v, want %v", hw.ops, want)
	}
	for i := range want {
		if hw.ops[i] != want[i] {
			t.Errorf("op %d: %v, want %v", i, hw.ops[i], want[i])
		}
	}
	if err := d.Invalidate(buf[8:72]); err != ErrAlign {
		t.Errorf("unaligned start: %v, want ErrAlign", err)
	}
}

// Before Init there is no region to bound to.
func TestSyncBeforeInitIsRefused(t *testing.T) {
	d := newDevice(&fakeHW{})
	if err := d.Writeback(make([]byte, 32)); err != ErrNoInit {
		t.Fatalf("Writeback before Init: %v, want ErrNoInit", err)
	}
}
