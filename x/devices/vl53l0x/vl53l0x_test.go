package vl53l0x

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
)

// Register map: the VL53L0X datasheet (DS11555) does not list the registers; they are in ST's API
// (vl53l0x_device.h, VL53L0X_Reg_*) and the Pololu vl53l0x-arduino library that follows it
// (https://github.com/pololu/vl53l0x-arduino, VL53L0X.h `regAddr` and VL53L0X.cpp). Every test below
// states the wire traffic with literal addresses, not the package's constants, so a wrong constant
// shows up as a wrong address. The datasheet's own facts used here: 7-bit address 0x29 (section 3,
// "Control interface"), 16-bit big-endian values, model ID 0xEE.

var errBus = errors.New("bus fault")

// fakeBus is a VL53L0X behind devices.I2C: a 256-byte register file with the few behaviours the
// driver depends on. Every transaction is logged as text: "W 88 00" a write of 00 to 88,
// "W 44 00 20" a write of 00 20 starting at 44, "R 13 x1" a read of one byte from 13.
type fakeBus struct {
	addr uint16
	regs [256]byte
	log  []string

	err    error // returned from the failAt-th transaction on
	failAt int   // 1-based; 0 means never fail

	// The measurement model (all in terms of register traffic, no time).
	startClearsAfter int  // reads of 0x00 that still see the start bit before it clears
	readyAfter       int  // reads of 0x13 that see no result before the interrupt status is set; <0 never
	readyStatus      byte // the value of 0x13 once ready; 0 means 0x01
	started          bool // a range start was written on page 0
	startReads       int
	statusReads      int
}

func newFake(addr uint16) *fakeBus {
	f := &fakeBus{addr: addr, readyAfter: 0}
	f.regs[0xC0] = 0xEE // IDENTIFICATION_MODEL_ID
	f.regs[0xC2] = 0xAA // IDENTIFICATION_REVISION_ID as the driver expects it
	f.regs[0x89] = 0x20 // VHV_CONFIG_PAD_SCL_SDA__EXTSUP_HV
	f.regs[0x60] = 0x01 // MSRC_CONFIG_CONTROL
	f.regs[0x84] = 0x11 // GPIO_HV_MUX_ACTIVE_HIGH
	f.regs[0x91] = 0x5A // the stop variable
	return f
}

func (f *fakeBus) setRange(mm uint16) { f.regs[0x1E], f.regs[0x1F] = byte(mm>>8), byte(mm) }

func (f *fakeBus) Tx(addr uint16, w, r []byte) error {
	switch {
	case len(w) >= 2 && len(r) == 0:
		parts := make([]string, len(w))
		for i, b := range w {
			parts[i] = fmt.Sprintf("%02X", b)
		}
		f.log = append(f.log, "W "+strings.Join(parts, " "))
	case len(w) == 1 && len(r) > 0:
		f.log = append(f.log, fmt.Sprintf("R %02X x%d", w[0], len(r)))
	default:
		f.log = append(f.log, "?")
		return errors.New("fakeBus: unsupported transaction shape")
	}
	if f.err != nil && f.failAt > 0 && len(f.log) >= f.failAt {
		return f.err
	}
	if addr != f.addr {
		return errors.New("fakeBus: no ack at address")
	}

	if len(r) == 0 { // write
		reg := int(w[0])
		for i, b := range w[1:] {
			f.regs[reg+i] = b
		}
		page := f.regs[0xFF]
		if reg == 0x00 && page == 0 && w[1]&0x03 != 0 { // SYSRANGE_START
			f.started = true
			f.startReads, f.statusReads = 0, 0
		}
		if reg == 0x0B && w[1]&0x01 != 0 { // SYSTEM_INTERRUPT_CLEAR
			f.regs[0x13] &^= 0x07
		}
		return nil
	}
	for i := range r {
		reg := int(w[0]) + i
		switch {
		case reg == 0x00 && f.started: // SYSRANGE_START: the start bit clears by itself
			f.startReads++
			if f.startReads > f.startClearsAfter {
				f.regs[0x00] &^= 0x01
			}
		case reg == 0x13 && f.started: // RESULT_INTERRUPT_STATUS
			f.statusReads++
			if f.readyAfter >= 0 && f.statusReads > f.readyAfter {
				f.regs[0x13] = 0x01 // new sample ready
				if f.readyStatus != 0 {
					f.regs[0x13] = f.readyStatus
				}
			}
		}
		r[i] = f.regs[reg]
	}
	return nil
}

func (f *fakeBus) ReadRegister(addr uint8, reg uint8, buf []byte) error {
	return f.Tx(uint16(addr), []byte{reg}, buf)
}
func (f *fakeBus) WriteRegister(addr uint8, reg uint8, buf []byte) error {
	return f.Tx(uint16(addr), append([]byte{reg}, buf...), nil)
}

func (f *fakeBus) reset() { f.log = nil }

func equalLog(t *testing.T, got, want []string) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%d transactions, want %d\n got: %v\nwant: %v", len(got), len(want), got, want)
		return
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("transaction %d = %q, want %q", i+1, got[i], want[i])
			return
		}
	}
}

func newDevice(t *testing.T) (*fakeBus, *Device) {
	t.Helper()
	f := newFake(0x29)
	return f, New(f, 0)
}

// tuning reads testdata/tuning_default.txt as "W reg value" log lines.
func tuning(t *testing.T) []string {
	t.Helper()
	fh, err := os.Open("testdata/tuning_default.txt")
	if err != nil {
		t.Fatal(err)
	}
	defer fh.Close()
	var out []string
	sc := bufio.NewScanner(fh)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		out = append(out, "W "+line)
	}
	return out
}

// initLog is the full Reset() traffic, from the driver's documented steps (Pololu VL53L0X::init):
// 2.8 V I/O (0x89 |= 1), I2C standard mode (0x88), the stop variable read through the 0x80/0xFF page
// sequence, MSRC and TCC checks off (0x60 |= 0x12), the 0.25 MCPS limit as Q9.7 at 0x44 (0x0020),
// sequence config 0xFF, the default tuning, GPIO interrupt on new-sample-ready (0x0A = 0x04, 0x84
// bit 4 cleared), an interrupt clear, then sequence config 0xE8 and the calibration steps.
func initLog(t *testing.T) []string {
	log := []string{
		"R 89 x1", "W 89 21",
		"W 88 00",
		"W 80 01", "W FF 01", "W 00 00", "R 91 x1", "W 00 01", "W FF 00", "W 80 00",
		"R 60 x1", "W 60 13",
		"W 44 00 20",
		"W 01 FF",
	}
	log = append(log, tuning(t)...)
	return append(log,
		"W 0A 04", "R 84 x1", "W 84 01", "W 0B 01",
		"W 01 E8",
		"W 01 01", "W 01 02", "W 01 E8", // Calibrate
	)
}

// singleLog is one ReadRangeSingle with the start bit clearing on the second poll and the result
// ready on the first status poll: the stop-variable sequence, the start command, the start-bit
// poll, the status poll, the 16-bit range at RESULT_RANGE_STATUS+10 = 0x1E, the interrupt clear.
func singleLog() []string {
	return []string{
		"W 80 01", "W FF 01", "W 00 00", "W 91 5A", "W 00 01", "W FF 00", "W 80 00",
		"W 00 01",
		"R 00 x1", "R 00 x1",
		"R 13 x1",
		"R 1E x2",
		"W 0B 01",
	}
}

func TestNewDefaultsTheAddressAndUsesTheOneGiven(t *testing.T) {
	f := newFake(0x29)
	if err := New(f, 0).write8(0x01, 0x02); err != nil {
		t.Fatalf("address 0 should mean 0x29: %v", err)
	}
	g := newFake(0x30)
	if err := New(g, 0x30).write8(0x01, 0x02); err != nil {
		t.Fatalf("explicit address not used: %v", err)
	}
	if err := New(g, 0x31).write8(0x01, 0x02); err == nil {
		t.Error("a device at the wrong address should not acknowledge")
	}
}

func TestConnectedChecksModelAndRevisionIDs(t *testing.T) {
	f, d := newDevice(t)
	if !d.Connected() {
		t.Fatal("Connected() = false with model 0xEE, revision 0xAA")
	}
	equalLog(t, f.log, []string{"R C0 x1", "R C2 x1"})

	for name, set := range map[string]func(*fakeBus){
		"wrong model ID":    func(f *fakeBus) { f.regs[0xC0] = 0xEF },
		"wrong revision ID": func(f *fakeBus) { f.regs[0xC2] = 0x10 },
		"nothing there":     func(f *fakeBus) { f.regs[0xC0], f.regs[0xC2] = 0, 0 },
	} {
		f, d := newDevice(t)
		set(f)
		if d.Connected() {
			t.Errorf("%s: Connected() = true", name)
		}
	}
	for at := 1; at <= 2; at++ {
		f, d := newDevice(t)
		f.err, f.failAt = errBus, at
		if d.Connected() {
			t.Errorf("bus error on read %d: Connected() = true", at)
		}
	}
}

func TestConfigure(t *testing.T) {
	f, d := newDevice(t)
	if err := d.Configure(false); err != nil || len(f.log) != 0 {
		t.Errorf("Configure(false) = %v with %d transactions, want nil and none", err, len(f.log))
	}
	if err := d.Configure(true); err != nil {
		t.Fatal(err)
	}
	equalLog(t, f.log, initLog(t))
}

func TestResetRegisterWritesInOrder(t *testing.T) {
	f, d := newDevice(t)
	if err := d.Reset(); err != nil {
		t.Fatal(err)
	}
	equalLog(t, f.log, initLog(t))
	// The register file ends as the sequence leaves it.
	for reg, want := range map[int]byte{0x89: 0x21, 0x84: 0x01, 0x01: 0xE8, 0x0A: 0x04, 0x44: 0x00, 0x45: 0x20} {
		if f.regs[reg] != want {
			t.Errorf("register %02X = %02X, want %02X", reg, f.regs[reg], want)
		}
	}
}

func TestTuningDataIsTheDefaultTuningSettings(t *testing.T) {
	var got []string
	for _, e := range TuningData {
		got = append(got, fmt.Sprintf("W %02X %02X", e.Reg, e.Value))
	}
	equalLog(t, got, tuning(t))
}

func TestResetStopsAtTheFirstBusError(t *testing.T) {
	full := len(initLog(t))
	for at := 1; at <= full; at++ {
		f, d := newDevice(t)
		f.err, f.failAt = errBus, at
		if err := d.Reset(); !errors.Is(err, errBus) {
			t.Fatalf("fault at transaction %d: Reset() = %v, want the bus error", at, err)
		}
		if len(f.log) != at {
			t.Fatalf("fault at transaction %d: %d transactions made, want it to stop there", at, len(f.log))
		}
	}
}

func TestSetSignalRateLimitIsQ9_7(t *testing.T) {
	f, d := newDevice(t)
	for limit, want := range map[float32]string{0.25: "W 44 00 20", 1: "W 44 00 80", 511.5: "W 44 FF C0"} {
		f.reset()
		if err := d.SetSignalRateLimit(limit); err != nil {
			t.Fatal(err)
		}
		equalLog(t, f.log, []string{want})
	}
	f.reset()
	for _, bad := range []float32{-0.01, 512} {
		if err := d.SetSignalRateLimit(bad); err != devices.ErrInvalidValue {
			t.Errorf("limit %v: %v, want ErrInvalidValue", bad, err)
		}
	}
	if len(f.log) != 0 {
		t.Errorf("a rejected limit still used the bus: %v", f.log)
	}
}

func TestReadRangeSingle(t *testing.T) {
	f, d := newDevice(t)
	if err := d.Reset(); err != nil {
		t.Fatal(err)
	}
	f.reset()
	f.setRange(500) // bytes 01 F4, big-endian
	f.startClearsAfter, f.readyAfter = 1, 0

	mm, err := d.ReadRangeSingle()
	if err != nil || mm != 500 {
		t.Fatalf("ReadRangeSingle() = %d, %v, want 500, nil", mm, err)
	}
	equalLog(t, f.log, singleLog())
	if f.regs[0x13]&0x07 != 0 {
		t.Errorf("interrupt status %02X: the interrupt was not cleared", f.regs[0x13])
	}

	// Other values and a result that takes a few polls.
	for _, want := range []uint16{0, 1, 255, 256, 0x1234, 8190, 65535} {
		f.reset()
		f.setRange(want)
		f.startClearsAfter, f.readyAfter = 0, 3
		if mm, err := d.ReadRangeSingle(); err != nil || mm != want {
			t.Errorf("range %d read back as %d, %v", want, mm, err)
		}
	}
}

func TestReadRangeSingleBusErrorAtEveryStep(t *testing.T) {
	steps := singleLog()
	for at := 1; at <= len(steps); at++ {
		f, d := newDevice(t)
		if err := d.Reset(); err != nil {
			t.Fatal(err)
		}
		f.reset()
		f.setRange(500)
		f.startClearsAfter, f.readyAfter = 1, 0
		f.err, f.failAt = errBus, at

		mm, err := d.ReadRangeSingle()
		if !errors.Is(err, errBus) {
			t.Fatalf("fault at step %d (%s): err = %v, want the bus error", at, steps[at-1], err)
		}
		if len(f.log) != at {
			t.Errorf("fault at step %d: %d transactions made, want it to stop there", at, len(f.log))
		}
		// Only a failed interrupt clear still reports the range that was read.
		want := uint16(0)
		if at == len(steps) {
			want = 500
		}
		if mm != want {
			t.Errorf("fault at step %d (%s): range = %d, want %d", at, steps[at-1], mm, want)
		}
	}
}

func TestReadRangeSingleStartBitNeverClears(t *testing.T) {
	f, d := newDevice(t)
	if err := d.Reset(); err != nil {
		t.Fatal(err)
	}
	f.reset()
	f.startClearsAfter = 1 << 30
	begin := time.Now()
	if _, err := d.ReadRangeSingle(); err != devices.ErrTimeout {
		t.Fatalf("err = %v, want ErrTimeout", err)
	}
	if took := time.Since(begin); took < 90*time.Millisecond || took > 2*time.Second {
		t.Errorf("timed out after %v, want about the driver's 100 ms", took)
	}
	for _, l := range f.log {
		if l == "R 1E x2" || l == "W 0B 01" {
			t.Errorf("a timed-out start still did %q", l)
		}
	}
}

// When the result never becomes ready, ReadRangeSingle ends its 100 ms wait with ErrTimeout, as the
// continuous path and the start-bit wait do, and neither reads the stale range nor clears the interrupt.
// The Pololu library does the same: readRangeContinuousMillimeters (which readRangeSingleMillimeters
// ends in) returns 65535 from inside its polling loop, before readReg16Bit and the interrupt clear.
func TestReadRangeSingleResultNeverReady(t *testing.T) {
	f, d := newDevice(t)
	if err := d.Reset(); err != nil {
		t.Fatal(err)
	}
	f.reset()
	f.setRange(500)
	f.startClearsAfter, f.readyAfter = 0, -1
	begin := time.Now()
	mm, err := d.ReadRangeSingle()
	if err != devices.ErrTimeout || mm != 0 {
		t.Fatalf("ReadRangeSingle() = %d, %v, want 0, ErrTimeout", mm, err)
	}
	if took := time.Since(begin); took < 90*time.Millisecond || took > 2*time.Second {
		t.Errorf("timed out after %v, want about the driver's 100 ms", took)
	}
	for _, l := range f.log {
		if l == "R 1E x2" || l == "W 0B 01" {
			t.Errorf("a timed-out wait still did %q", l)
		}
	}
}

// Every value with a bit of 0x07 set is a finished measurement; the other bits (here 0x18) are not.
func TestReadRangeSingleReadyStatusMask(t *testing.T) {
	f, d := newDevice(t)
	if err := d.Reset(); err != nil {
		t.Fatal(err)
	}
	for _, status := range []byte{0x01, 0x02, 0x04, 0x05, 0x07, 0x1C} {
		f.reset()
		f.setRange(321)
		f.startClearsAfter, f.readyAfter, f.readyStatus = 0, 0, status
		if mm, err := d.ReadRangeSingle(); err != nil || mm != 321 {
			t.Errorf("status %02X: ReadRangeSingle() = %d, %v, want 321, nil", status, mm, err)
		}
	}
	f.reset()
	f.startClearsAfter, f.readyAfter, f.readyStatus = 0, 0, 0x18
	if _, err := d.ReadRangeSingle(); err != devices.ErrTimeout {
		t.Errorf("status 18 (no bit of 0x07): err = %v, want ErrTimeout", err)
	}
}

func TestContinuousRanging(t *testing.T) {
	f, d := newDevice(t)
	if err := d.Reset(); err != nil {
		t.Fatal(err)
	}

	// Not started: refused without touching the bus.
	f.reset()
	if _, err := d.ReadRangeContinuous(); err != devices.ErrInvalidState || len(f.log) != 0 {
		t.Errorf("before start: %v with %d transactions, want ErrInvalidState and none", err, len(f.log))
	}

	f.reset()
	if err := d.StartContinuous(100); err != nil {
		t.Fatal(err)
	}
	equalLog(t, f.log, []string{"W 00 02"}) // back-to-back mode

	// Result ready: status poll, the range, the interrupt clear.
	f.reset()
	f.regs[0x13] = 0x04
	f.setRange(1234)
	mm, err := d.ReadRangeContinuous()
	if err != nil || mm != 1234 {
		t.Fatalf("ReadRangeContinuous() = %d, %v, want 1234, nil", mm, err)
	}
	equalLog(t, f.log, []string{"R 13 x1", "R 1E x2", "W 0B 01"})

	// Nothing ready: ErrTimeout, and no range read or clear.
	f.reset()
	f.regs[0x13] = 0x00
	f.readyAfter = -1
	if _, err := d.ReadRangeContinuous(); err != devices.ErrTimeout {
		t.Errorf("not ready: %v, want ErrTimeout", err)
	}
	equalLog(t, f.log, []string{"R 13 x1"})

	// Bus errors.
	f.readyAfter = 0
	for at, step := range []string{"R 13 x1", "R 1E x2", "W 0B 01"} {
		f.reset()
		f.regs[0x13] = 0x01
		f.err, f.failAt = errBus, at+1
		if _, err := d.ReadRangeContinuous(); !errors.Is(err, errBus) || len(f.log) != at+1 {
			t.Errorf("fault at %s: err = %v after %d transactions", step, err, len(f.log))
		}
	}
	f.err = nil

	f.reset()
	if err := d.StopContinuous(); err != nil {
		t.Fatal(err)
	}
	equalLog(t, f.log, []string{"W 00 01"}) // single-shot mode
	if _, err := d.ReadRangeContinuous(); err != devices.ErrInvalidState {
		t.Errorf("after stop: %v, want ErrInvalidState", err)
	}

	f.reset()
	f.err, f.failAt = errBus, 1
	if err := d.StartContinuous(100); !errors.Is(err, errBus) {
		t.Errorf("StartContinuous with a bus error: %v", err)
	}
	if _, err := d.ReadRangeContinuous(); err != devices.ErrInvalidState {
		t.Errorf("a failed start must not enter continuous mode: %v", err)
	}
	if err := d.StopContinuous(); !errors.Is(err, errBus) {
		t.Errorf("StopContinuous with a bus error: %v", err)
	}
}

func TestResetLeavesContinuousMode(t *testing.T) {
	f, d := newDevice(t)
	if err := d.StartContinuous(100); err != nil {
		t.Fatal(err)
	}
	if err := d.Reset(); err != nil {
		t.Fatal(err)
	}
	f.reset()
	if _, err := d.ReadRangeContinuous(); err != devices.ErrInvalidState {
		t.Errorf("after Reset: %v, want ErrInvalidState", err)
	}
}
