package as734x

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
)

// Register map and sequences. The package targets the AS7341 (11 channels, 10 reported) and the
// AS7343 (18 channels), detected from the ID registers. The ams datasheets (AS7341 DS000504, AS7343
// DS000620, https://ams.com/as7341 and /as7343) were not opened for this ticket. The tests check the
// package against the Adafruit drivers, which follow the datasheets (read-only fetches, listed in
// the ticket report): github.com/adafruit/Adafruit_AS7341 (Adafruit_AS7341.h/.cpp, master) and
// github.com/adafruit/Adafruit_AS7343 (Adafruit_AS7343.h/.cpp, main). Every test states bus traffic
// with literal register addresses, never the package's constants.

var errBus = errors.New("bus fault")

// refSmuxF1F4 and refSmuxF5F8 below are the SMUX RAM contents that Adafruit's AS7341 library writes
// in setup_F1F4_Clear_NIR and setup_F5F8_Clear_NIR (Adafruit_AS7341.cpp,
// https://github.com/adafruit/Adafruit_AS7341). That library is licensed as follows (its license.txt, verbatim):
//
// Software License Agreement (BSD License)
//
// Copyright (c) 2019 Bryan Siepert for Adafruit Industries
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright
// notice, this list of conditions and the following disclaimer in the
// documentation and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holders nor the
// names of its contributors may be used to endorse or promote products
// derived from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER BE LIABLE FOR ANY
// DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

// SMUX RAM for "F1-F4, Clear, NIR" and "F5-F8, Clear, NIR", the writeRegister(0x00..0x13) lists in
// Adafruit_AS7341::setup_F1F4_Clear_NIR and setup_F5F8_Clear_NIR. Independent of smux.go.
var (
	refSmuxF1F4 = [20]byte{0x30, 0x01, 0x00, 0x00, 0x00, 0x42, 0x00, 0x00, 0x50, 0x00, 0x00, 0x00, 0x20, 0x04, 0x00, 0x30, 0x01, 0x50, 0x00, 0x06}
	refSmuxF5F8 = [20]byte{0x00, 0x00, 0x00, 0x40, 0x02, 0x00, 0x10, 0x03, 0x50, 0x10, 0x03, 0x00, 0x00, 0x00, 0x24, 0x00, 0x00, 0x50, 0x00, 0x06}
	// Flicker detection: SMUX RAM all zero except byte 19 = 0x60 (FD connected to ADC5).
	refSmuxFlicker = [20]byte{19: 0x60}
)

func TestSmuxTablesAreTheReferenceDriversTables(t *testing.T) {
	if smuxLowConfig != refSmuxF1F4 {
		t.Errorf("smuxLowConfig = %x, want %x", smuxLowConfig, refSmuxF1F4)
	}
	if smuxHighConfig != refSmuxF5F8 {
		t.Errorf("smuxHighConfig = %x, want %x", smuxHighConfig, refSmuxF5F8)
	}
	if smuxFlickerConfig != refSmuxFlicker {
		t.Errorf("smuxFlickerConfig = %x, want %x", smuxFlickerConfig, refSmuxFlicker)
	}
}

// ---- fake chip ----------------------------------------------------------------------------------

// fakeChip is an AS7341 or AS7343 behind devices.I2C. The transactions are logged as text:
// "W 80 01" a write of 01 to 80, "R 95 x12" a read of 12 bytes from 95.
type fakeChip struct {
	addr    uint16
	variant Variant
	space0  [256]byte // the always-visible space (AS7341: everything; AS7343: 0x80 and up, bank 0)
	space1  [256]byte // AS7343 bank 1 (0x00-0x7F, REG_BANK = 1)
	log     []string

	err    error
	failAt int // 1-based; from this transaction on every one fails (0: never)

	// Behaviour.
	smuxClearsAfter int  // polls of ENABLE that still see SMUXEN
	smuxNever       bool // SMUXEN never clears
	smuxReads       int
	notValid        bool // AVALID never sets
	statusExtra     byte // OR-ed into STATUS2 (saturation bits)
	fdStatus        byte
	low, high       [6]uint16  // AS7341 channels per SMUX configuration
	wide            [18]uint16 // AS7343 channels
	loaded          [20]byte   // the last SMUX RAM written
	misrouted       []string   // AS7343 accesses to a space the bank does not map
}

func new7341() *fakeChip {
	f := &fakeChip{addr: 0x39, variant: VariantAS7341, smuxClearsAfter: 1}
	f.space0[0x92] = 0x24 // AS7341 WHOAMI: chip id 0x09 << 2
	f.low = [6]uint16{1000, 2000, 3000, 4000, 500, 600}
	f.high = [6]uint16{5000, 6000, 7000, 8000, 700, 800}
	return f
}

func new7343() *fakeChip {
	f := &fakeChip{addr: 0x39, variant: VariantAS7343}
	f.space1[0x5A] = 0x81 // AS7343 ID, bank 1
	for i := range f.wide {
		f.wide[i] = uint16(0x0100*(i+1) + i) // distinct high and low bytes
	}
	return f
}

func (f *fakeChip) bank1() bool { return f.variant == VariantAS7343 && f.space0[0xBF]&0x10 != 0 }

// space returns the array that register reg lives in now, or nil when the bank does not map it.
func (f *fakeChip) space(reg byte) *[256]byte {
	if f.variant != VariantAS7343 || reg == 0xBF { // CFG0 holds the bank bit: visible in both
		return &f.space0
	}
	if reg < 0x80 {
		if f.bank1() {
			return &f.space1
		}
		return nil
	}
	if f.bank1() {
		return nil
	}
	return &f.space0
}

func (f *fakeChip) statusReg() byte {
	if f.variant == VariantAS7343 {
		return 0x90
	}
	return 0xA3
}

func (f *fakeChip) Tx(addr uint16, w, r []byte) error {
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
		return errors.New("fakeChip: unsupported transaction shape")
	}
	if f.err != nil && f.failAt > 0 && len(f.log) >= f.failAt {
		return f.err
	}
	if addr != f.addr {
		return errors.New("fakeChip: no ack at address")
	}

	if len(r) == 0 { // write
		reg := w[0]
		for i, b := range w[1:] {
			sp := f.space(reg + byte(i))
			if sp == nil {
				f.misrouted = append(f.misrouted, fmt.Sprintf("write %02X in the wrong bank", reg+byte(i)))
				continue
			}
			sp[reg+byte(i)] = b
		}
		if f.variant == VariantAS7341 && reg == 0x00 && len(w) == 21 {
			copy(f.loaded[:], w[1:])
		}
		if reg == 0x80 && w[1]&0x10 != 0 {
			f.smuxReads = 0
		}
		return nil
	}
	for i := range r {
		reg := w[0] + byte(i)
		sp := f.space(reg)
		if sp == nil {
			f.misrouted = append(f.misrouted, fmt.Sprintf("read %02X in the wrong bank", reg))
			r[i] = 0xFF
			continue
		}
		switch {
		case reg == 0x80 && sp[0x80]&0x10 != 0 && f.variant == VariantAS7341: // SMUXEN clears when the RAM is loaded
			f.smuxReads++
			if !f.smuxNever && f.smuxReads > f.smuxClearsAfter {
				sp[0x80] &^= 0x10
			}
		case reg == f.statusReg():
			st := f.statusExtra
			if !f.notValid && sp[0x80]&0x02 != 0 {
				st |= 0x40
			}
			sp[reg] = st
		case reg == 0xDB && f.variant == VariantAS7341, reg == 0xE3 && f.variant == VariantAS7343:
			sp[reg] = f.fdStatus
		case reg >= 0x95 && reg < 0x95+36:
			f.fillData(sp, reg)
		}
		r[i] = sp[reg]
	}
	return nil
}

func (f *fakeChip) fillData(sp *[256]byte, reg byte) {
	var words []uint16
	if f.variant == VariantAS7343 {
		words = f.wide[:]
	} else {
		switch f.loaded {
		case refSmuxF1F4:
			words = f.low[:]
		case refSmuxF5F8:
			words = f.high[:]
		}
	}
	for i, w := range words {
		sp[0x95+2*i] = byte(w) // little-endian: low byte first
		sp[0x96+2*i] = byte(w >> 8)
	}
}

func (f *fakeChip) ReadRegister(addr uint8, reg uint8, buf []byte) error {
	return f.Tx(uint16(addr), []byte{reg}, buf)
}
func (f *fakeChip) WriteRegister(addr uint8, reg uint8, buf []byte) error {
	return f.Tx(uint16(addr), append([]byte{reg}, buf...), nil)
}

var _ devices.I2C = (*fakeChip)(nil)

func (f *fakeChip) reset() { f.log = nil }

func equalLog(t *testing.T, got, want []string) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%d transactions, want %d\n got: %v\nwant: %v", len(got), len(want), got, want)
		return
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("transaction %d = %q, want %q\n got: %v\nwant: %v", i+1, got[i], want[i], got, want)
			return
		}
	}
}

func hex(b []byte) string {
	parts := make([]string, len(b))
	for i, v := range b {
		parts[i] = fmt.Sprintf("%02X", v)
	}
	return strings.Join(parts, " ")
}

// noFlicker is DefaultConfig (16x gain, ATIME 29, ASTEP 599) with flicker detection off.
func noFlicker() Config {
	c := DefaultConfig()
	c.FlickerEnable = false
	return c
}

// ---- types --------------------------------------------------------------------------------------

func TestGainMultiplierAndVariantNames(t *testing.T) {
	want := []float32{0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048}
	for g, m := range want {
		if got := Gain(g).Multiplier(); got != m {
			t.Errorf("Gain(%d).Multiplier() = %v, want %v", g, got, m)
		}
	}
	if Gain(99).Multiplier() != 1 {
		t.Error("an unknown gain must read as 1x")
	}
	for v, s := range map[Variant]string{VariantAS7341: "AS7341", VariantAS7343: "AS7343", VariantUnknown: "UNKNOWN", Variant(9): "UNKNOWN"} {
		if v.String() != s {
			t.Errorf("Variant(%d) = %q, want %q", v, v.String(), s)
		}
	}
	c := DefaultConfig()
	if c.Address != 0x39 || c.Gain != Gain16x || c.ATime != 29 || c.AStep != 599 || !c.FlickerEnable {
		t.Errorf("DefaultConfig = %+v", c)
	}
}

func TestIntegrationTime(t *testing.T) {
	// (ATIME+1) * (ASTEP+1) * 2.78 us.
	for _, c := range []struct {
		atime uint8
		astep uint16
		us    uint32
	}{{29, 599, 50040}, {0, 0, 2}, {0, 999, 2780}, {9, 99, 2780}, {255, 0, 711}} {
		if got := integrationTimeUs(c.atime, c.astep); got != c.us {
			t.Errorf("integrationTimeUs(%d, %d) = %d, want %d", c.atime, c.astep, got, c.us)
		}
	}
}

// The product (ATIME+1)*(ASTEP+1)*2780 passes 4.29e9 for steps*delta over about 1.5 million (for
// example ATIME 255 with ASTEP above 6000): it must not wrap in 32 bits.
func TestIntegrationTimeDoesNotWrap(t *testing.T) {
	for _, c := range []struct {
		atime uint8
		astep uint16
	}{{255, 65535}, {255, 10000}, {100, 20000}} {
		want := uint32((uint64(c.atime) + 1) * (uint64(c.astep) + 1) * 2780 / 1000)
		if got := integrationTimeUs(c.atime, c.astep); got != want {
			t.Errorf("integrationTimeUs(%d, %d) = %d, want %d", c.atime, c.astep, got, want)
		}
	}
}

// ---- AS7341: configure --------------------------------------------------------------------------

func TestConfigureAS7341WritesInOrder(t *testing.T) {
	f := new7341()
	d := New(f, 0)
	if err := d.Configure(noFlicker()); err != nil {
		t.Fatal(err)
	}
	if d.Variant() != VariantAS7341 {
		t.Fatalf("Variant = %v", d.Variant())
	}
	equalLog(t, f.log, []string{
		"W 80 01", // ENABLE: PON
		"R 92 x1", // WHOAMI
		"W 81 1D", // ATIME = 29
		"W CA 57", // ASTEP low (599 = 0x0257)
		"W CB 02", // ASTEP high
		"W AA 05", // CFG1: AGAIN = 5 (16x)
		"R 80 x1", // spectral engine off until a read
		"W 80 01",
	})
	if f.space0[0x81] != 29 || f.space0[0xCA] != 0x57 || f.space0[0xCB] != 0x02 || f.space0[0xAA] != 5 {
		t.Errorf("registers after Configure: ATIME %d ASTEP %02X%02X AGAIN %d", f.space0[0x81], f.space0[0xCB], f.space0[0xCA], f.space0[0xAA])
	}
}

func TestConfigureAS7341GainLimit(t *testing.T) {
	for g, ok := range map[Gain]bool{Gain512x: true, Gain1024x: false, Gain2048x: false} {
		f := new7341()
		cfg := noFlicker()
		cfg.Gain = g
		err := New(f, 0).Configure(cfg)
		if ok && err != nil {
			t.Errorf("gain %v: %v", g.Multiplier(), err)
		}
		if !ok && err != errUnsupportedGain {
			t.Errorf("gain %v: %v, want errUnsupportedGain", g.Multiplier(), err)
		}
	}
}

func TestConfigureUsesTheConfiguredAddress(t *testing.T) {
	f := new7341()
	f.addr = 0x40
	cfg := noFlicker()
	cfg.Address = 0x40
	d := New(f, 0)
	if err := d.Configure(cfg); err != nil {
		t.Fatalf("Configure at 0x40: %v", err)
	}
	f2 := new7341() // at 0x39: a Config with Address 0 means the default
	if err := New(f2, 0).Configure(Config{Gain: Gain1x}); err != nil {
		t.Fatalf("Configure with Address 0: %v", err)
	}
}

func TestConfigureWithNoChipFailsCleanly(t *testing.T) {
	f := new7341()
	f.space0[0x92] = 0x00 // no AS7341 ID
	d := New(f, 0)
	if err := d.Configure(noFlicker()); err != errUnknownDevice {
		t.Fatalf("Configure = %v, want errUnknownDevice", err)
	}
	if d.Variant() != VariantUnknown {
		t.Errorf("Variant = %v", d.Variant())
	}
	// It tried the AS7343 ID too: switch to bank 1, read it, switch back.
	equalLog(t, f.log, []string{"W 80 01", "R 92 x1", "R BF x1", "W BF 10", "R 5A x1", "R BF x1", "W BF 00"})
	if _, err := d.Read(); err != errUnknownDevice {
		t.Errorf("Read of an unconfigured device: %v", err)
	}
	if d.Connected() {
		t.Error("Connected() = true with no chip")
	}
	if !New(new7341(), 0).Connected() || !New(new7343(), 0).Connected() {
		t.Error("Connected() = false for a present AS7341 / AS7343")
	}
	// A chip that answers with another ID.
	f = new7341()
	f.space0[0x92] = 0x28 // chip id 0x0A
	if err := New(f, 0).Configure(noFlicker()); err != errUnknownDevice {
		t.Errorf("wrong chip ID: %v", err)
	}
	f = new7341()
	f.space0[0x92] = 0x27 // the revision bits are ignored: 0x09<<2 | 3
	if err := New(f, 0).Configure(noFlicker()); err != nil {
		t.Errorf("revision bits must be ignored: %v", err)
	}
}

func TestConfigureBusErrorAtEveryStep(t *testing.T) {
	steps := 8 // see TestConfigureAS7341WritesInOrder
	for at := 1; at <= steps; at++ {
		f := new7341()
		f.err, f.failAt = errBus, at
		err := New(f, 0).Configure(noFlicker())
		if err == nil {
			t.Errorf("fault at transaction %d: Configure succeeded", at)
			continue
		}
		// The ID read (2) is tried as an AS7341 and then as an AS7343: a fault there is reported as an
		// unknown device, and not as the bus error.
		if at != 2 && !errors.Is(err, errBus) && err != errUnknownDevice {
			t.Errorf("fault at transaction %d: %v", at, err)
		}
		if at > 2 && !errors.Is(err, errBus) {
			t.Errorf("fault at transaction %d: %v, want the bus error", at, err)
		}
	}
}

// ---- AS7341: read -------------------------------------------------------------------------------

// block7341 is one SMUX load and capture, as the driver does it, starting from ENABLE = en.
func block7341(en byte, smux [20]byte) []string {
	return []string{
		"R 80 x1", "W 80 " + fmt.Sprintf("%02X", en&^0x02), // spectral off
		"R AF x1", "W AF 10", // CFG6: SMUX command 2 (write) in bits 4:3
		"W 00 " + hex(smux[:]),                                  // SMUX RAM
		"R 80 x1", "W 80 " + fmt.Sprintf("%02X", en&^0x02|0x10), // SMUXEN
		"R 80 x1", "R 80 x1", // polled until it clears
		"R 80 x1", "W 80 " + fmt.Sprintf("%02X", en&^0x02|0x02), // spectral on
		"R A3 x1", // STATUS2: AVALID
		"R 95 x12", "R A3 x1",
	}
}

func TestReadAS7341(t *testing.T) {
	f := new7341()
	d := New(f, 0)
	if err := d.Configure(noFlicker()); err != nil {
		t.Fatal(err)
	}
	f.reset()
	f.statusExtra = 0x10 // saturation

	m, err := d.Read()
	if err != nil {
		t.Fatal(err)
	}
	// Low block with ENABLE = 01 (after Configure), high block with ENABLE = 03 (spectral still on).
	want := append(block7341(0x01, refSmuxF1F4), block7341(0x03, refSmuxF5F8)...)
	equalLog(t, f.log, want)

	// Channels: F1-F4 from the first block, F5-F8 from the second, Clear and NIR averaged.
	wantCh := []uint16{1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, (500 + 700) / 2, (600 + 800) / 2}
	if len(m.Channels) != 10 {
		t.Fatalf("%d channels, want 10", len(m.Channels))
	}
	for i, w := range wantCh {
		if m.Channels[i] != w {
			t.Errorf("channel %d = %d, want %d (%v)", i, m.Channels[i], w, m.Channels)
		}
	}
	if m.Variant != VariantAS7341 || m.Gain != Gain16x || m.IntegrationUs != 50040 || !m.Saturated {
		t.Errorf("measurement = %+v", m)
	}
	if m.Flicker != (Flicker{}) {
		t.Errorf("flicker = %+v with detection off", m.Flicker)
	}
	if time.Since(m.Timestamp) > time.Minute {
		t.Errorf("timestamp %v", m.Timestamp)
	}
}

func TestReadAS7341LittleEndianChannels(t *testing.T) {
	f := new7341()
	d := New(f, 0)
	if err := d.Configure(noFlicker()); err != nil {
		t.Fatal(err)
	}
	f.low = [6]uint16{0x0102, 0xFF00, 0x00FF, 0xABCD, 0, 0}
	m, err := d.Read()
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range []uint16{0x0102, 0xFF00, 0x00FF, 0xABCD} {
		if m.Channels[i] != w {
			t.Errorf("channel %d = %#04x, want %#04x", i, m.Channels[i], w)
		}
	}
}

func TestReadAS7341WithFlickerDetection(t *testing.T) {
	f := new7341()
	d := New(f, 0)
	cfg := DefaultConfig() // flicker detection on
	if err := d.Configure(cfg); err != nil {
		t.Fatal(err)
	}
	f.reset()
	f.fdStatus = 0x22 // 120 Hz detected (bit 1), measurement valid (bit 5)
	begin := time.Now()
	m, err := d.Read()
	if err != nil {
		t.Fatal(err)
	}
	if took := time.Since(begin); took < 200*time.Millisecond {
		t.Errorf("Read returned after %v: the flicker measurement waits 200 ms", took)
	}
	want := append(block7341(0x01, refSmuxF1F4), block7341(0x03, refSmuxF5F8)...)
	want = append(want,
		"R 80 x1", "W 80 01", // enableSpectral(false)
		"W 80 00", "W 80 01", // power cycle
	)
	want = append(want, block7341(0x01, refSmuxFlicker)[:9]...) // the SMUX load of the flicker config
	want = append(want,
		"R 80 x1", "W 80 43", // spectral + flicker on (FDEN = bit 6)
		"R DB x1", // FD_STATUS after 200 ms
		"W 80 03", // flicker off again
	)
	equalLog(t, f.log, want)
	if m.Flicker != (Flicker{Frequency: 120, Valid: true, Saturated: false, Raw: 0x22}) {
		t.Errorf("flicker = %+v", m.Flicker)
	}
}

func TestDecodeFlickerFrequency(t *testing.T) {
	for _, c := range []struct {
		status byte
		hz     uint16
	}{{0x00, 0}, {0x01, 100}, {0x02, 120}, {0x04, 100}, {0x08, 120}, {0x20, 0}, {0x21, 100}, {0x22, 120}} {
		if got := decodeFlickerFrequency(c.status); got != c.hz {
			t.Errorf("decodeFlickerFrequency(%#02x) = %d, want %d", c.status, got, c.hz)
		}
	}
}

func TestReadAS7341Timeouts(t *testing.T) {
	// AVALID never sets: "data ready timeout" after the 200 ms the driver allows.
	f := new7341()
	d := New(f, 0)
	if err := d.Configure(noFlicker()); err != nil {
		t.Fatal(err)
	}
	f.notValid = true
	begin := time.Now()
	if _, err := d.Read(); err == nil || !strings.Contains(err.Error(), "data ready timeout") {
		t.Fatalf("err = %v, want the data ready timeout", err)
	}
	if took := time.Since(begin); took < 190*time.Millisecond || took > 3*time.Second {
		t.Errorf("timed out after %v, want about 200 ms", took)
	}

	// SMUXEN never clears: 50 polls and "smux enable timeout".
	f = new7341()
	d = New(f, 0)
	if err := d.Configure(noFlicker()); err != nil {
		t.Fatal(err)
	}
	f.smuxNever = true
	f.reset()
	if _, err := d.Read(); err == nil || !strings.Contains(err.Error(), "smux enable timeout") {
		t.Fatalf("err = %v, want the smux enable timeout", err)
	}
	polls := 0
	for _, l := range f.log {
		if l == "R 80 x1" {
			polls++
		}
	}
	if polls < 50 {
		t.Errorf("only %d ENABLE reads before giving up", polls)
	}
}

func TestReadAS7341BusErrorAtEveryStep(t *testing.T) {
	probe := new7341()
	pd := New(probe, 0)
	_ = pd.Configure(noFlicker())
	probe.reset()
	_, _ = pd.Read()
	steps := len(probe.log)
	for at := 1; at <= steps; at++ {
		f := new7341()
		d := New(f, 0)
		_ = d.Configure(noFlicker())
		f.reset()
		f.err, f.failAt = errBus, at
		if _, err := d.Read(); !errors.Is(err, errBus) {
			t.Fatalf("fault at transaction %d of %d: Read = %v, want the bus error", at, steps, err)
		}
		if len(f.log) != at {
			t.Errorf("fault at transaction %d: %d transactions made, want it to stop there", at, len(f.log))
		}
	}
}

// ---- AS7343 -------------------------------------------------------------------------------------

func TestAS7343RegisterBankSwitching(t *testing.T) {
	f := new7343()
	d := New(f, 0)
	d.variant = VariantAS7343
	// 0x00-0x7F is bank 1; 0x80 and up is bank 0. A switch is made only when needed.
	if _, err := d.readReg(0x5A); err != nil {
		t.Fatal(err)
	}
	if _, err := d.readReg(0x5A); err != nil {
		t.Fatal(err)
	}
	if _, err := d.readReg(0x81); err != nil {
		t.Fatal(err)
	}
	if err := d.writeReg(0x81, 7); err != nil {
		t.Fatal(err)
	}
	if err := d.writeReg(0x66, 9); err != nil {
		t.Fatal(err)
	}
	equalLog(t, f.log, []string{
		"R BF x1", "W BF 10", "R 5A x1", // to bank 1
		"R 5A x1",
		"R BF x1", "W BF 00", "R 81 x1", // back to bank 0
		"W 81 07",
		"R BF x1", "W BF 10", "W 66 09", // bank 1 again
	})
	if len(f.misrouted) != 0 {
		t.Errorf("misrouted accesses: %v", f.misrouted)
	}
	// The AS7341 has no banks.
	g := new7341()
	e := New(g, 0)
	e.variant = VariantAS7341
	_, _ = e.readReg(0x5A)
	if err := e.setRegisterBank(0x5A); err != nil {
		t.Fatal(err)
	}
	equalLog(t, g.log, []string{"R 5A x1"})
}

// The bank of each register: everything below 0x80 is bank 1, 0x80 and above is bank 0.
func TestAS7343BankOfARegister(t *testing.T) {
	for _, c := range []struct {
		reg  byte
		bank uint8
	}{{0x00, 1}, {0x5A, 1}, {0x7F, 1}, {0x80, 0}, {0x81, 0}, {0xBF, 0}, {0xFF, 0}} {
		f := new7343()
		d := New(f, 0)
		d.variant = VariantAS7343
		d.bank = 1 - c.bank // the other bank, so that a switch is needed
		f.space0[0xBF] = byte(d.bank) << 4
		if err := d.setRegisterBank(c.reg); err != nil {
			t.Fatal(err)
		}
		if d.bank != c.bank || chipBank(f) != c.bank {
			t.Errorf("register %#02x: driver bank %d, chip bank %d, want %d", c.reg, d.bank, chipBank(f), c.bank)
		}
	}
}

func TestAS7343DetectionReadsTheIDFromBank1(t *testing.T) {
	f := new7343()
	d := New(f, 0)
	v, err := d.detectVariant()
	if err != nil || v != VariantAS7343 {
		t.Fatalf("detectVariant = %v, %v", v, err)
	}
	equalLog(t, f.log, []string{"R 92 x1", "R BF x1", "W BF 10", "R 5A x1", "R BF x1", "W BF 00"}) // to bank 1, ID, back
}

func dev7343(f *fakeChip, cfg Config) *Device {
	d := New(f, 0)
	d.variant, d.cfg = VariantAS7343, cfg
	return d
}

func TestConfigureAS7343WritesInOrder(t *testing.T) {
	f := new7343()
	d := dev7343(f, noFlicker())
	f.space0[0x80] = 0x63 // some ENABLE bits already set
	f.space0[0xD6] = 0x1F // CFG20: low bits that must survive
	if err := d.configureAS7343(); err != nil {
		t.Fatal(err)
	}
	equalLog(t, f.log, []string{
		"W 81 1D",            // ATIME
		"W D4 57",            // ASTEP low
		"W D5 02",            // ASTEP high
		"W C6 05",            // CFG1 AGAIN
		"R D6 x1", "W D6 7F", // CFG20: auto-SMUX = 3 (18 channels) in bits 6:5
		"R 80 x1", "W 80 23", // flicker detection off: FDEN (bit 6) cleared, the reserved bit 5 as it was
	})
	_ = f
}

func TestConfigureAS7343GainLimit(t *testing.T) {
	cfg := noFlicker()
	cfg.Gain = Gain2048x
	if err := dev7343(new7343(), cfg).configureAS7343(); err != nil {
		t.Errorf("2048x on the AS7343: %v", err)
	}
	cfg.Gain = Gain(13)
	if err := dev7343(new7343(), cfg).configureAS7343(); err != errUnsupportedGain {
		t.Errorf("gain 13: %v, want errUnsupportedGain", err)
	}
}

func TestReadAS7343(t *testing.T) {
	f := new7343()
	d := dev7343(f, noFlicker())
	f.statusExtra = 0x08
	m, err := d.Read()
	if err != nil {
		t.Fatal(err)
	}
	equalLog(t, f.log, []string{
		"R 80 x1", "W 80 02", // spectral on
		"R 90 x1", // STATUS2: AVALID
		"R 95 x36",
		"R 80 x1", "W 80 00", // spectral off
		"R 90 x1", // saturation
	})
	if len(m.Channels) != 18 {
		t.Fatalf("%d channels", len(m.Channels))
	}
	for i, c := range m.Channels {
		if want := uint16(0x0100*(i+1) + i); c != want {
			t.Errorf("channel %d = %#04x, want %#04x (little-endian)", i, c, want)
		}
	}
	if m.Variant != VariantAS7343 || m.Gain != Gain16x || m.IntegrationUs != 50040 || !m.Saturated {
		t.Errorf("measurement = %+v", m)
	}
}

func TestReadAS7343Flicker(t *testing.T) {
	f := new7343()
	cfg := DefaultConfig()
	d := dev7343(f, cfg)
	for _, c := range []struct {
		fd byte
		f  Flicker
	}{
		{0x05, Flicker{Frequency: 100, Raw: 0x05}},
		{0x2A, Flicker{Frequency: 120, Valid: true, Raw: 0x2A}},
		{0x11, Flicker{Saturated: true, Raw: 0x11}},
		{0x01, Flicker{Raw: 0x01}}, // detection bit without its valid pair: no frequency
	} {
		f.fdStatus = c.fd
		m, err := d.Read()
		if err != nil {
			t.Fatal(err)
		}
		if m.Flicker != c.f {
			t.Errorf("FD_STATUS %#02x: %+v, want %+v", c.fd, m.Flicker, c.f)
		}
	}
	// Saturation is bit 4 or bit 3 of STATUS2.
	for _, extra := range []byte{0x10, 0x08} {
		f.statusExtra = extra
		if m, _ := d.Read(); !m.Saturated {
			t.Errorf("STATUS2 extra %#02x: not saturated", extra)
		}
	}
	f.statusExtra = 0
	if m, _ := d.Read(); m.Saturated {
		t.Error("saturated with STATUS2 clear")
	}
}

func TestReadAS7343Errors(t *testing.T) {
	f := new7343()
	d := dev7343(f, noFlicker())
	f.notValid = true
	begin := time.Now()
	if _, err := d.Read(); err == nil || !strings.Contains(err.Error(), "data ready timeout") {
		t.Fatalf("err = %v, want the data ready timeout", err)
	}
	if took := time.Since(begin); took < 190*time.Millisecond || took > 3*time.Second {
		t.Errorf("timed out after %v", took)
	}

	// A fault in the first four transactions (spectral on, status, data) is returned. The trailing
	// ones (spectral off, saturation, flicker) are ignored by the driver.
	for at := 1; at <= 7; at++ {
		f := new7343()
		d := dev7343(f, noFlicker())
		f.err, f.failAt = errBus, at
		_, err := d.Read()
		if at <= 4 { // R 80, W 80, R 90, R 95
			if !errors.Is(err, errBus) {
				t.Errorf("fault at transaction %d: %v, want the bus error", at, err)
			}
		} else if err != nil {
			t.Errorf("fault at trailing transaction %d: %v (the driver ignores these)", at, err)
		}
	}
}

// DEFECT (not fixed, see the ticket report): Configure on an AS7343 leaves the chip in register
// bank 1. detectVariant reads the ID through forceBankAS7343(1), which switches the chip but does not
// record the bank, so the driver believes it is in bank 0 and never switches back. The configuration
// writes to 0x81, 0xD4, ... then go to the wrong bank.
func TestConfigureAS7343ReachesTheConfigRegisters(t *testing.T) {
	f := new7343()
	d := New(f, 0)
	if err := d.Configure(noFlicker()); err != nil {
		t.Fatal(err)
	}
	if d.Variant() != VariantAS7343 {
		t.Fatalf("Variant = %v", d.Variant())
	}
	if len(f.misrouted) != 0 {
		t.Errorf("%d accesses went to the wrong bank: %v", len(f.misrouted), f.misrouted)
	}
	if f.space0[0x81] != 29 || f.space0[0xC6] != 5 {
		t.Errorf("ATIME %d AGAIN %d after Configure, want 29 and 5", f.space0[0x81], f.space0[0xC6])
	}
}

// chipBank is the bank the fake AS7343 is in, from its REG_BANK bit.
func chipBank(f *fakeChip) uint8 {
	if f.bank1() {
		return 1
	}
	return 0
}

// The driver's record of the bank is the chip's bank after every operation, and no access goes to
// a bank that does not hold its register: detection, Configure, Read, Connected and Configure again.
func TestAS7343BankRecordFollowsTheChip(t *testing.T) {
	f := new7343()
	d := New(f, 0)
	check := func(step string) {
		t.Helper()
		if d.bank != chipBank(f) {
			t.Errorf("after %s: the driver records bank %d, the chip is in bank %d", step, d.bank, chipBank(f))
		}
		if len(f.misrouted) != 0 {
			t.Errorf("after %s: misrouted accesses: %v", step, f.misrouted)
		}
	}
	if err := d.Configure(noFlicker()); err != nil {
		t.Fatal(err)
	}
	check("Configure")
	if _, err := d.Read(); err != nil {
		t.Fatal(err)
	}
	check("Read")
	if !d.Connected() {
		t.Fatal("Connected() = false")
	}
	check("Connected")
	if err := d.Configure(noFlicker()); err != nil {
		t.Fatal(err)
	}
	check("Configure again")
	if f.space0[0x81] != 29 || f.space0[0xC6] != 5 {
		t.Errorf("ATIME %d AGAIN %d after Configure again, want 29 and 5", f.space0[0x81], f.space0[0xC6])
	}
}

// Reading the ID while the chip is in bank 1 already switches nothing and leaves it there.
func TestAS7343IDReadFromBank1KeepsBank1(t *testing.T) {
	f := new7343()
	d := New(f, 0)
	d.variant = VariantAS7343
	if _, err := d.readReg(0x5A); err != nil { // bank 1
		t.Fatal(err)
	}
	f.log = nil
	id, err := d.readAS7343ID()
	if err != nil || id != as7343ChipID {
		t.Fatalf("readAS7343ID = %#x, %v", id, err)
	}
	equalLog(t, f.log, []string{"R 5A x1"})
	if d.bank != 1 || chipBank(f) != 1 || len(f.misrouted) != 0 {
		t.Errorf("driver bank %d, chip bank %d, misrouted %v", d.bank, chipBank(f), f.misrouted)
	}
}

// A fault while the ID read switches back is reported, with the driver's record true to the chip.
func TestAS7343IDReadReportsAFaultInSwitchingBack(t *testing.T) {
	for _, at := range []int{4, 5} { // R BF, W BF 00 of the switch back
		f := new7343()
		d := New(f, 0)
		f.err, f.failAt = errBus, at
		if _, err := d.readAS7343ID(); !errors.Is(err, errBus) {
			t.Errorf("fault at transaction %d: %v, want the bus error", at, err)
		}
		if d.bank != chipBank(f) {
			t.Errorf("fault at transaction %d: the driver records bank %d, the chip is in bank %d", at, d.bank, chipBank(f))
		}
	}
}

// A bus fault anywhere in Configure leaves the driver's record of the bank equal to the chip's.
func TestAS7343BankRecordSurvivesBusFaults(t *testing.T) {
	probe := new7343()
	if err := New(probe, 0).Configure(noFlicker()); err != nil {
		t.Fatal(err)
	}
	for at := 1; at <= len(probe.log); at++ {
		f := new7343()
		d := New(f, 0)
		f.err, f.failAt = errBus, at
		if err := d.Configure(noFlicker()); err == nil { // detection reports a fault as an unknown device
			t.Errorf("fault at transaction %d: Configure succeeded", at)
		}
		if d.bank != chipBank(f) {
			t.Errorf("fault at transaction %d: the driver records bank %d, the chip is in bank %d", at, d.bank, chipBank(f))
		}
	}
}

// Flicker detection is FDEN, bit 6 (0x40) of ENABLE (0x80), on the AS7343 as on the AS7341; bit 5 is
// reserved and must not be touched. Sources, all three agreeing: the AS7343 datasheet DS001046 v6-00,
// section 10.2.1, Figure 21 "ENABLE Register (Address 0x80)" (7 reserved, 6 FDEN, 5 reserved,
// 4 SMUXEN, 3 WEN, 2 reserved, 1 SP_EN, 0 PON); Adafruit_AS7343 enableFlickerDetection
// (RegisterBits(enable_reg, 1, 6)); SparkFun's AS7343 library (qwiic_as7343.py kShiftEnableFden = 6,
// sfDevAS7343.h sfe_as7343_reg_enable_t: fden is the 7th bit field).
func TestAS7343FlickerEnableIsBit6(t *testing.T) {
	for _, c := range []struct {
		name   string
		enable bool
		before byte // ENABLE before
		after  byte // ENABLE after
	}{
		{"on", true, 0x03, 0x43},
		{"on, bit 5 as it was", true, 0x23, 0x63},
		{"on, already on", true, 0x43, 0x43},
		{"off", false, 0x43, 0x03},
		{"off, bit 5 as it was", false, 0x63, 0x23},
		{"off, already off", false, 0x03, 0x03},
	} {
		f := new7343()
		cfg := DefaultConfig()
		cfg.FlickerEnable = c.enable
		d := dev7343(f, cfg)
		f.space0[0x80] = c.before
		if err := d.configureFlickerAS7343(); err != nil {
			t.Fatal(err)
		}
		if f.space0[0x80] != c.after {
			t.Errorf("%s: ENABLE %#02x -> %#02x, want %#02x", c.name, c.before, f.space0[0x80], c.after)
		}
		equalLog(t, f.log, []string{"R 80 x1", fmt.Sprintf("W 80 %02X", c.after)})
	}
}

// ---- flicker frequency measurement -----------------------------------------------------------------

func TestMeasureFlickerFrequencyArguments(t *testing.T) {
	d := New(new7341(), 0)
	if _, err := d.MeasureFlickerFrequency(time.Second, 1000); err != errUnknownDevice {
		t.Errorf("unconfigured: %v, want errUnknownDevice", err)
	}
	d.variant = VariantAS7341
	if _, err := d.MeasureFlickerFrequency(5*time.Millisecond, 1000); err == nil {
		t.Error("5 ms at 1 kHz is 5 samples: want a 'too short' error")
	}
}

func TestMeasureFlickerFrequencyReadsTheClearChannel(t *testing.T) {
	// AS7341 clear is channel 8 (the average of the two blocks' 5th values); AS7343 uses channel 0.
	f := new7343()
	d := dev7343(f, noFlicker())
	f.wide[0] = 4000
	got, err := d.MeasureFlickerFrequency(12*time.Millisecond, 1000)
	if err != nil || got != 0 { // a constant signal has no flicker
		t.Errorf("constant signal: %v, %v, want 0, nil", got, err)
	}
	f.err, f.failAt = errBus, 1
	if _, err := d.MeasureFlickerFrequency(12*time.Millisecond, 1000); !errors.Is(err, errBus) {
		t.Errorf("a failing Read: %v", err)
	}
	// An AS7341 read costs two SMUX loads; it still has to work through the same path.
	g := new7341()
	e := New(g, 0)
	if err := e.Configure(noFlicker()); err != nil {
		t.Fatal(err)
	}
	if got, err := e.MeasureFlickerFrequency(12*time.Millisecond, 1000); err != nil || got != 0 {
		t.Errorf("AS7341 constant signal: %v, %v", got, err)
	}
}

func sine(hz, rate float64, n int) []uint16 {
	s := make([]uint16, n)
	for i := range s {
		s[i] = uint16(2000 + 1000*math.Sin(2*math.Pi*hz*float64(i)/rate))
	}
	return s
}

func TestCalculateFrequencyNeedsASignal(t *testing.T) {
	interval := time.Millisecond
	if calculateFrequency(nil, interval) != 0 || calculateFrequency([]uint16{1, 2, 3}, interval) != 0 {
		t.Error("fewer than 4 samples must give 0")
	}
	flat := make([]uint16, 100)
	for i := range flat {
		flat[i] = 2000
	}
	if got := calculateFrequency(flat, interval); got != 0 {
		t.Errorf("a flat signal gave %v Hz", got)
	}
	// Noise inside the 2 % band around the mean does not count as a crossing.
	small := make([]uint16, 100)
	for i := range small {
		small[i] = 2000 + uint16(i%2) // +-1 on 2000: inside 2 % (40)
	}
	if got := calculateFrequency(small, interval); got != 0 {
		t.Errorf("sub-threshold noise gave %v Hz", got)
	}
}

// The flicker ADC (AS7343 datasheet DS001046 v6-00, section 10.2.2 "FD_TIME Register", Equation 3) integrates
// FD_TIME x 2.78 us per sample; the default FD_TIME is 0x167 = 359 (FD_TIME_1 0x67, FD_TIME_2 bits 2:0 = 1),
// so a sample every 0.998 ms, about 1 kHz. That is the rate MeasureFlickerFrequencyQuick uses (200 ms at
// 1000 samples/s, 200 samples). The FIFO (section 10.2.9) holds 256 bytes: 256 samples of 8-bit flicker
// data (FD_FIFO_8b, FIFO_WRITE_FD), or 128 two-byte samples.
const fdInterval = 998 * time.Microsecond // 359 x 2.78 us, rounded

// noisySine is sine(hz, rate, n) with a phase and uniform noise of +-noise added, from a seeded
// xorshift stream, so that the test is the same on every run.
func noisySine(hz, rate float64, n int, phase, amp, noise float64, seed uint32) []uint16 {
	s := make([]uint16, n)
	x := seed
	for i := range s {
		x ^= x << 13
		x ^= x >> 17
		x ^= x << 5
		u := float64(x)/float64(1<<32)*2 - 1 // uniform in [-1, 1)
		s[i] = uint16(2000 + amp*math.Sin(2*math.Pi*hz*float64(i)/rate+phase) + noise*u)
	}
	return s
}

// calculateFrequency finds the frequency of clean sines of 50, 100 and 120 Hz (the mains and its
// second harmonic in 60 Hz countries) at the flicker ADC's rate and over the lengths the driver and the
// FIFO give: 200 samples (MeasureFlickerFrequencyQuick), 256 (the 8-bit FIFO) and 128 (the 16-bit FIFO).
// The result must be within 2 % of the frequency for any phase.
func TestCalculateFrequencyOfASine(t *testing.T) {
	for _, interval := range []time.Duration{time.Millisecond, fdInterval} {
		rate := float64(time.Second) / float64(interval)
		for _, n := range []int{128, 200, 256} {
			for _, hz := range []float64{50, 100, 120} {
				for _, phase := range []float64{0, 0.7, 1.9, 3.1, 5.0} {
					got := calculateFrequency(noisySine(hz, rate, n, phase, 1000, 0, 1), interval)
					if math.Abs(float64(got)-hz) > hz*0.02 {
						t.Errorf("%v Hz, %d samples every %v, phase %v: calculateFrequency = %v", hz, n, interval, phase, got)
					}
				}
			}
		}
	}
}

// With uniform noise of +-200 on a sine of amplitude 1000 (rms signal 707, rms noise 200/sqrt 3 = 115:
// signal to noise 6.1, which is 15.7 dB), 50, 100 and 120 Hz are still found within 2 %, for 20 seeds.
func TestCalculateFrequencyOfANoisySine(t *testing.T) {
	for _, hz := range []float64{50, 100, 120} {
		for seed := uint32(1); seed <= 20; seed++ {
			got := calculateFrequency(noisySine(hz, 1000, 200, 0.3*float64(seed), 1000, 200, seed), time.Millisecond)
			if math.Abs(float64(got)-hz) > hz*0.02 {
				t.Errorf("%v Hz with noise, seed %d: calculateFrequency = %v", hz, seed, got)
			}
		}
	}
}

// A constant signal, and noise with no signal in it, have no frequency; so has a signal that does not
// complete two cycles in the window.
func TestCalculateFrequencyOfNothing(t *testing.T) {
	flat := make([]uint16, 200)
	for i := range flat {
		flat[i] = 2000
	}
	if got := calculateFrequency(flat, time.Millisecond); got != 0 {
		t.Errorf("DC: %v, want 0", got)
	}
	// Noise of +-2 % of the mean, with no signal: below the modulation the detector needs.
	if got := calculateFrequency(noisySine(100, 1000, 200, 0, 0, 40, 7), time.Millisecond); got != 0 {
		t.Errorf("noise only: %v, want 0", got)
	}
	// 10 Hz over 100 ms is one cycle: at most one rising crossing (none from phase 0, which starts at the
	// mean and goes up, so its first high is not a change from low; one from phase pi, which starts going
	// down), so no period.
	for _, phase := range []float64{0, math.Pi} {
		if got := calculateFrequency(noisySine(10, 1000, 100, phase, 1000, 0, 1), time.Millisecond); got != 0 {
			t.Errorf("a single cycle from phase %v: %v, want 0", phase, got)
		}
	}
}

// A 100 Hz signal that rides on a large offset with a small modulation (5 % peak to peak of the mean)
// is still found.
func TestCalculateFrequencyOfASmallModulation(t *testing.T) {
	s := make([]uint16, 200)
	for i := range s {
		s[i] = uint16(20000 + 500*math.Sin(2*math.Pi*100*float64(i)/1000))
	}
	if got := calculateFrequency(s, time.Millisecond); math.Abs(float64(got)-100) > 2 {
		t.Errorf("5 %% modulation: %v, want 100", got)
	}
}

// calculateFrequency allocates nothing (it used to, once it found a crossing).
func TestCalculateFrequencyAllocatesNothing(t *testing.T) {
	for _, hz := range []float64{50, 100, 120} {
		s := sine(hz, 1000, 200)
		if a := testing.AllocsPerRun(20, func() { calculateFrequency(s, time.Millisecond) }); a != 0 {
			t.Errorf("%v Hz: %v allocations per call, want 0", hz, a)
		}
	}
}
