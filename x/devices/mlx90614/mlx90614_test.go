package mlx90614

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/devices"
)

// pecTable is a table-driven CRC-8 (polynomial 0x07), a different algorithm from the driver's bitwise one, so a mistake
// in either shows up as a mismatch between the two.
var pecTable = func() (t [256]byte) {
	for i := range t {
		c := byte(i)
		for range 8 {
			if c&0x80 != 0 {
				c = c<<1 ^ 0x07
			} else {
				c <<= 1
			}
		}
		t[i] = c
	}
	return
}()

func pecOf(b ...byte) (c byte) {
	for _, x := range b {
		c = pecTable[c^x]
	}
	return
}

// readReply is the three bytes a sensor at 7-bit address addr sends for command cmd with word v: LSB, MSB, PEC over
// SA+W, the command, SA+R and the two data bytes (datasheet p. 18).
func readReply(addr, cmd byte, v uint16) [3]byte {
	lo, hi := byte(v), byte(v>>8)
	return [3]byte{lo, hi, pecOf(addr<<1, cmd, addr<<1|1, lo, hi)}
}

type tx struct {
	addr uint16
	w    []byte
	nr   int
}

// fakeSensor is an MLX90614 behind devices.I2C: 32 RAM and 32 EEPROM words. A read word (write [cmd], read 3) returns
// the stored word and its PEC; a write word ([cmd, lo, hi, pec]) is stored only if the PEC is right and, for the EEPROM,
// only if the cell was erased first or is being erased (the datasheet's rule).
type fakeSensor struct {
	addr uint8
	ram  [32]uint16
	ee   [32]uint16

	txs        []tx
	err        error // returned by every transaction when set
	failAt     int   // with err set: fail from the failAt-th transaction on (0: all)
	badPEC     bool  // send a wrong PEC
	ignoreEE   bool  // accept an EEPROM write and keep the old value (a cell that did not store)
	pecRejects int   // writes refused for a wrong PEC
}

func (s *fakeSensor) Tx(addr uint16, w, r []byte) error {
	s.txs = append(s.txs, tx{addr: addr, w: append([]byte(nil), w...), nr: len(r)})
	if s.err != nil && (s.failAt == 0 || len(s.txs) >= s.failAt) {
		return s.err
	}
	if addr != uint16(s.addr) {
		return errors.New("fakeSensor: no ack at address")
	}
	switch {
	case len(w) == 1 && len(r) == 3: // read word
		cmd := w[0]
		var v uint16
		if cmd&0xE0 == cmdEEPROM {
			v = s.ee[cmd&0x1F]
		} else {
			v = s.ram[cmd&0x1F]
		}
		rep := readReply(s.addr, cmd, v)
		if s.badPEC {
			rep[2] ^= 0x55
		}
		copy(r, rep[:])
	case len(w) == 4 && len(r) == 0: // write word
		if pecOf(s.addr<<1, w[0], w[1], w[2]) != w[3] {
			s.pecRejects++
			return errors.New("fakeSensor: write NACKed: PEC")
		}
		if w[0]&0xE0 == cmdEEPROM && !s.ignoreEE {
			s.ee[w[0]&0x1F] = uint16(w[2])<<8 | uint16(w[1])
		}
	default:
		return errors.New("fakeSensor: unsupported transaction")
	}
	return nil
}

func (s *fakeSensor) ReadRegister(addr uint8, reg uint8, buf []byte) error {
	return s.Tx(uint16(addr), []byte{reg}, buf)
}
func (s *fakeSensor) WriteRegister(addr uint8, reg uint8, buf []byte) error {
	return s.Tx(uint16(addr), append([]byte{reg}, buf...), nil)
}

func newFake() (*fakeSensor, *Device) {
	s := &fakeSensor{addr: DefaultAddress}
	return s, New(s, DefaultAddress)
}

// celsius is the datasheet's conversion: the word, divided by 50, less 273.15 (p. 30).
func celsius(w uint16) float64 { return float64(w)/50 - 273.15 }

// noAllocBus answers reads with a table of precomputed replies and never allocates, for the allocation test.
type noAllocBus struct {
	reply [64][3]byte
}

func (b *noAllocBus) Tx(_ uint16, w, r []byte) error {
	if len(r) == 3 {
		copy(r, b.reply[w[0]&0x3F][:])
	}
	return nil
}
func (b *noAllocBus) ReadRegister(uint8, uint8, []byte) error  { return nil }
func (b *noAllocBus) WriteRegister(uint8, uint8, []byte) error { return nil }

// Datasheet p. 20, figure 6: SA 0xB4 W, command 0x07, SA 0xB5 R, LSByte 0xD2, MSByte 0x3A, PEC 0x30: the PEC the
// sensor sends for an object temperature of 0x3AD2 (28.01 C).
func TestCRC8AgainstTheDatasheetExamples(t *testing.T) {
	for _, c := range []struct {
		name string
		in   []byte
		want byte
	}{
		{"read word, figure 6 (p. 20)", []byte{0xB4, 0x07, 0xB5, 0xD2, 0x3A}, 0x30},
		{"write word, figure 7 (p. 20)", []byte{0xB4, 0x22, 0x07, 0xC8}, 0x48},
		{"sleep, figure 8 (p. 20)", []byte{0xB4, 0xFF}, 0xE8},
		{"nothing", nil, 0},
	} {
		if got := crc8(c.in); got != c.want {
			t.Errorf("%s: crc8(% x) = %#02x, want %#02x", c.name, c.in, got, c.want)
		}
	}
}

// The driver's bitwise CRC-8 equals the table-driven one on any input.
func TestCRC8EqualsTheTableCRC(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for range 2000 {
		b := make([]byte, rng.IntN(12))
		for i := range b {
			b[i] = byte(rng.Uint32())
		}
		if got, want := crc8(b), pecOf(b...); got != want {
			t.Fatalf("crc8(% x) = %#02x, table %#02x", b, got, want)
		}
	}
}

// Datasheet p. 20, figure 6: a read of command 0x07 returns [0xD2 0x3A 0x30]; the object temperature is 0x3AD2 = 15058,
// 15058 * 0.02 - 273.15 = 28.01 C.
func TestObjectTemperatureFromTheDatasheetReadWord(t *testing.T) {
	s, d := newFake()
	s.ram[RegTObject1] = 0x3AD2
	got, err := d.Object1()
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(got-28.01) > 1e-9 {
		t.Errorf("Object1 = %v, want 28.01", got)
	}
	if len(s.txs) != 1 || s.txs[0].addr != 0x5A || len(s.txs[0].w) != 1 || s.txs[0].w[0] != 0x07 || s.txs[0].nr != 3 {
		t.Errorf("transactions = %+v, want one write of [0x07] to 0x5A reading 3 bytes", s.txs)
	}
}

// Datasheet p. 30, the object temperature examples, and p. 29, the ambient range limits. The datasheet prints -70.00
// and -69.98 for the first two (its own rounding: 0x27AD = 10157, * 0.02 = 203.14 K = -70.01 C), so those two are
// checked to within 0.011.
func TestTemperatureConversionAtKnownWords(t *testing.T) {
	for _, c := range []struct {
		word      uint16
		want, tol float64
		note      string
	}{
		{0x27AD, -70.00, 0.011, "p. 30 example 1, lowest object temperature"},
		{0x27AE, -69.98, 0.011, "p. 30 example 2"},
		{0x3AF7, 28.75, 0.001, "p. 30 example 3"},
		{0x3AF8, 28.77, 0.001, "p. 30 example 4"},
		{0x7FFF, 382.19, 0.001, "p. 30 example 5, highest object temperature"},
		{0x2DE4, -38.2, 0.011, "p. 29, lowest Ta"},
		{0x4DC4, 125.0, 0.011, "p. 29, highest Ta"},
	} {
		s, d := newFake()
		s.ram[RegTObject1], s.ram[RegTObject2], s.ram[RegTAmbient] = c.word, c.word, c.word
		for name, get := range map[string]func() (float64, error){"Object1": d.Object1, "Object2": d.Object2, "Ambient": d.Ambient} {
			got, err := get()
			if err != nil || math.Abs(got-c.want) > c.tol {
				t.Errorf("%s of %#04x = %v, %v; want %v (%s)", name, c.word, got, err, c.want, c.note)
			}
		}
	}
}

// Every word without the error flag converts as celsius(word), each of the three registers to its own address.
func TestEveryValidWordConverts(t *testing.T) {
	s, d := newFake()
	for w := 0; w+2 <= 0x7FFF; w += 7 { // w+1 and w+2 are also read, and must stay below the error flag
		s.ram[RegTAmbient], s.ram[RegTObject1], s.ram[RegTObject2] = uint16(w), uint16(w)+1, uint16(w)+2
		a, e1 := d.Ambient()
		o1, e2 := d.Object1()
		o2, e3 := d.Object2()
		if e1 != nil || e2 != nil || e3 != nil {
			t.Fatalf("word %#04x: %v %v %v", w, e1, e2, e3)
		}
		if a != celsius(uint16(w)) || o1 != celsius(uint16(w)+1) || o2 != celsius(uint16(w)+2) {
			t.Fatalf("word %#04x: ambient %v object1 %v object2 %v", w, a, o1, o2)
		}
	}
}

// A zero word is a reading (-273.15 C), not an error: the old driver turned it into NaN, because it also returned 0 on a bus error.
func TestZeroWordIsAReading(t *testing.T) {
	s, d := newFake()
	got, err := d.Object1()
	if err != nil || got != -273.15 {
		t.Errorf("Object1 of 0x0000 = %v, %v; want -273.15, nil", got, err)
	}
	_ = s
}

func TestTemperatureRefusesOtherRegisters(t *testing.T) {
	s, d := newFake()
	for _, reg := range []uint8{0x00, 0x04, 0x05, 0x09, 0x1F, 0x24, 0xFF} {
		if _, err := d.Temperature(reg); !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("Temperature(%#02x) error = %v, want devices.ErrInvalidValue", reg, err)
		}
	}
	if len(s.txs) != 0 {
		t.Errorf("a refused register touched the bus: %+v", s.txs)
	}
	for _, reg := range []uint8{RegTAmbient, RegTObject1, RegTObject2} {
		if _, err := d.Temperature(reg); err != nil {
			t.Errorf("Temperature(%#02x): %v", reg, err)
		}
	}
}

func TestBusErrorIsReturned(t *testing.T) {
	boom := errors.New("bus: arbitration lost")
	s, d := newFake()
	s.err = boom
	for name, get := range map[string]func() (float64, error){"Ambient": d.Ambient, "Object1": d.Object1, "Object2": d.Object2, "Emissivity": d.Emissivity} {
		if v, err := get(); !errors.Is(err, boom) || v != 0 {
			t.Errorf("%s with a failing bus = %v, %v; want 0 and the bus error", name, v, err)
		}
	}
	if _, err := d.ID(); !errors.Is(err, boom) {
		t.Errorf("ID with a failing bus: %v", err)
	}
}

func TestBadPECIsAnError(t *testing.T) {
	s, d := newFake()
	s.ram[RegTObject1] = 0x3AD2
	s.ee[EEPROMEmissivity] = 0xFFFF
	s.badPEC = true
	for name, get := range map[string]func() (float64, error){"Ambient": d.Ambient, "Object1": d.Object1, "Object2": d.Object2, "Emissivity": d.Emissivity} {
		v, err := get()
		if !errors.Is(err, ErrPEC) || !errors.Is(err, devices.ErrInvalidResponse) || v != 0 {
			t.Errorf("%s with a bad PEC = %v, %v; want 0 and ErrPEC (matching devices.ErrInvalidResponse)", name, v, err)
		}
	}
	if _, err := d.ID(); !errors.Is(err, ErrPEC) {
		t.Errorf("ID with a bad PEC: %v", err)
	}
}

// A PEC computed without the address byte, or with the address unshifted, is not the sensor's: the old driver's write PEC was
// over the unshifted address, and datasheet figure 7 gives 0x48 for the shifted one.
func TestPECCoversTheShiftedAddress(t *testing.T) {
	s, d := newFake()
	if err := d.write(cmdEEPROM|0x02, 0xC807); err != nil {
		t.Fatal(err)
	}
	if got := s.txs[0].w; len(got) != 4 || got[0] != 0x22 || got[1] != 0x07 || got[2] != 0xC8 || got[3] != 0x48 {
		t.Errorf("write of 0xC807 to EEPROM 0x02 sent % x, want 22 07 c8 48 (datasheet figure 7, p. 20)", got)
	}
	if wrong := crc8([]byte{0x5A, 0x22, 0x07, 0xC8}); wrong == 0x48 {
		t.Errorf("the unshifted address gives the same PEC; this test cannot tell them apart")
	}
	other := &fakeSensor{addr: 0x2B}
	dd := New(other, 0x2B)
	other.ram[RegTObject1] = 0x3AF7
	if v, err := dd.Object1(); err != nil || math.Abs(v-28.75) > 1e-9 {
		t.Errorf("a sensor at 0x2B: Object1 = %v, %v", v, err)
	}
}

func TestErrorFlagIsAnError(t *testing.T) {
	for _, word := range []uint16{0x8000, 0x8001, 0x9234, 0xFFFF} {
		s, d := newFake()
		s.ram[RegTAmbient], s.ram[RegTObject1], s.ram[RegTObject2] = word, word, word
		for name, get := range map[string]func() (float64, error){"Ambient": d.Ambient, "Object1": d.Object1, "Object2": d.Object2} {
			v, err := get()
			if !errors.Is(err, ErrFlag) || !errors.Is(err, devices.ErrInvalidResponse) || v != 0 {
				t.Errorf("%s of %#04x = %v, %v; want 0 and ErrFlag", name, word, v, err)
			}
		}
	}
	s, d := newFake()
	s.ram[RegTObject1] = 0x7FFF
	if _, err := d.Object1(); err != nil {
		t.Errorf("0x7FFF, the highest valid word, is an error: %v", err)
	}
}

func TestID(t *testing.T) {
	s, d := newFake()
	s.ee[0x1C], s.ee[0x1D], s.ee[0x1E], s.ee[0x1F] = 0x1234, 0xABCD, 0x0000, 0xFFFF
	got, err := d.ID()
	if err != nil || got != [4]uint16{0x1234, 0xABCD, 0x0000, 0xFFFF} {
		t.Errorf("ID = %#04x, %v", got, err)
	}
	if len(s.txs) != 4 {
		t.Errorf("ID made %d transactions, want 4", len(s.txs))
	}
	for i, tr := range s.txs {
		if tr.w[0] != 0x3C+byte(i) {
			t.Errorf("ID read %d used command %#02x, want %#02x (EEPROM 0x1C+%d)", i, tr.w[0], 0x3C+byte(i), i)
		}
	}
	// A failure on the third word is an error, not three good words and a zero.
	s2, d2 := newFake()
	s2.err, s2.failAt = errors.New("bus: nack"), 3
	if got, err := d2.ID(); err == nil {
		t.Errorf("ID with the third read failing = %#04x, nil", got)
	}
}

func TestEmissivityRead(t *testing.T) {
	s, d := newFake()
	for _, c := range []struct {
		word uint16
		want float64
	}{{0xFFFF, 1}, {0x8000, 32768.0 / 65535}, {6554, 6554.0 / 65535}, {0, 0}} {
		s.ee[EEPROMEmissivity] = c.word
		if got, err := d.Emissivity(); err != nil || math.Abs(got-c.want) > 1e-12 {
			t.Errorf("Emissivity of %#04x = %v, %v; want %v", c.word, got, err, c.want)
		}
	}
	if len(s.txs) == 0 || s.txs[0].w[0] != 0x24 {
		t.Errorf("Emissivity read transactions %+v, want a first command of 0x24 (EEPROM 0x04)", s.txs)
	}
}

// Datasheet p. 13: the stored value is round(65535 * e). The old driver truncated 0xFFFF * e, so 0.97 stored 63568
// where the datasheet gives 63569.
func TestConfigureStoresTheRoundedValueInTheDatasheetSequence(t *testing.T) {
	for _, c := range []struct {
		e    float64
		want uint16
	}{{1.0, 0xFFFF}, {0.1, 6554}, {0.8, 52428}, {0.95, 62258}, {0.97, 63569}} {
		s, d := newFake()
		start := time.Now()
		if err := d.Configure(c.e); err != nil {
			t.Fatalf("Configure(%v): %v", c.e, err)
		}
		if took := time.Since(start); took < 20*time.Millisecond {
			t.Errorf("Configure(%v) took %v, want at least 2 x 10 ms of EEPROM waits (p. 16)", c.e, took)
		}
		if s.ee[EEPROMEmissivity] != c.want {
			t.Errorf("Configure(%v) stored %d, want %d", c.e, s.ee[EEPROMEmissivity], c.want)
		}
		// write 0, read back, write the value, read back (p. 16).
		if len(s.txs) != 4 || len(s.txs[0].w) != 4 || len(s.txs[1].w) != 1 || len(s.txs[2].w) != 4 || len(s.txs[3].w) != 1 {
			t.Fatalf("Configure(%v) made %d transactions %+v, want write, read, write, read", c.e, len(s.txs), s.txs)
		}
		if s.txs[0].w[0] != 0x24 || s.txs[0].w[1] != 0 || s.txs[0].w[2] != 0 {
			t.Errorf("the erase was % x, want a write of 0x0000 to command 0x24", s.txs[0].w)
		}
		if got, err := d.Emissivity(); err != nil || math.Abs(got-float64(c.want)/65535) > 1e-12 {
			t.Errorf("Emissivity after Configure(%v) = %v, %v", c.e, got, err)
		}
	}
}

// Every write carries the right PEC: the fake refuses one with a wrong PEC.
func TestConfigureWritesAreAcceptedByTheSensor(t *testing.T) {
	s, d := newFake()
	if err := d.Configure(0.9); err != nil {
		t.Fatal(err)
	}
	if s.pecRejects != 0 {
		t.Errorf("the sensor refused %d writes for their PEC", s.pecRejects)
	}
}

// Outside 0.1 to 1.0 (and NaN) is refused before any transaction; the old driver clamped 1.5 to 1 and stored 0 for 0 or a negative.
func TestConfigureRefusesInvalidEmissivityWithoutTouchingTheBus(t *testing.T) {
	for _, e := range []float64{0, 0.05, 0.0999, -0.5, 1.0001, 1.5, 100, math.NaN(), math.Inf(1), math.Inf(-1)} {
		s, d := newFake()
		if err := d.Configure(e); !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("Configure(%v) = %v, want devices.ErrInvalidValue", e, err)
		}
		if len(s.txs) != 0 {
			t.Errorf("Configure(%v) touched the bus: %+v", e, s.txs)
		}
	}
}

func TestConfigureReturnsBusErrors(t *testing.T) {
	boom := errors.New("bus: nack")
	for failAt := 1; failAt <= 4; failAt++ {
		s, d := newFake()
		s.err, s.failAt = boom, failAt
		if err := d.Configure(0.9); !errors.Is(err, boom) {
			t.Errorf("Configure with transaction %d failing = %v, want the bus error (the old driver ignored it)", failAt, err)
		}
	}
}

// A cell that keeps its old value reads back as it was: ErrNotStored, after the second write.
func TestConfigureDetectsAnEmissivityThatWasNotStored(t *testing.T) {
	s, d := newFake()
	s.ee[EEPROMEmissivity] = 0xFFFF
	s.ignoreEE = true
	err := d.Configure(0.9)
	if !errors.Is(err, ErrNotStored) || !errors.Is(err, devices.ErrInvalidResponse) {
		t.Errorf("Configure on a cell that does not store = %v, want ErrNotStored", err)
	}
}

func TestConfigureReturnsAPECErrorOnReadBack(t *testing.T) {
	s, d := newFake()
	s.badPEC = true
	if err := d.Configure(0.9); !errors.Is(err, ErrPEC) {
		t.Errorf("Configure with a bad PEC on the read back = %v, want ErrPEC", err)
	}
}

// No allocation per read: the transaction buffers belong to the Device.
func TestReadsAllocateNothing(t *testing.T) {
	b := &noAllocBus{}
	for _, reg := range []byte{RegTAmbient, RegTObject1, RegTObject2, 0x20 | EEPROMEmissivity, 0x3C, 0x3D, 0x3E, 0x3F} {
		b.reply[reg&0x3F] = readReply(DefaultAddress, reg, 0x3AD2)
	}
	d := New(b, DefaultAddress)
	for name, f := range map[string]func(){
		"Ambient":     func() { _, _ = d.Ambient() },
		"Object1":     func() { _, _ = d.Object1() },
		"Object2":     func() { _, _ = d.Object2() },
		"Temperature": func() { _, _ = d.Temperature(RegTObject1) },
		"Emissivity":  func() { _, _ = d.Emissivity() },
		"ID":          func() { _, _ = d.ID() },
	} {
		if n := testing.AllocsPerRun(100, f); n != 0 {
			t.Errorf("%s: %v allocations per read, want 0", name, n)
		}
	}
	if v, err := d.Object1(); err != nil || math.Abs(v-28.01) > 1e-9 {
		t.Errorf("the allocation bus does not answer correctly: %v, %v", v, err)
	}
}

// New records its arguments and touches no hardware.
func TestNewTouchesNothing(t *testing.T) {
	s := &fakeSensor{addr: DefaultAddress}
	_ = New(s, DefaultAddress)
	if len(s.txs) != 0 {
		t.Errorf("New made %d transactions", len(s.txs))
	}
}
