package devices

import "testing"

// The tests below run the RP2040 PIO programs on a small interpreter that
// implements only the instructions the programs use (jmp x--, in, out, set,
// mov y,y as nop), side-set and delay cycles, and 32-bit autopull/autopush.
// They check the pin waveform against the I2S timing rules, not the register
// writes of the driver.

// pioSim is a one-state-machine interpreter. One call to tick is one PIO clock.
type pioSim struct {
	prog                []uint16
	wrapBottom, wrapTop int
	sideBits            uint // number of side-set bits (no optional, no pindirs)
	sideOut             func(side uint32)
	outPin              func(bit uint32)
	setPin              func(v uint32) // set pins
	inPin               func() uint32
	pull                func() uint32 // next TX FIFO word
	push                func(w uint32)

	pc, delay int
	x         uint32
	osr, isr  uint32
	osrCount  int // bits left in the OSR
	isrCount  int // bits shifted into the ISR
}

func (s *pioSim) tick() {
	if s.delay > 0 {
		s.delay--
		return
	}
	ins := s.prog[s.pc]
	field := uint32(ins>>8) & 0x1F
	delayBits := 5 - s.sideBits
	side := field >> delayBits
	s.delay = int(field & (1<<delayBits - 1))
	if s.sideBits > 0 {
		s.sideOut(side)
	}
	next := s.pc + 1
	switch ins >> 13 {
	case 0: // jmp
		cond := (ins >> 5) & 7
		addr := int(ins & 0x1F)
		switch cond {
		case 0:
			next = addr
		case 2: // x--
			if s.x != 0 {
				next = addr
			}
			s.x--
		default:
			panic("jmp condition not supported by the test interpreter")
		}
	case 2: // in
		if (ins>>5)&7 != 0 {
			panic("in source not supported")
		}
		n := int(ins & 0x1F)
		if n != 1 {
			panic("in count not supported")
		}
		s.isr = s.isr<<1 | s.inPin()&1
		s.isrCount++
		if s.isrCount == 32 {
			s.push(s.isr)
			s.isr, s.isrCount = 0, 0
		}
	case 3: // out
		if (ins>>5)&7 != 0 || ins&0x1F != 1 {
			panic("out form not supported")
		}
		if s.osrCount == 0 {
			s.osr = s.pull()
			s.osrCount = 32
		}
		s.outPin(s.osr >> 31)
		s.osr <<= 1
		s.osrCount--
	case 5: // mov y,y (nop)
		if ins&0xFF != 0x42 {
			panic("mov form not supported")
		}
	case 7: // set pins or set x
		switch (ins >> 5) & 7 {
		case 0:
			s.setPin(uint32(ins & 0x1F))
		case 1:
			s.x = uint32(ins & 0x1F)
		default:
			panic("set destination not supported")
		}
	default:
		panic("instruction not supported")
	}
	if next > s.wrapTop || (s.pc == s.wrapTop && next == s.pc+1) {
		next = s.wrapBottom
	}
	s.pc = next
}

func TestI2SPIOEncodingsMatchTheInstructionSet(t *testing.T) {
	// Values from the RP2040 datasheet instruction encodings.
	if got := pioNop(); got != 0xA042 {
		t.Errorf("nop = %#04x, want 0xA042 (mov y, y)", got)
	}
	if got := pioOutPins(1); got != 0x6001 {
		t.Errorf("out pins, 1 = %#04x, want 0x6001", got)
	}
	if got := pioInPins(1); got != 0x4001 {
		t.Errorf("in pins, 1 = %#04x, want 0x4001", got)
	}
	if got := pioJmpXDec(12); got != 0x004C {
		t.Errorf("jmp x--, 12 = %#04x, want 0x004C", got)
	}
	if got := pioSetX(29); got != 0xE03D {
		t.Errorf("set x, 29 = %#04x, want 0xE03D", got)
	}
	if got := pioSetPindirs(0x1F); got != 0xE09F {
		t.Errorf("set pindirs, 31 = %#04x, want 0xE09F", got)
	}
	if got := pioJmp(5); got != 0x0005 {
		t.Errorf("jmp 5 = %#04x, want 0x0005", got)
	}
	// Two side-set bits leave 3 delay bits: side in bits 12:11, delay in 10:8.
	if got := pioWithSide2(pioNop(), 0b10, 3); got != 0xA042|0b10<<11|3<<8 {
		t.Errorf("side-set 2 encoding = %#04x", got)
	}
	// One side-set bit leaves 4 delay bits: side in bit 12, delay in 11:8.
	if got := pioWithSide1(pioNop(), 1, 0); got != 0xA042|1<<12 {
		t.Errorf("side-set 1 encoding = %#04x", got)
	}
}

type i2sTrace struct {
	bck, lrck, dout []uint8
	rx              []uint32
}

// runI2S runs the data program for the given number of ticks. TX words come
// from txWord(i). A model ADC slaves to BCK and LRCK and answers DIN after
// prop ticks; the pad input reaches the state machine through a 2-tick
// synchroniser, as on the chip.
func runI2S(ticks int, txWord func(i int) uint32, adcWord func(right bool, i int) uint32, prop int) i2sTrace {
	prog := i2sPIOData()
	var tr i2sTrace
	var bck, lrck, dout uint8
	din := make([]uint8, ticks+8)
	txIdx := 0

	// ADC model state
	prevBCK, prevWS := uint8(0), uint8(0)
	loadNext := false
	bitIdx := -1
	var cur uint32
	leftIdx, rightIdx := 0, 0
	var dinNow uint8

	sim := &pioSim{
		prog:       prog[:],
		wrapBottom: i2sDataWrapBottom,
		wrapTop:    i2sDataWrapTop,
		sideBits:   2,
		sideOut:    func(side uint32) { bck, lrck = uint8(side&1), uint8(side>>1&1) },
		outPin:     func(bit uint32) { dout = uint8(bit) },
		pull:       func() uint32 { w := txWord(txIdx); txIdx++; return w },
		push:       func(w uint32) { tr.rx = append(tr.rx, w) },
	}
	var t int
	sim.inPin = func() uint32 {
		if t-2 < 0 {
			return 0
		}
		return uint32(din[t-2])
	}
	sim.x = i2sInitialX
	for t = 0; t < ticks; t++ {
		sim.tick()
		tr.bck = append(tr.bck, bck)
		tr.lrck = append(tr.lrck, lrck)
		tr.dout = append(tr.dout, dout)
		// ADC: acts on the falling edge of BCK.
		if prevBCK == 1 && bck == 0 {
			if loadNext {
				if lrck == 0 {
					cur = adcWord(false, leftIdx)
					leftIdx++
				} else {
					cur = adcWord(true, rightIdx)
					rightIdx++
				}
				bitIdx = 31
				loadNext = false
			}
			if bitIdx >= 0 {
				dinNow = uint8(cur>>uint(bitIdx)) & 1
				bitIdx--
			} else {
				dinNow = 0
			}
			if lrck != prevWS {
				loadNext = true
				prevWS = lrck
			}
			if t+prop < len(din) {
				for k := t + prop; k < len(din); k++ {
					din[k] = dinNow
				}
			}
		}
		prevBCK = bck
	}
	return tr
}

const i2sTestFrames = 6

func TestI2SPIOClocksFollowTheStandardFrame(t *testing.T) {
	const frameTicks = 512 // 64 BCK periods of 8 ticks
	tr := runI2S(i2sTestFrames*frameTicks, func(i int) uint32 { return uint32(i) }, func(bool, int) uint32 { return 0 }, 1)

	// BCK: 8-tick period, 4 high and 4 low, from the first tick.
	for i, v := range tr.bck {
		want := uint8(1)
		if i%8 < 4 {
			want = 0
		}
		if v != want {
			t.Fatalf("BCK tick %d = %d, want %d (period 8, low first)", i, v, want)
		}
	}
	// LRCK: low for BCK periods 63,0..30 and high for 31..62; every change
	// lands on a BCK falling edge (tick divisible by 8).
	for i := 1; i < len(tr.lrck); i++ {
		if tr.lrck[i] != tr.lrck[i-1] && i%8 != 0 {
			t.Fatalf("LRCK changes at tick %d, not on a BCK falling edge", i)
		}
	}
	for frame := range i2sTestFrames {
		for k := range 64 {
			want := uint8(0)
			if k >= 31 && k <= 62 {
				want = 1
			}
			if got := tr.lrck[frame*frameTicks+k*8]; got != want {
				t.Fatalf("frame %d BCK period %d: LRCK = %d, want %d", frame, k, got, want)
			}
		}
	}
}

func TestI2SPIOTransmitsWordsMSBFirstOneBitAfterLRCK(t *testing.T) {
	const frameTicks = 512
	txWord := func(i int) uint32 {
		if i%2 == 0 {
			return 0x80000001 + uint32(i/2)<<8 // left words
		}
		return 0x7FFFFF00 - uint32(i/2)<<8 // right words
	}
	tr := runI2S(i2sTestFrames*frameTicks, txWord, func(bool, int) uint32 { return 0 }, 1)

	// Decode DOUT as an I2S receiver: sample on BCK rising edges; a word
	// starts on the rising edge after LRCK was seen to change.
	type word struct {
		right bool
		bits  uint32
	}
	var got []word
	var cur word
	n := 0
	pending := false
	prevWS := tr.lrck[0]
	for i := 1; i < len(tr.bck); i++ {
		if !(tr.bck[i-1] == 0 && tr.bck[i] == 1) {
			continue
		}
		if pending {
			cur.bits = cur.bits<<1 | uint32(tr.dout[i])
			n++
			if n == 32 {
				got = append(got, cur)
				pending = false
			}
		}
		if tr.lrck[i] != prevWS && !pending {
			pending, n = true, 0
			cur = word{right: tr.lrck[i] == 1}
		}
		prevWS = tr.lrck[i]
	}
	if len(got) < 2*(i2sTestFrames-1) {
		t.Fatalf("decoded %d words, want at least %d", len(got), 2*(i2sTestFrames-1))
	}
	// The first left word has no preceding LRCK edge, so decoding starts at
	// the right word of frame 0 (TX word index 1).
	for j, w := range got {
		idx := j + 1
		if w.right != (idx%2 == 1) {
			t.Fatalf("decoded word %d on the wrong channel (right=%v)", j, w.right)
		}
		if want := txWord(idx); w.bits != want {
			t.Fatalf("decoded word %d = %#08x, want TX word %d = %#08x", j, w.bits, idx, want)
		}
	}
}

func TestI2SPIOReceivesLeftThenRightWithAnyConverterDelay(t *testing.T) {
	const frameTicks = 512
	adcWord := func(right bool, i int) uint32 {
		if right {
			return 0x500000 + uint32(i)*0x101 // 24-bit, MSB first, zero after data
		}
		return 0xA00000 + uint32(i)*0x203
	}
	// The ADC sends 24 data bits then zeros: shift into the top of the slot.
	slot := func(right bool, i int) uint32 { return adcWord(right, i) << 8 }

	for prop := range 4 {
		tr := runI2S(i2sTestFrames*frameTicks, func(int) uint32 { return 0 }, slot, prop)
		if len(tr.rx) < 2*(i2sTestFrames-1) {
			t.Fatalf("prop %d: received %d words, want at least %d", prop, len(tr.rx), 2*(i2sTestFrames-1))
		}
		// Frame 0 has no LRCK edge before its left word, so the converter
		// sends nothing for it; its right word is right[0]. From frame 1 on:
		// left[f-1], right[f].
		if tr.rx[0] != 0 {
			t.Errorf("prop %d: frame 0 left = %#08x, want 0", prop, tr.rx[0])
		}
		if want := slot(true, 0); tr.rx[1] != want {
			t.Errorf("prop %d: frame 0 right = %#08x, want %#08x", prop, tr.rx[1], want)
		}
		for f := 1; f < i2sTestFrames-1; f++ {
			if want := slot(false, f-1); tr.rx[2*f] != want {
				t.Errorf("prop %d: frame %d left = %#08x, want %#08x", prop, f, tr.rx[2*f], want)
			}
			if want := slot(true, f); tr.rx[2*f+1] != want {
				t.Errorf("prop %d: frame %d right = %#08x, want %#08x", prop, f, tr.rx[2*f+1], want)
			}
		}
	}
}

func TestI2SPIOMCLKToggles256FsFromTheSameClock(t *testing.T) {
	prog := i2sPIOMCLK()
	var pin uint8
	var seq []uint8
	sim := &pioSim{
		prog:       prog[:],
		wrapBottom: 0,
		wrapTop:    1,
		sideBits:   1,
		sideOut:    func(side uint32) { pin = uint8(side) },
	}
	for range 16 {
		sim.tick()
		seq = append(seq, pin)
	}
	for i, v := range seq {
		if want := uint8(1 - i%2); v != want {
			t.Fatalf("MCLK tick %d = %d, want %d (one period per two ticks)", i, v, want)
		}
	}
}

func TestI2SPIOFSYNCIsATwoLRCKPulseRisingOneBCKAfterEachLRCKEdgeFromTheSameStart(t *testing.T) {
	data, fs := i2sPIOData(), i2sPIOFSYNC()
	var bck, lrck, fsync uint8
	ds := &pioSim{
		prog: data[:], wrapBottom: i2sDataWrapBottom, wrapTop: i2sDataWrapTop, sideBits: 2,
		sideOut: func(side uint32) { bck, lrck = uint8(side&1), uint8(side>>1&1) },
		outPin:  func(uint32) {},
		pull:    func() uint32 { return 0 },
		push:    func(uint32) {},
		inPin:   func() uint32 { return 0 },
	}
	ds.x = i2sInitialX
	prog := make([]uint16, i2sFSYNCOrigin+i2sFSYNCLen)
	copy(prog[i2sFSYNCOrigin:], fs[:])
	fsm := &pioSim{
		prog: prog, pc: i2sFSYNCOrigin, wrapBottom: i2sFSYNCOrigin, wrapTop: i2sFSYNCOrigin + i2sFSYNCLen - 1,
		setPin: func(v uint32) { fsync = uint8(v) },
	}
	fsm.x = i2sFSYNCInitialX
	const frames = 4
	var lr, fsy, bk []uint8
	for range frames * 512 {
		ds.tick()
		fsm.tick()
		lr, fsy, bk = append(lr, lrck), append(fsy, fsync), append(bk, bck)
	}
	var rises, falls []int
	if fsy[0] == 1 { // high from the very first clock: the start is a rising edge
		rises = append(rises, 0)
	}
	for i := 1; i < len(fsy); i++ {
		switch {
		case fsy[i-1] == 0 && fsy[i] == 1:
			rises = append(rises, i)
		case fsy[i-1] == 1 && fsy[i] == 0:
			falls = append(falls, i)
		}
	}
	// A pulse every 256 clocks (32 BCK = half a frame, twice the LRCK rate), 192 clocks high.
	if len(rises) != frames*2-1 && len(rises) != frames*2 {
		t.Fatalf("%d rising edges in %d frames, want two a frame: %v", len(rises), frames, rises)
	}
	for k := 1; k < len(rises); k++ {
		if rises[k]-rises[k-1] != 256 {
			t.Errorf("rising edges %d clocks apart, want 256", rises[k]-rises[k-1])
		}
	}
	for k := 0; k < len(falls) && k < len(rises); k++ {
		if falls[k]-rises[k] != 192 {
			t.Errorf("FSYNC high for %d clocks, want 192 (24 BCK)", falls[k]-rises[k])
		}
	}
	// One BCK (8 clocks) after each LRCK edge, within the 16 BCK the ADC allows.
	for _, r := range rises[1:] { // the first pulse starts the run: no LRCK edge before it
		d := -1
		for j := r; j >= 1 && j > r-130; j-- {
			if lr[j] != lr[j-1] {
				d = r - j
				break
			}
		}
		if d < 8 || d > 16*8 {
			t.Errorf("FSYNC rises %d clocks after the LRCK edge, want 8 (one BCK) and at most 128", d)
		}
	}
}
