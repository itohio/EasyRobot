package i2s

import "testing"

// The tests below run the RP2040 PIO programs on a small interpreter that
// implements only the instructions the programs use (jmp x--, in, out, set,
// mov y,y as nop, mov osr,null), side-set and delay cycles, and 32-bit
// autopull/autopush. They check the pin waveform against the I2S timing rules,
// not the register writes of the driver.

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
	osrCount  int // bits shifted out of the OSR: 32 is empty
	isrCount  int // bits shifted into the ISR
}

// exec runs one instruction at once, as a write to the SMx_INSTR register does while the machine is stopped.
func (s *pioSim) exec(ins uint16) {
	prog, pc, delay, bottom, top := s.prog, s.pc, s.delay, s.wrapBottom, s.wrapTop
	s.prog, s.pc, s.delay, s.wrapBottom, s.wrapTop = []uint16{ins}, 0, 0, 0, 0
	s.tick()
	s.prog, s.pc, s.delay, s.wrapBottom, s.wrapTop = prog, pc, delay, bottom, top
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
		n := int(ins & 0x1F)
		switch (ins >> 5) & 7 {
		case 0: // pins
			if n != 1 {
				panic("in count not supported")
			}
			s.isr = s.isr<<1 | s.inPin()&1
			s.isrCount++
		case 3: // null, 32 bits
			if n != 0 {
				panic("in null count not supported")
			}
			s.isr, s.isrCount = 0, 32
		default:
			panic("in source not supported")
		}
		if s.isrCount == 32 {
			s.push(s.isr)
			s.isr, s.isrCount = 0, 0
		}
	case 3: // out
		dest, n := (ins>>5)&7, int(ins&0x1F)
		if n != 1 || (dest != 0 && dest != 3) {
			panic("out form not supported")
		}
		if s.osrCount == 32 {
			s.osr = s.pull()
			s.osrCount = 0
		}
		if dest == 0 {
			s.outPin(s.osr >> 31)
		}
		s.osr <<= 1
		s.osrCount++
	case 5: // mov
		switch ins & 0xFF {
		case 0x42: // mov y,y (nop)
		case 0xE3: // mov osr,null: empty OSR, counter reset to "full"
			s.osr, s.osrCount = 0, 0
		default:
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

func TestPIOEncodingsMatchTheInstructionSet(t *testing.T) {
	// Values from the RP2040 datasheet instruction encodings.
	for _, c := range []struct {
		name      string
		got, want uint16
	}{
		{"nop = mov y, y", pioNop(), 0xA042},
		{"out pins, 1", pioOutPins(1), 0x6001},
		{"out null, 1", pioOutNull(1), 0x6061},
		{"in pins, 1", pioInPins(1), 0x4001},
		{"in null, 32", pioInNull(0), 0x4060},
		{"mov osr, null", pioMovOSRNull(), 0xA0E3},
		{"jmp x--, 12", pioJmpXDec(12), 0x004C},
		{"set x, 29", pioSetX(29), 0xE03D},
		{"set pindirs, 31", pioSetPindirs(0x1F), 0xE09F},
		{"jmp 5", pioJmp(5), 0x0005},
		// Two side-set bits leave 3 delay bits: side in bits 12:11, delay in 10:8.
		{"side-set 2 encoding", pioWithSide2(pioNop(), 0b10, 3), 0xA042 | 0b10<<11 | 3<<8},
		// One side-set bit leaves 4 delay bits: side in bit 12, delay in 11:8.
		{"side-set 1 encoding", pioWithSide1(pioNop(), 1, 0), 0xA042 | 1<<12},
	} {
		if c.got != c.want {
			t.Errorf("%s = %#04x, want %#04x", c.name, c.got, c.want)
		}
	}
}

type i2sTrace struct {
	bck, lrck, dout []uint8
	rx              []uint32
}

// runI2S runs the data program for the given number of ticks, after the preloads for the two formats. TX words come
// from txWord(i). A model ADC of format rxFmt slaves to BCK and LRCK and answers DIN after prop ticks; the pad input
// reaches the state machine through a 2-tick synchroniser, as on the chip.
func runI2S(ticks int, txWord func(i int) uint32, adcWord func(right bool, i int) uint32, prop int, rxFmt, txFmt Format) i2sTrace {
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
	load := func(right bool) {
		if right {
			cur = adcWord(true, rightIdx)
			rightIdx++
		} else {
			cur = adcWord(false, leftIdx)
			leftIdx++
		}
		bitIdx = 31
	}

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
	sim.osrCount = 32 // the state machine is restarted: the OSR is empty
	sim.x = i2sInitialX
	for _, ins := range i2sRXPreload(rxFmt) {
		sim.exec(ins)
	}
	for _, ins := range i2sTXPreload(txFmt) {
		sim.exec(ins)
	}
	for t = 0; t < ticks; t++ {
		sim.tick()
		tr.bck = append(tr.bck, bck)
		tr.lrck = append(tr.lrck, lrck)
		tr.dout = append(tr.dout, dout)
		// ADC: acts on the falling edge of BCK.
		if prevBCK == 1 && bck == 0 {
			changed := lrck != prevWS
			prevWS = lrck
			switch {
			case rxFmt == LeftJustified && changed:
				load(lrck == 0) // LRCK high is left
			case rxFmt == Philips && loadNext:
				load(lrck == 1) // LRCK low is left
				loadNext = false
			}
			if rxFmt == Philips && changed {
				loadNext = true
			}
			if bitIdx >= 0 {
				dinNow = uint8(cur>>uint(bitIdx)) & 1
				bitIdx--
			} else {
				dinNow = 0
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

func TestPIOClocksFollowTheStandardFrame(t *testing.T) {
	const frameTicks = 512 // 64 BCK periods of 8 ticks
	tr := runI2S(i2sTestFrames*frameTicks, func(i int) uint32 { return uint32(i) }, func(bool, int) uint32 { return 0 }, 1, Philips, Philips)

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

// txDecoded decodes DOUT as a receiver of format f would: sample on BCK rising edges; a word starts on the rising edge after
// LRCK was seen to change (Philips: its first bit is the next rising edge, one BCK after the edge; left-justified: it is that
// edge itself). It returns the words and which of them are the right channel.
func txDecoded(tr i2sTrace, f Format) (words []uint32, right []bool) {
	var cur uint32
	var curRight bool
	n := 0
	pending := false
	prevWS := tr.lrck[0]
	for i := 1; i < len(tr.bck); i++ {
		if !(tr.bck[i-1] == 0 && tr.bck[i] == 1) {
			continue
		}
		moved := tr.lrck[i] != prevWS
		if moved && f == LeftJustified && !pending {
			pending, n, cur = true, 0, 0
			curRight = tr.lrck[i] == 0 // LRCK high is left
		}
		if pending {
			cur = cur<<1 | uint32(tr.dout[i])
			n++
			if n == 32 {
				words, right = append(words, cur), append(right, curRight)
				pending = false
			}
		}
		if moved && f == Philips && !pending {
			pending, n, cur = true, 0, 0
			curRight = tr.lrck[i] == 1 // LRCK low is left
		}
		prevWS = tr.lrck[i]
	}
	return words, right
}

func TestPIOTransmitsPhilipsWordsMSBFirstOneBitAfterLRCK(t *testing.T) {
	const frameTicks = 512
	txWord := func(i int) uint32 {
		if i%2 == 0 {
			return 0x80000001 + uint32(i/2)<<8 // left words
		}
		return 0x7FFFFF00 - uint32(i/2)<<8 // right words
	}
	tr := runI2S(i2sTestFrames*frameTicks, txWord, func(bool, int) uint32 { return 0 }, 1, Philips, Philips)
	got, right := txDecoded(tr, Philips)
	if len(got) < 2*(i2sTestFrames-1) {
		t.Fatalf("decoded %d words, want at least %d", len(got), 2*(i2sTestFrames-1))
	}
	// The first left word has no preceding LRCK edge, so decoding starts at
	// the right word of frame 0 (TX word index 1).
	for j, w := range got {
		idx := j + 1
		if right[j] != (idx%2 == 1) {
			t.Fatalf("decoded word %d on the wrong channel (right=%v)", j, right[j])
		}
		if want := txWord(idx); w != want {
			t.Fatalf("decoded word %d = %#08x, want TX word %d = %#08x", j, w, idx, want)
		}
	}
}

// A left-justified transmitter: the first bit of each word is on the LRCK edge, LRCK high is left, and the first TX word the
// peripheral was given is the first left word, not a word later or earlier.
func TestPIOTransmitsLeftJustifiedWordsOnTheLRCKEdge(t *testing.T) {
	const frameTicks = 512
	txWord := func(i int) uint32 {
		if i%2 == 0 {
			return 0x80000001 + uint32(i/2)<<8
		}
		return 0x7FFFFF00 - uint32(i/2)<<8
	}
	tr := runI2S(i2sTestFrames*frameTicks, txWord, func(bool, int) uint32 { return 0 }, 1, Philips, LeftJustified)
	got, right := txDecoded(tr, LeftJustified)
	if len(got) < 2*(i2sTestFrames-1) {
		t.Fatalf("decoded %d words, want at least %d", len(got), 2*(i2sTestFrames-1))
	}
	for j, w := range got {
		if right[j] != (j%2 == 1) {
			t.Fatalf("decoded word %d on the wrong channel (right=%v)", j, right[j])
		}
		if want := txWord(j); w != want {
			t.Fatalf("decoded word %d = %#08x, want TX word %d = %#08x", j, w, j, want)
		}
	}
}

// slot is a converter word as the peripheral should receive it: 24 data bits first, zeros after.
func slot(right bool, i int) uint32 {
	if right {
		return (0x500000 + uint32(i)*0x101) << 8
	}
	return (0xA00000 + uint32(i)*0x203) << 8
}

func TestPIOReceivesPhilipsLeftThenRightWithAnyConverterDelay(t *testing.T) {
	const frameTicks = 512
	for prop := range 4 {
		tr := runI2S(i2sTestFrames*frameTicks, func(int) uint32 { return 0 }, slot, prop, Philips, Philips)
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

// The left-justified receiver needs no realignment: after the first (empty) frame every received frame is the converter's
// left word then its right word, whole, with the converter's own delay.
func TestPIOReceivesLeftJustifiedFramesWholeWithAnyConverterDelay(t *testing.T) {
	const frameTicks = 512
	for prop := range 4 {
		tr := runI2S(i2sTestFrames*frameTicks, func(int) uint32 { return 0 }, slot, prop, LeftJustified, Philips)
		if len(tr.rx) < 2*(i2sTestFrames-1) {
			t.Fatalf("prop %d: received %d words, want at least %d", prop, len(tr.rx), 2*(i2sTestFrames-1))
		}
		// frame 0 is the preload's empty word and the 31 bits before the first LRCK edge: no data
		if tr.rx[0] != 0 || tr.rx[1] != 0 {
			t.Errorf("prop %d: frame 0 = %#08x %#08x, want empty", prop, tr.rx[0], tr.rx[1])
		}
		for f := 1; f < i2sTestFrames-1; f++ {
			if want := slot(false, f-1); tr.rx[2*f] != want {
				t.Errorf("prop %d: frame %d left = %#08x, want %#08x", prop, f, tr.rx[2*f], want)
			}
			if want := slot(true, f-1); tr.rx[2*f+1] != want {
				t.Errorf("prop %d: frame %d right = %#08x, want %#08x", prop, f, tr.rx[2*f+1], want)
			}
		}
	}
}

// Both lines left-justified at once, as the PCM1802 and a PCM5102A strapped for it would be: the two preloads do not disturb
// each other.
func TestPIOLeftJustifiedBothWays(t *testing.T) {
	const frameTicks = 512
	txWord := func(i int) uint32 { return 0xC0000000 + uint32(i)<<8 }
	tr := runI2S(i2sTestFrames*frameTicks, txWord, slot, 1, LeftJustified, LeftJustified)
	got, _ := txDecoded(tr, LeftJustified)
	for j, w := range got {
		if w != txWord(j) {
			t.Fatalf("decoded TX word %d = %#08x, want %#08x", j, w, txWord(j))
		}
	}
	for f := 1; f < i2sTestFrames-1; f++ {
		if tr.rx[2*f] != slot(false, f-1) || tr.rx[2*f+1] != slot(true, f-1) {
			t.Fatalf("frame %d: %#08x %#08x", f, tr.rx[2*f], tr.rx[2*f+1])
		}
	}
}

func TestPIOMCLKToggles256FsFromTheSameClock(t *testing.T) {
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

// Mode D, the digital self-loop: the receive pin is the transmit pin, so the port reads back what it sends. With the same format on both
// lines every word comes back whole and in its own slot, and the left word stays the left word.
func TestPIODigitalLoopReturnsTheWordsSent(t *testing.T) {
	const frameTicks = 512
	txWord := func(i int) uint32 { return 0x9E3779B9*uint32(i+1) ^ 0x5A5A5AC3 }
	for _, c := range []struct {
		f      Format
		offset int // words before the first sent word comes back: the preload's empty word and the 31-bit word of a left-justified line
	}{{Philips, 0}, {LeftJustified, 2}} {
		prog := i2sPIOData()
		var dout uint8
		var douts []uint8
		var rx []uint32
		var tick, sent int
		sim := &pioSim{
			prog: prog[:], wrapBottom: i2sDataWrapBottom, wrapTop: i2sDataWrapTop, sideBits: 2,
			sideOut: func(uint32) {},
			outPin:  func(bit uint32) { dout = uint8(bit) },
			pull:    func() uint32 { w := txWord(sent); sent++; return w },
			push:    func(w uint32) { rx = append(rx, w) },
			inPin: func() uint32 { // the pad, through the 2-tick synchroniser
				if tick < 2 {
					return 0
				}
				return uint32(douts[tick-2])
			},
		}
		sim.osrCount = 32
		sim.x = i2sInitialX
		for _, ins := range i2sRXPreload(c.f) {
			sim.exec(ins)
		}
		for _, ins := range i2sTXPreload(c.f) {
			sim.exec(ins)
		}
		for tick = 0; tick < 12*frameTicks; tick++ {
			sim.tick()
			douts = append(douts, dout)
		}
		words := len(rx) - c.offset - 1
		if words < 20 {
			t.Fatalf("%v: only %d words came back", c.f, words)
		}
		for k := 0; k < words; k++ {
			if rx[k+c.offset] != txWord(k) {
				t.Fatalf("%v: received word %d = %#08x, sent word %d = %#08x", c.f, k+c.offset, rx[k+c.offset], k, txWord(k))
			}
		}
	}
}

// The receive path adds no noise floor of its own and treats the two channels alike: a converter that sends small random samples (left
// about -96 dBFS rms, right about -81 dBFS rms, as the open-loop board measures, sign-extended so every high bit flips with the sign) comes
// back bit for bit, left and right, at any converter delay.
func TestPIOReceivesNoiseBitForBitOnBothChannels(t *testing.T) {
	const frameTicks = 512
	noise := func(right bool, i int) uint32 {
		h := uint32(i+1) * 0x9E3779B1
		if right {
			h ^= 0x85EBCA6B
		}
		h ^= h >> 15
		h *= 0x2C1B3C6D
		h ^= h >> 12
		span := int32(130) // 24-bit counts, about -96 dBFS rms
		if right {
			span = 750 // about -81 dBFS rms
		}
		v := int32(h%uint32(2*span+1)) - span
		return uint32(v) << 8 // a 24-bit sample, sign-extended, in the top 24 bits
	}
	for _, f := range []Format{LeftJustified} {
		for prop := range 4 {
			tr := runI2S(i2sTestFrames*frameTicks, func(int) uint32 { return 0 }, noise, prop, f, Philips)
			for fr := 1; fr < i2sTestFrames-1; fr++ {
				if want := noise(false, fr-1); tr.rx[2*fr] != want {
					t.Fatalf("%v prop %d frame %d left = %#08x, want %#08x", f, prop, fr, tr.rx[2*fr], want)
				}
				if want := noise(true, fr-1); tr.rx[2*fr+1] != want {
					t.Fatalf("%v prop %d frame %d right = %#08x, want %#08x", f, prop, fr, tr.rx[2*fr+1], want)
				}
			}
		}
	}
}
