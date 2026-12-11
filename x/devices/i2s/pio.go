package i2s

// PIO programs for the RP2040 I2S port, as instruction words. They are plain
// data, so they build and are tested on any host; the device that loads them
// is in rp2040.go.
//
// One state machine ("data") makes BCK and LRCK with side-set, shifts the
// transmit word out on DOUT and the receive word in from DIN. It runs at 512
// times the sample rate, so a BCK period is 8 clocks: BCK low for 4 (out),
// high for 4 (in, sampled in the third). A second state machine ("MCLK")
// toggles one pin every clock, 256 times the sample rate, from the same
// divider and the same start, so all clocks stay in phase.
//
// The program is the Philips I2S framing. A left-justified line is the same
// program with the word boundary of its shift register moved one BCK earlier
// before the machine starts (i2sTXPreload, i2sRXPreload): no second program and
// no software realignment.
//
// Side-set pins: bit 0 is BCK, bit 1 is LRCK (the pin after BCK).

// The PIO resources the port's programs need, for the program to claim from the PIO device (pio.PIO0.Claim) and hand to New: two state
// machines (data and MCLK) and the instruction slots both programs occupy, from slot 0.
const (
	PIOStateMachines = 2
	PIOSlots         = i2sMCLKOrigin + i2sMCLKLen
)

// Instruction fields of the programs.
const (
	i2sDataWrapBottom = 0
	i2sDataWrapTop    = 23
	i2sDataLen        = 24
	// i2sInitialX preloads x before the first run: 30 loop passes.
	i2sInitialX = 29
	// i2sMCLKOrigin is where the MCLK program is loaded, after the data one.
	i2sMCLKOrigin = i2sDataLen
	i2sMCLKLen    = 2
)

func pioJmp(addr uint16) uint16     { return addr }
func pioJmpXDec(addr uint16) uint16 { return 0x0040 | addr }
func pioInPins(n uint16) uint16     { return 0x4000 | n&0x1F }
func pioInNull(n uint16) uint16     { return 0x4060 | n&0x1F } // n = 0 is 32 bits
func pioOutPins(n uint16) uint16    { return 0x6000 | n&0x1F }
func pioOutNull(n uint16) uint16    { return 0x6060 | n&0x1F }
func pioMovOSRNull() uint16         { return 0xA0E3 } // mov osr, null
func pioNop() uint16                { return 0xA042 } // mov y, y
func pioSetX(v uint16) uint16       { return 0xE020 | v&0x1F }

// pioWithSide2 adds a 2-bit side-set value and a 3-bit delay.
func pioWithSide2(ins, side, delay uint16) uint16 { return ins | side<<11 | delay<<8 }

// pioWithSide1 adds a 1-bit side-set value and a 4-bit delay.
func pioWithSide1(ins, side, delay uint16) uint16 { return ins | side<<12 | delay<<8 }

// i2sRXPreload is what the receive side executes, in this order, on the stopped data state machine before it starts.
//
// Philips: nothing. Left-justified: the line carries each word's first bit one BCK before the Philips timing has it, so the
// input shift register's word boundary must come one bit earlier. A first "in null, 32" pushes one empty word, which moves the
// stream by one word so that the left word (LRCK high) is the first of a frame; "in pins, 1" then makes the first word 31 bits
// long, which moves every following boundary one bit earlier. Both land in the first block, which holds no valid audio.
func i2sRXPreload(f Format) []uint16 {
	if f == LeftJustified {
		return rxPreloadLJ[:]
	}
	return nil
}

// i2sTXPreload is the transmit side's counterpart. Philips: nothing. Left-justified: the left word (LRCK high) starts one BCK
// before the Philips timing puts it, so the output shift register starts holding 31 bits of an empty word: the machine sends
// them as the tail of the previous right word, and pulls the first transmit word as the left word begins.
func i2sTXPreload(f Format) []uint16 {
	if f == LeftJustified {
		return txPreloadLJ[:]
	}
	return nil
}

// The preloads are fixed tables, so asking for one allocates nothing.
var (
	rxPreloadLJ = [...]uint16{pioInNull(0), pioInPins(1)}
	txPreloadLJ = [...]uint16{pioMovOSRNull(), pioOutNull(1)}
)

// i2sPIOData returns the data program, loaded at address 0.
//
// A BCK period is two instructions: out (4 clocks, BCK low) then a high
// phase of nop, in, and jmp or nop (4 clocks, BCK high). LRCK is low for BCK
// periods 63 and 0 to 30 and high for 31 to 62, so it changes one period
// before each word's most significant bit. The loops run 30 periods; the
// periods around them are written out so that x can be reloaded.
func i2sPIOData() [i2sDataLen]uint16 {
	// side bits: LRCK<<1 | BCK
	const (
		lowL  = 0b00 // BCK low, LRCK low
		highL = 0b01 // BCK high, LRCK low
		lowR  = 0b10 // BCK low, LRCK high
		highR = 0b11 // BCK high, LRCK high
	)
	out := func(side uint16) uint16 { return pioWithSide2(pioOutPins(1), side, 3) }
	nop := func(side, delay uint16) uint16 { return pioWithSide2(pioNop(), side, delay) }
	in := func(side uint16) uint16 { return pioWithSide2(pioInPins(1), side, 0) }
	return [i2sDataLen]uint16{
		// 0: left word, periods 0..29 (LRCK low), 30 passes
		out(lowL),
		nop(highL, 1),
		in(highL),
		pioWithSide2(pioJmpXDec(0), highL, 0),
		// 4: period 30, reload x for the right-word loop
		out(lowL),
		pioWithSide2(pioSetX(i2sInitialX), highL, 1),
		in(highL),
		nop(highL, 0),
		// 8: period 31, the first with LRCK high (left LSB is on DOUT)
		out(lowR),
		nop(highR, 1),
		in(highR),
		nop(highR, 0),
		// 12: periods 32..61, 30 passes
		out(lowR),
		nop(highR, 1),
		in(highR),
		pioWithSide2(pioJmpXDec(12), highR, 0),
		// 16: period 62, reload x for the left-word loop
		out(lowR),
		pioWithSide2(pioSetX(i2sInitialX), highR, 1),
		in(highR),
		nop(highR, 0),
		// 20: period 63, LRCK back low (right LSB is on DOUT)
		out(lowL),
		nop(highL, 1),
		in(highL),
		nop(highL, 0),
	}
}

// i2sPIOMCLK returns the MCLK program: one side-set bit, high then low.
func i2sPIOMCLK() [i2sMCLKLen]uint16 {
	return [i2sMCLKLen]uint16{
		pioWithSide1(pioNop(), 1, 0),
		pioWithSide1(pioNop(), 0, 0),
	}
}
