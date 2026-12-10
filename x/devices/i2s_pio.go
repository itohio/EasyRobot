package devices

// PIO programs for the RP2040 I2S port, as instruction words. They are plain
// data, so they build and are tested on any host; the driver that loads them
// is in i2s_rp2040.go.
//
// One state machine ("data") makes BCK and LRCK with side-set, shifts the
// transmit word out on DOUT and the receive word in from DIN. It runs at 512
// times the sample rate, so a BCK period is 8 clocks: BCK low for 4 (out),
// high for 4 (in, sampled in the third). A second state machine ("MCLK")
// toggles one pin every clock, 256 times the sample rate, from the same
// divider and the same start, so all four clocks stay in phase.
//
// Side-set pins: bit 0 is BCK, bit 1 is LRCK (the pin after BCK).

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
	// i2sFSYNCOrigin is where the FSYNC program is loaded, after the MCLK one.
	i2sFSYNCOrigin = i2sMCLKOrigin + i2sMCLKLen
	i2sFSYNCLen    = 4
	// i2sFSYNCInitialX preloads x: the high phase is a set and five passes of the loop.
	i2sFSYNCInitialX = 4
)

func pioJmp(addr uint16) uint16     { return addr }
func pioJmpXDec(addr uint16) uint16 { return 0x0040 | addr }
func pioInPins(n uint16) uint16     { return 0x4000 | n&0x1F }
func pioSetPins(v uint16) uint16    { return 0xE000 | v&0x1F }
func pioOutPins(n uint16) uint16    { return 0x6000 | n&0x1F }
func pioNop() uint16                { return 0xA042 } // mov y, y
func pioSetX(v uint16) uint16       { return 0xE020 | v&0x1F }
func pioSetPindirs(v uint16) uint16 { return 0xE080 | v&0x1F }

// pioWithSide2 adds a 2-bit side-set value and a 3-bit delay.
func pioWithSide2(ins, side, delay uint16) uint16 { return ins | side<<11 | delay<<8 }

// pioWithSide1 adds a 1-bit side-set value and a 4-bit delay.
func pioWithSide1(ins, side, delay uint16) uint16 { return ins | side<<12 | delay<<8 }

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

// i2sPIOFSYNC returns the FSYNC program: the frame-sync input some ADCs (the
// PCM1802 in slave mode, "FSYNC enables the BCK signal and the device can shift
// out the converted data while FSYNC is HIGH", delay from the LRCK transition
// within 16 BCKs) need alongside LRCK. FSYNC is high for 24 BCKs from the first
// bit of each slot (192 clocks) and low for 8 (64 clocks): a pulse at twice the
// LRCK rate, rising one BCK after each LRCK edge, from the same divider and the
// same start as the data program, so it never drifts against it. Every
// instruction is 32 clocks (1 + 31 delay), so the whole loop is 256 clocks: half
// a frame. It uses set pins on one pin, wherever the pin is.
func i2sPIOFSYNC() [i2sFSYNCLen]uint16 {
	const d = 31 << 8 // delay 31
	return [i2sFSYNCLen]uint16{
		pioSetPins(1) | d,                // FSYNC high, 32 clocks
		pioJmpXDec(i2sFSYNCOrigin+1) | d, // 5 passes of 32 clocks (x = 4)
		pioSetPins(0) | d,                // FSYNC low, 32 clocks
		pioSetX(i2sFSYNCInitialX) | d,    // reload x, 32 clocks: low for 64 in all
	}
}
