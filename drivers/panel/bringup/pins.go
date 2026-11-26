package bringup

import "time"

// pinsSettle lets a driven pad reach the input register before it is read.
const pinsSettle = time.Millisecond

// Pins reads the GPIO7 pad back while driving it, and the pad setup of GPIO7
// and GPIO48, without touching the other panel lines.
type Pins struct {
	Power  OutPin                                   // GPIO7, panel 3.3 V enable
	Inputs func() (in, in1 uint32)                  // GPIO.IN, GPIO.IN1
	Setup  func() (mux7, sel7, mux48, sel48 uint32) // IO_MUX and FUNC_OUT_SEL of GPIO7, GPIO48
	Delay  func(time.Duration)
}

// PinsResult holds the raw register words of one Measure.
type PinsResult struct {
	InLow, In1Low   uint32 // GPIO7 driven low
	InHigh, In1High uint32 // GPIO7 driven high
	Mux7, Sel7      uint32
	Mux48, Sel48    uint32
}

// Measure drives GPIO7 low, then high, reading the input words each time,
// then reads the setup registers. It ends with GPIO7 high.
func (p Pins) Measure() PinsResult {
	var r PinsResult
	p.Power.Low()
	p.Delay(pinsSettle)
	r.InLow, r.In1Low = p.Inputs()
	p.Power.High()
	p.Delay(pinsSettle)
	r.InHigh, r.In1High = p.Inputs()
	r.Mux7, r.Sel7, r.Mux48, r.Sel48 = p.Setup()
	return r
}

// AppendPins appends the pins answer line, newline included:
// pins 7=<low><high> inL=<hex> in1L=<hex> inH=<hex> in1H=<hex> mux7=<hex> sel7=<hex> mux48=<hex> sel48=<hex>
// The two digits after 7= are GPIO.IN bit 7 while GPIO7 was driven low, then high.
func AppendPins(dst []byte, r PinsResult) []byte {
	const bit7 = 1 << 7
	dst = append(dst, "pins 7="...)
	dst = appendLevel(dst, r.InLow&bit7 != 0)
	dst = appendLevel(dst, r.InHigh&bit7 != 0)
	fields := [...]struct {
		name string
		v    uint32
	}{
		{" inL=", r.InLow}, {" in1L=", r.In1Low}, {" inH=", r.InHigh}, {" in1H=", r.In1High},
		{" mux7=", r.Mux7}, {" sel7=", r.Sel7}, {" mux48=", r.Mux48}, {" sel48=", r.Sel48},
	}
	for _, f := range fields {
		dst = append(dst, f.name...)
		dst = appendHex32(dst, f.v)
	}
	return append(dst, '\n')
}

func appendHex32(dst []byte, v uint32) []byte {
	const digits = "0123456789abcdef"
	for shift := 28; shift >= 0; shift -= 4 {
		dst = append(dst, digits[v>>uint(shift)&0xF])
	}
	return dst
}
