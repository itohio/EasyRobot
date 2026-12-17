// Command bench times every type of package fast on the board and prints one line per type:
//
//	name calls microseconds
//
// Divide: ns per call = microseconds*1000/calls (the loop's own cost is the "base" line; subtract it). It uses time.Now, so the
// same file builds for every TinyGo target; the resolution is the target's tick (1 us on the RP2040), so each row runs many calls.
// After the setup at the top of main nothing allocates: build with -print-allocs=fast to see the constructors as the only sites.
//
// Build: tinygo build -target=waveshare-rp2040-zero -o bench.uf2 ./x/math/fast/example/bench
// Add -tags fasttables for tables read from flash; the run-time build computes them with soft-float sines at start-up.
package main

import (
	"math"
	"time"

	"github.com/itohio/EasyRobot/x/math/fast"
)

// size is the table size under test; change it to compare. With -tags fasttables it must be one of the named sizes.
const size = fast.Size1024

// calls per row: a multiple of the 64 inputs, large enough that the target's 1 us tick is under 0.1% of a row.
const calls = 1 << 14

var (
	rad  [64]float32 // radians in [-12, 12)
	exps [64]float32 // [-12, 12)
	logs [64]float32 // [1e-3, 1e3) in about 64 steps by repeated multiplication
	qang [64]int32   // AngleQ16 in [-12, 12) rad
	qexp [64]int32   // Q16.16 in [-8, 8)
	qlog [64]uint32  // Q16.16 positive
)

var sinkF float32
var sinkI int32

func main() {
	time.Sleep(2 * time.Second) // let a serial monitor attach

	for i := range rad {
		rad[i] = float32(i)*0.375 - 12
		exps[i] = rad[i]
		qang[i] = int32(i)*24576 - 12*65536
		qexp[i] = int32(i)*16384 - 8*65536
	}
	v := float32(1e-3)
	for i := range logs {
		logs[i] = v
		qlog[i] = uint32(v * 65536)
		v *= 1.24 // 1e-3 to about 770 over 64 steps
	}

	tb, lp := fast.NewTable(size), fast.NewLerp(size)
	ex, lg := fast.NewExp(size), fast.NewLog(size)
	tq, lq := fast.NewTableQ15(size), fast.NewLerpQ15(size)
	eq, gq := fast.NewExpQ16(size), fast.NewLogQ16(size)
	an, aq := fast.NewAngles(64, 0, 0.1), fast.NewAnglesQ15(64, 0, 0.1)

	for {
		println("bench size", int(size), "calls", calls)
		row("base", func() {
			var s float32
			for i := 0; i < calls; i++ {
				s += rad[i&63]
			}
			sinkF = s
		})
		row("MathSin", func() {
			var s float32
			for i := 0; i < calls; i++ {
				s += float32(math.Sin(float64(rad[i&63])))
			}
			sinkF = s
		})
		row("MathExp", func() {
			var s float32
			for i := 0; i < calls; i++ {
				s += float32(math.Exp(float64(exps[i&63])))
			}
			sinkF = s
		})
		row("MathLog", func() {
			var s float32
			for i := 0; i < calls; i++ {
				s += float32(math.Log(float64(logs[i&63])))
			}
			sinkF = s
		})
		row("TableSin", func() {
			var s float32
			for i := 0; i < calls; i++ {
				s += tb.Sin(rad[i&63])
			}
			sinkF = s
		})
		row("TableSinCos", func() {
			var s float32
			for i := 0; i < calls; i++ {
				a, c := tb.SinCos(rad[i&63])
				s += a + c
			}
			sinkF = s
		})
		row("LerpSin", func() {
			var s float32
			for i := 0; i < calls; i++ {
				s += lp.Sin(rad[i&63])
			}
			sinkF = s
		})
		row("LerpSinCos", func() {
			var s float32
			for i := 0; i < calls; i++ {
				a, c := lp.SinCos(rad[i&63])
				s += a + c
			}
			sinkF = s
		})
		row("Angles", func() {
			var s float32
			for i := 0; i < calls; i++ {
				s += an.Sin[i&63] + an.Cos[i&63]
			}
			sinkF = s
		})
		row("Exp", func() {
			var s float32
			for i := 0; i < calls; i++ {
				s += ex.Call(exps[i&63])
			}
			sinkF = s
		})
		row("Log", func() {
			var s float32
			for i := 0; i < calls; i++ {
				s += lg.Call(logs[i&63])
			}
			sinkF = s
		})
		row("TableQ15Sin", func() {
			var s int32
			for i := 0; i < calls; i++ {
				s += tq.Sin(qang[i&63])
			}
			sinkI = s
		})
		row("LerpQ15Sin", func() {
			var s int32
			for i := 0; i < calls; i++ {
				s += lq.Sin(qang[i&63])
			}
			sinkI = s
		})
		row("LerpQ15SinCos", func() {
			var s int32
			for i := 0; i < calls; i++ {
				a, c := lq.SinCos(qang[i&63])
				s += a + c
			}
			sinkI = s
		})
		row("AnglesQ15", func() {
			var s int32
			for i := 0; i < calls; i++ {
				s += aq.Sin[i&63] + aq.Cos[i&63]
			}
			sinkI = s
		})
		row("ExpQ16", func() {
			var s int32
			for i := 0; i < calls; i++ {
				s += eq.Call(qexp[i&63])
			}
			sinkI = s
		})
		row("LogQ16", func() {
			var s int32
			for i := 0; i < calls; i++ {
				s += gq.Call(qlog[i&63])
			}
			sinkI = s
		})
		println("sink", sinkF, sinkI)
		time.Sleep(5 * time.Second)
	}
}

// row times f, which makes calls calls, and prints one line.
func row(name string, f func()) {
	t0 := time.Now()
	f()
	println(name, calls, time.Since(t0).Microseconds())
}
