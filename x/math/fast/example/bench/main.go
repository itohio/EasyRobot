// Command bench times every type of package fast on the board and prints one line per type:
//
//	name calls microseconds
//
// Divide: ns per call = microseconds*1000/calls (the loop's own cost is the "base" line; subtract it). It uses time.Now, so the
// same file builds for every TinyGo target; the resolution is the target's tick (1 us on the RP2040), so each row runs many calls.
// After the setup at the top of main (fillInputs and newTables) nothing allocates: build with -print-allocs=fast to see the constructors as the only sites.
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

// tables are the tables under test, built once at the start; after that nothing allocates.
type tables struct {
	tb *fast.Table
	lp *fast.Lerp
	ex *fast.Exp
	lg *fast.Log
	tq *fast.TableQ15
	lq *fast.LerpQ15
	eq *fast.ExpQ16
	gq *fast.LogQ16
	an *fast.Angles
	aq *fast.AnglesQ15
}

func main() {
	time.Sleep(2 * time.Second) // let a serial monitor attach

	fillInputs()
	t := newTables()

	for {
		println("bench size", int(size), "calls", calls)
		benchReference()
		benchFloatSinCos(t)
		benchFloatExpLog(t)
		benchQ15(t)
		benchQ16(t)
		println("sink", sinkF, sinkI)
		time.Sleep(5 * time.Second)
	}
}

// fillInputs sets the 64 inputs every row reads, so the rows time the same arguments.
func fillInputs() {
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
}

// newTables builds every table at the size under test.
func newTables() *tables {
	return &tables{
		tb: fast.NewTable(size), lp: fast.NewLerp(size),
		ex: fast.NewExp(size), lg: fast.NewLog(size),
		tq: fast.NewTableQ15(size), lq: fast.NewLerpQ15(size),
		eq: fast.NewExpQ16(size), gq: fast.NewLogQ16(size),
		an: fast.NewAngles(64, 0, 0.1), aq: fast.NewAnglesQ15(64, 0, 0.1),
	}
}

// benchReference times the empty loop and the standard library's math, which the other rows are read against.
func benchReference() {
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
}

// benchFloatSinCos times the float32 sine and cosine tables and the precomputed angles.
func benchFloatSinCos(t *tables) {
	tb, lp, an := t.tb, t.lp, t.an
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
}

// benchFloatExpLog times the float32 exponential and logarithm tables.
func benchFloatExpLog(t *tables) {
	ex, lg := t.ex, t.lg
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
}

// benchQ15 times the Q15 sine and cosine tables and the precomputed Q15 angles.
func benchQ15(t *tables) {
	tq, lq, aq := t.tq, t.lq, t.aq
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
}

// benchQ16 times the Q16.16 exponential and logarithm tables.
func benchQ16(t *tables) {
	eq, gq := t.eq, t.gq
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
}

// row times f, which makes calls calls, and prints one line.
func row(name string, f func()) {
	t0 := time.Now()
	f()
	println(name, calls, time.Since(t0).Microseconds())
}
