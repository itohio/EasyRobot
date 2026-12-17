package fast

// STUB for the red step: the API of SPEC section 1 with no arithmetic. Every method returns 0.

type (
	// AngleQ16 is an angle in radians in Q16.16: 1.0 rad = 65536.
	AngleQ16 = int32
	// Q15 is a value with 1.0 = Q15One = 1<<15.
	Q15 = int32
	// Q16 is a value in Q16.16: 1.0 = 1<<16.
	Q16 = int32
)

const (
	// Q15One is 1.0 in Q15.
	Q15One Q15 = 1 << 15
	// Q16One is 1.0 in Q16.
	Q16One Q16 = 1 << 16
)

// TableQ15 is the nearest-entry sin and cos in Q15 (stub).
type TableQ15 struct{ t []int16 }

// NewTableQ15 builds a TableQ15 of n entries.
func NewTableQ15(n Size) *TableQ15 { check(n); return &TableQ15{make([]int16, n)} }

// Sin returns 0.
func (t *TableQ15) Sin(a AngleQ16) Q15 { return 0 }

// Cos returns 0.
func (t *TableQ15) Cos(a AngleQ16) Q15 { return 0 }

// SinCos returns 0, 0.
func (t *TableQ15) SinCos(a AngleQ16) (s, c Q15) { return 0, 0 }

// LerpQ15 is the interpolated sin and cos in Q15 (stub).
type LerpQ15 struct{ TableQ15 }

// NewLerpQ15 builds a LerpQ15 of n entries.
func NewLerpQ15(n Size) *LerpQ15 { return &LerpQ15{*NewTableQ15(n)} }

// Sin returns 0.
func (l *LerpQ15) Sin(a AngleQ16) Q15 { return 0 }

// Cos returns 0.
func (l *LerpQ15) Cos(a AngleQ16) Q15 { return 0 }

// SinCos returns 0, 0.
func (l *LerpQ15) SinCos(a AngleQ16) (s, c Q15) { return 0, 0 }

// AnglesQ15 holds Q15 sin and cos of start+i*step (stub: zeros).
type AnglesQ15 struct{ Sin, Cos []Q15 }

// NewAnglesQ15 returns n zero angles.
func NewAnglesQ15(n int, start, step float32) *AnglesQ15 {
	return &AnglesQ15{make([]Q15, n), make([]Q15, n)}
}

// ExpQ16 is e^x in Q16.16 (stub).
type ExpQ16 struct{ t []uint32 }

// NewExpQ16 builds an ExpQ16 of n entries.
func NewExpQ16(n Size) *ExpQ16 { check(n); return &ExpQ16{make([]uint32, n+1)} }

// Call returns 0.
func (e *ExpQ16) Call(x Q16) Q16 { return 0 }

// LogQ16 is ln x in Q16.16 (stub).
type LogQ16 struct{ t []uint16 }

// NewLogQ16 builds a LogQ16 of n entries; n is at most 2^16.
func NewLogQ16(n Size) *LogQ16 {
	check(n)
	if n > 1<<16 {
		panic(SizeError(n))
	}
	return &LogQ16{make([]uint16, n+1)}
}

// Call returns 0.
func (l *LogQ16) Call(x uint32) Q16 { return 0 }
