// Package fast is table-based float32 trig with no allocation per call: a stub, to be replaced by the implementation commit.
package fast

// Size is the number of entries a table holds for one period of sin: a power of two, 4 or more.
type Size int

// Named table sizes. Each comment gives the maximum error over [-4pi, 4pi] of the nearest table (Table) and of the interpolated one (Lerp).
const (
	// Size64 suits UI, LED and sprite angles. Table sin error <= 4.91e-2, Lerp <= 1.21e-3.
	Size64 Size = 64
	// Size256 suits control loops and gait. Table <= 1.23e-2, Lerp <= 7.54e-5.
	Size256 Size = 256
	// Size1024 suits audio LFOs and ray casts. Table <= 3.07e-3, Lerp <= 4.79e-6.
	Size1024 Size = 1024
	// Size4096 is where Lerp reaches the float32 noise floor. Table <= 7.68e-4, Lerp <= 5.57e-7 (cos 6.06e-7).
	Size4096 Size = 4096
	// SizeDefault is the size to use without a reason for another.
	SizeDefault = Size1024
)

// Table returns the nearest table entry.
type Table struct{ t []float32 }

// NewTable builds a Table of n entries.
func NewTable(n Size) *Table { return &Table{} }

// Sin returns the sine of x, radians.
func (t *Table) Sin(x float32) float32 { return 0 }

// Cos returns the cosine of x, radians.
func (t *Table) Cos(x float32) float32 { return 0 }

// SinCos returns Sin(x) and Cos(x).
func (t *Table) SinCos(x float32) (s, c float32) { return 0, 0 }

// Lerp interpolates linearly between the two neighbouring entries.
type Lerp struct{ Table }

// NewLerp builds a Lerp of n entries.
func NewLerp(n Size) *Lerp { return &Lerp{} }

// Sin returns the sine of x, radians.
func (l *Lerp) Sin(x float32) float32 { return 0 }

// Cos returns the cosine of x, radians.
func (l *Lerp) Cos(x float32) float32 { return 0 }

// SinCos returns Sin(x) and Cos(x).
func (l *Lerp) SinCos(x float32) (s, c float32) { return 0, 0 }

// Angles holds the sine and cosine of start+i*step for i in [0, n).
type Angles struct{ Sin, Cos []float32 }

// NewAngles computes the n angles once, in float64.
func NewAngles(n int, start, step float32) *Angles { return &Angles{} }
