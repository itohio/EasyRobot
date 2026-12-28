//go:build 386 || arm || mips || mipsle

package internal

// Built by the ports with a 32-bit int; see clamp_i32.go in the parent package. A wider int stops the build.
var _ [1]struct{} = [^uint(0) >> 31]struct{}{}

// ClampableToInt types that need clamping when converting to int (32-bit platform).
// On 32-bit platforms, int64 also needs clamping when converting to int.
type ClampableToInt interface {
	~float64 | ~int64 | ~float32
}
