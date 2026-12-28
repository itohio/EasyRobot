//go:build !(386 || arm || mips || mipsle)

package internal

// Built by every port whose int is not 32 bits; see clamp_i64.go in the parent package. The array has no element on
// a 32-bit int, so a 32-bit port missing from constraints_i32.go's build tag stops the build.
var _ [1]struct{} = [^uint(0) >> 63]struct{}{}

// ClampableToInt types that need clamping when converting to int (64-bit platform).
// On 64-bit platforms, only float32/float64 need clamping when converting to int.
type ClampableToInt interface {
	~float64 | ~float32
}
