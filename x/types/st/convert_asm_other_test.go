//go:build !amd64

package st

import "testing"

// The assembly version exists for amd64 only (convert_asm_amd64.s).
func benchmarkInt16ToFloat32Assembly(b *testing.B, src []int16) {
	b.Skip("the assembly conversion is amd64 only")
}
