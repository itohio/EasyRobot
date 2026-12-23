package st

import (
	"strconv"
	"testing"
)

// The int-size files are picked by build tags; the one compiled must match
// the platform's int: int32 → int keeps full scale, so 1 becomes
// 1 << (IntSize − 32) (a copy on 32-bit, ×2³² on 64-bit). A GOARCH missing
// from the tag lists (wasm, loong64 before ER-026) compiled neither file.
func TestIntSizeFileMatchesPlatform(t *testing.T) {
	dst := []int{0, 0}
	convertFromInt32ToInt(dst, []int32{1, -3})
	if want := 1 << (strconv.IntSize - 32); dst[0] != want || dst[1] != -3*want {
		t.Fatalf("int32 → int on a %d-bit int: %v, want [%d %d]", strconv.IntSize, dst, want, -3*want)
	}
}
