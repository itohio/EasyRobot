//go:build fasttables

package fast

import (
	"strings"
	"testing"
	"unsafe"
)

// aliases reports whether two slices share their first element: the constructor's table is the generated array, not a copy.
func aliases[T any](a, b []T) bool {
	return len(a) > 0 && len(a) == len(b) && unsafe.SliceData(a) == unsafe.SliceData(b)
}

func TestFlashConstructorsUseGeneratedArrays(t *testing.T) {
	for _, n := range fsizes {
		if tb := NewTable(n); !aliases(tb.t, genSin(n)) || !aliases(NewLerp(n).t, genSin(n)) {
			t.Errorf("Table/Lerp %d: not the generated sin array", n)
		}
		if !aliases(NewExp(n).t, genExp(n)) {
			t.Errorf("Exp %d: not the generated exp array", n)
		}
		if !aliases(NewLog(n).t, genLog(n)) {
			t.Errorf("Log %d: not the generated log array", n)
		}
		if !aliases(NewTableQ15(n).t, genSinQ15(n)) || !aliases(NewLerpQ15(n).t, genSinQ15(n)) {
			t.Errorf("TableQ15/LerpQ15 %d: not the generated array", n)
		}
		if !aliases(NewExpQ16(n).t, genExpQ30(n)) {
			t.Errorf("ExpQ16 %d: not the generated array", n)
		}
		if !aliases(NewLogQ16(n).t, genLogQ16(n)) {
			t.Errorf("LogQ16 %d: not the generated array", n)
		}
	}
}

// A power of two with no generated table must not fall back to a run-time build.
func TestFlashUngeneratedSizePanicsWithTheSize(t *testing.T) {
	for name, f := range map[string]func(){
		"NewTable":    func() { NewTable(512) },
		"NewLerp":     func() { NewLerp(512) },
		"NewExp":      func() { NewExp(512) },
		"NewLog":      func() { NewLog(512) },
		"NewTableQ15": func() { NewTableQ15(512) },
		"NewLerpQ15":  func() { NewLerpQ15(512) },
		"NewExpQ16":   func() { NewExpQ16(512) },
		"NewLogQ16":   func() { NewLogQ16(512) },
	} {
		func() {
			defer func() {
				e, ok := recover().(error)
				if !ok || !strings.Contains(e.Error(), "512") || !strings.Contains(e.Error(), "no generated flash table") {
					t.Errorf("%s(512): panic %v, want the flash size error naming 512", name, e)
				}
			}()
			f()
		}()
	}
}

// The tables are not allocated: what New* allocates is its own small struct, not 4 KiB of table.
func TestFlashConstructorAllocatesNoTable(t *testing.T) {
	for name, f := range map[string]func(){
		"NewTable":    func() { sinkAny = NewTable(Size4096) },
		"NewLerp":     func() { sinkAny = NewLerp(Size4096) },
		"NewExp":      func() { sinkAny = NewExp(Size4096) },
		"NewLog":      func() { sinkAny = NewLog(Size4096) },
		"NewTableQ15": func() { sinkAny = NewTableQ15(Size4096) },
		"NewExpQ16":   func() { sinkAny = NewExpQ16(Size4096) },
		"NewLogQ16":   func() { sinkAny = NewLogQ16(Size4096) },
	} {
		if a := testing.AllocsPerRun(20, f); a > 1 {
			t.Errorf("%s: %v allocations per call, want at most the one for the struct", name, a)
		}
	}
}

var sinkAny any

// Under the tag only the named sizes have a table, and a constructor allocates no table: the existing tests that build a
// size outside them, or count the table allocation, use these.
const minNewAllocs = 0

func hasTable(n Size) bool { return genSin(n) != nil }
