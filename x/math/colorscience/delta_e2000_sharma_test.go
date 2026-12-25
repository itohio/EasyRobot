package colorscience

import (
	"bufio"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
)

// TestDeltaE2000SharmaPairs checks DeltaE2000 against the 34 pairs of test data published with G. Sharma, W. Wu and
// E. N. Dalal, "The CIEDE2000 color-difference formula: Implementation notes, supplementary test data, and mathematical
// observations", Color Research & Application 30(1), 2005.
//
// Source: https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/dataNprograms/ciede2000testdata.txt (fetched
// 2026-12-25, sha256 44aebb39107128328add54fbef5ac8ee89909e50508f448a1580adea2058a4b8, kept as
// testdata/ciede2000testdata.txt). Each row is L1 a1 b1 L2 a2 b2 ΔE00, tab separated, to 4 decimals; the paper asks that
// an implementation reproduce them to that precision (1e-4). ΔE00 is symmetric, so each pair is also checked swapped.
func TestDeltaE2000SharmaPairs(t *testing.T) {
	f, err := os.Open("testdata/ciede2000testdata.txt")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	const tol = 1e-4
	n := 0
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		fields := strings.Split(line, "\t")
		if len(fields) != 7 {
			t.Fatalf("row %d: %d fields, want 7: %q", n+1, len(fields), line)
		}
		var v [7]float64
		for i, s := range fields {
			if v[i], err = strconv.ParseFloat(s, 64); err != nil {
				t.Fatalf("row %d: %v", n+1, err)
			}
		}
		n++
		lab1 := NewLAB(float32(v[0]), float32(v[1]), float32(v[2]))
		lab2 := NewLAB(float32(v[3]), float32(v[4]), float32(v[5]))
		if got := float64(DeltaE2000(lab1, lab2)); math.Abs(got-v[6]) > tol {
			t.Errorf("pair %d %v vs %v: ΔE00 = %.4f, want %.4f", n, lab1, lab2, got, v[6])
		}
		if got := float64(DeltaE2000(lab2, lab1)); math.Abs(got-v[6]) > tol {
			t.Errorf("pair %d swapped: ΔE00 = %.4f, want %.4f", n, got, v[6])
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	if n != 34 {
		t.Fatalf("read %d pairs, want 34", n)
	}
}
