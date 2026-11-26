package uc8179

import (
	"errors"
	"testing"
)

func table(b ...byte) (t [42]byte) {
	copy(t[:], b)
	return
}

// Each of the three refusals fails on a planted table, the shipped shapes
// pass.
func TestCheckTable(t *testing.T) {
	tests := []struct {
		name string
		t    [42]byte
		want error
	}{
		{"shipped drive", table(0x01, 0x43, 0x15, 0x00, 0x00, 0x01), nil},
		{"shipped GC, the 7th byte is a second group that stops", table(0x01, 0x54, 0x0A, 0x94, 0x00, 0x01, 0x01), nil},
		{"two groups, as the shake variants", table(0x01, 0x41, 0x81, 0x00, 0x00, 0x02, 0x01, 0x41, 0x00, 0x00, 0x00, 0x01), nil},
		{"empty table: no header", table(), ErrTableHeader},
		{"header 0x41 (the vendor's group reading)", table(0x41, 0x06, 0x00, 0x00, 0x00, 0x01), ErrTableHeader},
		{"header 0", table(0x00, 0x41, 0x00, 0x00, 0x00, 0x01), ErrTableHeader},
		{"repeat 0 with a phase (tonight's table)", table(0x01, 0x06, 0x00, 0x00, 0x00, 0x00), ErrTableRepeat},
		{"repeat 0 in the second group", table(0x01, 0x41, 0x00, 0x00, 0x00, 0x01, 0x01, 0x41, 0x00, 0x00, 0x00, 0x00), ErrTableRepeat},
		{"five phases, the fifth in the repeat slot", table(0x01, 0x41, 0x81, 0x41, 0x81, 0x41), ErrTablePhases},
		{"six phases, the sixth in the next header", table(0x01, 0x41, 0x81, 0x41, 0x81, 0x01, 0x41), ErrTableHeader},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := CheckTable(&tt.t); !errors.Is(err, tt.want) {
				t.Fatalf("CheckTable = %v, want %v", err, tt.want)
			}
		})
	}
}

// The grey builder's tables are in the shipped form for every drive it makes.
func TestGreyTablesPassTheTableCheck(t *testing.T) {
	for n := 1; n <= 63; n++ {
		for _, d := range []int{0, 1, n / 2, n} {
			tb, err := GreyTables(GreyDrive{N: n, D1: d, D2: d, D3: d})
			if err != nil {
				t.Fatalf("GreyTables(%d, %d): %v", n, d, err)
			}
			if err := CheckTables(&tb); err != nil {
				t.Fatalf("GreyTables(%d, %d) fails the table check: %v", n, d, err)
			}
		}
	}
}
