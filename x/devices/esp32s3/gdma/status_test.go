package gdma

import "testing"

func TestStatusPredicates(t *testing.T) {
	for _, tt := range []struct {
		name                                string
		s                                   Status
		eof, descErr, descEmpty, fifo, done bool
	}{
		{"idle", 0, false, false, false, false, false},
		{"EOF", 1 << 1, true, false, false, false, true},
		{"descriptor error", 1 << 3, false, true, false, false, true},
		{"descriptors out", 1 << 4, false, false, true, false, true},
		{"FIFO overflow L1", 1 << 6, false, false, false, true, true},
		{"FIFO underflow L1", 1 << 7, false, false, false, true, true},
		{"FIFO overflow L3", 1 << 8, false, false, false, true, true},
		{"FIFO underflow L3", 1 << 9, false, false, false, true, true},
		{"EOF and a fault", 1<<1 | 1<<6, true, false, false, true, true},
		{"the watermark bit alone", 1 << 5, false, false, false, false, false},
		{"bit 0 alone (IN_DONE)", 1 << 0, false, false, false, false, false},
	} {
		if tt.s.EOF() != tt.eof || tt.s.DescErr() != tt.descErr || tt.s.DescEmpty() != tt.descEmpty || tt.s.FIFOFault() != tt.fifo || tt.s.Done() != tt.done {
			t.Errorf("%s (%#x): eof %v err %v empty %v fifo %v done %v, want %v %v %v %v %v", tt.name, uint32(tt.s),
				tt.s.EOF(), tt.s.DescErr(), tt.s.DescEmpty(), tt.s.FIFOFault(), tt.s.Done(), tt.eof, tt.descErr, tt.descEmpty, tt.fifo, tt.done)
		}
	}
}
