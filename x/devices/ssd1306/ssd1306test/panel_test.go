package ssd1306test

import "testing"

func TestDataFillsTheWindowInHorizontalOrder(t *testing.T) {
	var p Panel
	// window: columns 10..12, pages 2..3, then 7 bytes: the first page's three columns, the second's three, then the first again
	if err := p.Tx(0x3C, []byte{Cmd, 0x21, 10, 12, 0x22, 2, 3}, nil); err != nil {
		t.Fatal(err)
	}
	if err := p.Tx(0x3C, []byte{Data, 1, 2, 3, 4, 5, 6, 7}, nil); err != nil {
		t.Fatal(err)
	}
	want := map[[2]int]byte{{2, 10}: 1, {2, 11}: 2, {2, 12}: 3, {3, 10}: 4, {3, 11}: 5, {3, 12}: 6, {2, 10 + 0}: 7}
	for k, v := range want {
		if got := p.RAM[k[0]*Width+k[1]]; got != v {
			t.Errorf("page %d column %d = %d, want %d", k[0], k[1], got, v)
		}
	}
	set := 0
	for _, b := range p.RAM {
		if b != 0 {
			set++
		}
	}
	if set != 6 {
		t.Errorf("%d bytes written, want 6 (the seventh wraps onto the first)", set)
	}
}

func TestWholeScreenWindowTakesAFrame(t *testing.T) {
	var p Panel
	if err := p.Tx(0x3C, []byte{Cmd, 0x21, 0, 127, 0x22, 0, 7}, nil); err != nil {
		t.Fatal(err)
	}
	tx := make([]byte, 1+RAMSize)
	tx[0] = Data
	for i := range tx[1:] {
		tx[1+i] = byte(i * 7)
	}
	if err := p.Tx(0x3C, tx, nil); err != nil {
		t.Fatal(err)
	}
	for i, v := range p.RAM {
		if v != byte(i*7) {
			t.Fatalf("byte %d = %d", i, v)
		}
	}
	if !p.Lit(0, 0) == (p.RAM[0]&1 != 0) {
		t.Error("Lit disagrees with the RAM")
	}
}

func TestOtherCommandsKeepTheirArgumentsOutOfTheWindow(t *testing.T) {
	var p Panel
	// 0xD5 0x22: the argument is not the page-window command
	if err := p.Tx(0x3C, []byte{Cmd, 0xD5, 0x22, 0xAF}, nil); err != nil {
		t.Fatal(err)
	}
	if p.Commands != 3 {
		t.Errorf("%d command bytes counted, want 3", p.Commands)
	}
}

func TestMalformedAndFailingTransactions(t *testing.T) {
	var p Panel
	if p.Tx(0x3C, nil, nil) == nil || p.Tx(0x3C, []byte{0x55, 1}, nil) == nil || p.Tx(0x3C, []byte{Cmd, 0x21, 1}, nil) == nil {
		t.Error("a malformed transaction was accepted")
	}
	q := Panel{Fail: 2}
	if q.Tx(0x3C, []byte{Cmd, 0xAE}, nil) != nil || q.Tx(0x3C, []byte{Cmd, 0xAF}, nil) == nil {
		t.Error("the second transaction must fail, the first must not")
	}
}
