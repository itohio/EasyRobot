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

// the same window and data as the first test, each command byte behind its own Co=1 control byte and the data behind 0x40.
func TestCommandsAndDataInOneTransaction(t *testing.T) {
	var p Panel
	tx := []byte{CoCmd, 0x21, CoCmd, 10, CoCmd, 12, CoCmd, 0x22, CoCmd, 2, CoCmd, 3, Data, 1, 2, 3, 4, 5, 6, 7}
	if err := p.Tx(0x3C, tx, nil); err != nil {
		t.Fatal(err)
	}
	want := map[[2]int]byte{{2, 10}: 7, {2, 11}: 2, {2, 12}: 3, {3, 10}: 4, {3, 11}: 5, {3, 12}: 6}
	for k, v := range want {
		if got := p.RAM[k[0]*Width+k[1]]; got != v {
			t.Errorf("page %d column %d = %d, want %d", k[0], k[1], got, v)
		}
	}
	if p.Txs != 1 || p.Commands != 6 || p.DataBytes != 7 {
		t.Errorf("%d transactions, %d command bytes, %d data bytes; want 1, 6, 7", p.Txs, p.Commands, p.DataBytes)
	}
}

func TestCoDataIsOneByteThenAControlByte(t *testing.T) {
	var p Panel
	// 0xC0 puts the one byte 9 on the panel, then 0x40 takes the rest
	if err := p.Tx(0x3C, []byte{CoData, 9, Data, 8, 7}, nil); err != nil {
		t.Fatal(err)
	}
	if p.RAM[0] != 9 || p.RAM[1] != 8 || p.RAM[2] != 7 {
		t.Errorf("RAM %v", p.RAM[:4])
	}
}

func TestArgumentsAcrossCoBytesAreNotCommands(t *testing.T) {
	var p Panel
	// 0xD5 takes 0x22 as its argument: that is not the page window command
	if err := p.Tx(0x3C, []byte{CoCmd, 0xD5, CoCmd, 0x22, CoCmd, 0xAF}, nil); err != nil {
		t.Fatal(err)
	}
	if p.Commands != 3 || p.page0 != 0 || p.page1 != Pages-1 {
		t.Errorf("%d command bytes, page window %d..%d", p.Commands, p.page0, p.page1)
	}
}

func TestMalformedCoTransactions(t *testing.T) {
	for name, w := range map[string][]byte{
		"Co=1 with nothing after": {CoCmd},
		"Co=1 cut short":          {CoCmd, 0x21, CoCmd, 1},
		"reserved bits":           {0x81, 0xAE},
	} {
		var p Panel
		if p.Tx(0x3C, w, nil) == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}
