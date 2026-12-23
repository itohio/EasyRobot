package ssd1306test

import "testing"

func TestSH1106PageAndColumnAddressTheData(t *testing.T) {
	var p SH1106Panel
	// page 3, column 0x12 (low nibble 2, high nibble 1), then 3 bytes
	if err := p.Tx(0x3C, []byte{Cmd, 0xB3, 0x02, 0x11}, nil); err != nil {
		t.Fatal(err)
	}
	if err := p.Tx(0x3C, []byte{Data, 7, 8, 9}, nil); err != nil {
		t.Fatal(err)
	}
	for i, v := range []byte{7, 8, 9} {
		if got := p.RAM[3*SH1106Columns+0x12+i]; got != v {
			t.Errorf("column %#x of page 3 = %d, want %d", 0x12+i, got, v)
		}
	}
	// the column pointer survives the next transaction, as on the chip: data goes on from column 0x15
	if err := p.Tx(0x3C, []byte{Data, 10}, nil); err != nil {
		t.Fatal(err)
	}
	if got := p.RAM[3*SH1106Columns+0x15]; got != 10 {
		t.Errorf("column 0x15 = %d, want 10", got)
	}
}

func TestSH1106ShowsColumns2To129(t *testing.T) {
	var p SH1106Panel
	for pg := range Pages {
		if err := p.Tx(0x3C, []byte{Cmd, 0xB0 | byte(pg), 0, 0x10}, nil); err != nil {
			t.Fatal(err)
		}
		row := make([]byte, 1+SH1106Columns)
		row[0] = Data
		for c := range SH1106Columns {
			row[1+c] = byte(c)
		}
		if err := p.Tx(0x3C, row, nil); err != nil {
			t.Fatal(err)
		}
	}
	v := p.Visible()
	for c := range Width {
		if v[c] != byte(c+SH1106Offset) {
			t.Fatalf("visible column %d shows RAM column %d", c, v[c])
		}
	}
}

func TestSH1106RefusesWhatItDoesNotHave(t *testing.T) {
	var p SH1106Panel
	if err := p.Tx(0x3C, []byte{Cmd, 0x21, 0, 127}, nil); err == nil {
		t.Error("a column window command was taken")
	}
	if err := p.Tx(0x3C, []byte{Cmd, 0x22, 0, 7}, nil); err == nil {
		t.Error("a page window command was taken")
	}
	if err := p.Tx(0x3C, []byte{Cmd, 0xB0, 0x00, 0x10}, nil); err != nil {
		t.Fatal(err)
	}
	over := make([]byte, 1+SH1106Columns+1)
	over[0] = Data
	if err := p.Tx(0x3C, over, nil); err == nil {
		t.Error("133 bytes in one page were taken")
	}
	if err := p.Tx(0x3C, []byte{Cmd, 0xAD}, nil); err == nil {
		t.Error("a DC-DC command without its argument was taken")
	}
	if err := p.Tx(0x3C, []byte{Cmd, 0xAD, 0x8B}, nil); err != nil {
		t.Errorf("DC-DC on: %v", err)
	}
}

func TestSH1106FailAndCounters(t *testing.T) {
	p := SH1106Panel{Fail: 2}
	if err := p.Tx(0x3C, []byte{Cmd, 0xAE}, nil); err != nil {
		t.Fatal(err)
	}
	if err := p.Tx(0x3C, []byte{Cmd, 0xAF}, nil); err == nil {
		t.Fatal("transaction 2 did not fail")
	}
	if p.Txs != 2 || p.Commands != 1 {
		t.Errorf("%d transactions, %d command bytes", p.Txs, p.Commands)
	}
}
