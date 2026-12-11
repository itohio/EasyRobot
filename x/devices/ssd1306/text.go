package ssd1306

// A 5x7 font of the characters the tests need, in columns (bit 0 is the top row), and 6 pixels of advance. Other characters are blank.
var glyphs = [...]struct {
	c   byte
	col [5]byte
}{
	{'0', [5]byte{0x3E, 0x51, 0x49, 0x45, 0x3E}},
	{'1', [5]byte{0x00, 0x42, 0x7F, 0x40, 0x00}},
	{'2', [5]byte{0x42, 0x61, 0x51, 0x49, 0x46}},
	{'3', [5]byte{0x21, 0x41, 0x45, 0x4B, 0x31}},
	{'4', [5]byte{0x18, 0x14, 0x12, 0x7F, 0x10}},
	{'5', [5]byte{0x27, 0x45, 0x45, 0x45, 0x39}},
	{'6', [5]byte{0x3C, 0x4A, 0x49, 0x49, 0x30}},
	{'7', [5]byte{0x01, 0x71, 0x09, 0x05, 0x03}},
	{'8', [5]byte{0x36, 0x49, 0x49, 0x49, 0x36}},
	{'9', [5]byte{0x06, 0x49, 0x49, 0x29, 0x1E}},
	{'H', [5]byte{0x7F, 0x08, 0x08, 0x08, 0x7F}},
	{'z', [5]byte{0x44, 0x64, 0x54, 0x4C, 0x44}},
	{'O', [5]byte{0x3E, 0x41, 0x41, 0x41, 0x3E}},
	{'N', [5]byte{0x7F, 0x04, 0x08, 0x10, 0x7F}},
	{'F', [5]byte{0x7F, 0x09, 0x09, 0x09, 0x01}},
	{'x', [5]byte{0x44, 0x28, 0x10, 0x28, 0x44}},
	{'-', [5]byte{0x08, 0x08, 0x08, 0x08, 0x08}},
	{'.', [5]byte{0x00, 0x60, 0x60, 0x00, 0x00}},
}

// CharWidth is the advance of one character, pixels.
const CharWidth = 6

// Char draws c with its top-left corner at x, y (7 rows, 5 columns) and returns the x of the next character.
func (d *Device) Char(x, y int, c byte) int {
	for _, g := range glyphs {
		if g.c != c {
			continue
		}
		for cx, col := range g.col {
			for row := 0; row < 7; row++ {
				d.SetPixel(x+cx, y+row, col>>uint(row)&1 != 0)
			}
		}
		break
	}
	return x + CharWidth
}

// Text draws s from x, y and returns the x after it.
func (d *Device) Text(x, y int, s string) int {
	for i := 0; i < len(s); i++ {
		x = d.Char(x, y, s[i])
	}
	return x
}

// Int draws the decimal digits of v (0 and above) from x, y and returns the x after them.
func (d *Device) Int(x, y, v int) int {
	var digits [10]byte
	n := 0
	for ; v > 0 || n == 0; v /= 10 {
		digits[n] = byte('0' + v%10)
		n++
	}
	for n > 0 {
		n--
		x = d.Char(x, y, digits[n])
	}
	return x
}
