package demo

import (
	"image/color"

	"github.com/itohio/tinygui/examples/framebuffer"
)

// glyph is one font8x8 character: one byte a row, top row first, the least
// significant bit the leftmost pixel. A set bit is ink.
type glyph [8]byte

// Two glyphs font8x8_basic lacks.
var (
	glyphDot   = glyph{0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00} // U+00B7 ·
	glyphTimes = glyph{0x00, 0x00, 0x22, 0x14, 0x08, 0x14, 0x22, 0x00} // U+00D7 ×
	glyphBlank = glyph{}
)

func glyphOf(r rune) *glyph {
	switch {
	case r >= 0x20 && r <= 0x7E:
		return &ascii[r-0x20]
	case r == '·':
		return &glyphDot
	case r == '×':
		return &glyphTimes
	}
	return &glyphBlank
}

// cell is the font's advance: 8 px a glyph at scale 1.
const cell = 8

// textWidth is the width of s at integer scale.
func textWidth(s string, scale int) int {
	n := 0
	for range s {
		n++
	}
	return n * cell * scale
}

// drawText draws s with its glyph tops at y and its first glyph at x: each
// ink pixel of the 8×8 face is a scale×scale block, drawn with the
// framebuffer's FillRectangle (tinygui). It allocates nothing.
func drawText(f *framebuffer.RGB565, x, y int, s string, scale int, c color.RGBA) {
	for _, r := range s {
		g := glyphOf(r)
		for row, bits := range g {
			for col := 0; bits != 0; col, bits = col+1, bits>>1 {
				if bits&1 != 0 {
					_ = f.FillRectangle(int16(x+col*scale), int16(y+row*scale), int16(scale), int16(scale), c)
				}
			}
		}
		x += cell * scale
	}
}
