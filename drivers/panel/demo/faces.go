package demo

import (
	"tinygo.org/x/tinyfont"
	"tinygo.org/x/tinyfont/freesans"
	"tinygo.org/x/tinyfont/proggy"
)

// Face is a tinyfont face drawn at an integer scale: each ink pixel of the
// glyph becomes a Scale×Scale block.
type Face struct {
	Font  *tinyfont.Font
	Scale int
	extra []tinyfont.Glyph // glyphs the font lacks, by Rune
}

// The demo's faces: the FreeSans family (tinyfont, from the GNU FreeFont
// pack) wherever it has a size, and tinyfont's own small faces below it.
// Cap heights are the glyph 'H' in px at Scale 1 (measured from the font
// tables); ux's sizes map to the nearest face.
//
//	role                ux size  face                        cap px
//	Wordmark            ~64      FreeSans Regular 24 pt, ×2  68 (ascenders: 66)
//	Size32              32       FreeSans Regular 24 pt      34
//	Size16              16       FreeSans Regular 12 pt      18
//	Title               16       FreeSans Bold 12 pt         18
//	Size10              10       FreeSans Regular 9 pt       13
//	Small               8        proggy TinySZ 8 pt          7
//	Tiny                5        Picopixel                   5
var (
	Wordmark = Face{Font: &freesans.Regular24pt7b, Scale: 2}
	Size32   = Face{Font: &freesans.Regular24pt7b, Scale: 1}
	Size16   = Face{Font: &freesans.Regular12pt7b, Scale: 1}
	Title    = Face{Font: &freesans.Bold12pt7b, Scale: 1}
	Size10   = Face{Font: &freesans.Regular9pt7b, Scale: 1}
	Small    = Face{Font: &proggy.TinySZ8pt7b, Scale: 1, extra: smallExtra[:]}
	Tiny     = Face{Font: &tinyfont.Picopixel, Scale: 1}
)

// smallExtra are the two glyphs the FreeSans and proggy faces lack (they
// hold ASCII only), drawn in the 8 px face's proportions: · is 2×2 at the
// x-height's middle, × is 5×5, both bit-packed row by row like tinyfont's.
var smallExtra = [...]tinyfont.Glyph{
	{Rune: '·', Width: 2, Height: 2, XAdvance: 4, XOffset: 1, YOffset: -4, Bitmaps: []byte{0xF0}},
	{Rune: '×', Width: 5, Height: 5, XAdvance: 7, XOffset: 1, YOffset: -5, Bitmaps: []byte{0x8A, 0x88, 0xA8, 0x80}},
}

// glyph returns the glyph for r: the font's, or one of the face's extras, or
// the blank glyph for a rune neither has.
func (f *Face) glyph(r rune) tinyfont.Glypher {
	g := f.Font.GetGlyph(r)
	if g.Info().Rune == r {
		return g
	}
	for i := range f.extra {
		if f.extra[i].Rune == r {
			return &f.extra[i] // a pointer: a Glyph value would be boxed (allocated) as a Glypher
		}
	}
	return g
}
