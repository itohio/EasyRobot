package demo

import (
	"tinygo.org/x/tinyfont"
	"tinygo.org/x/tinyfont/freesans"
)

// Face is a tinyfont face drawn at an integer scale: each ink pixel of the
// glyph becomes a Scale×Scale block.
type Face struct {
	Font  *tinyfont.Font
	Scale int
}

// The demo's faces: the FreeSans family (tinyfont, from the GNU FreeFont
// pack) wherever it has a size, Picopixel (tinyfont) for the 5 px role, and
// font8x8 (public domain) for the small lines. Cap heights are the glyph 'H'
// in px at Scale 1 (measured from the font tables; font8x8's H is 7 rows in an
// 8-row cell); ux's sizes map to the nearest face.
//
//	role                ux size  face                        cap px
//	Wordmark            ~56      FreeSans Regular 18 pt, ×2  52
//	Size32              32       FreeSans Regular 24 pt      34
//	Size16              16       FreeSans Regular 12 pt      18
//	Title               16       FreeSans Bold 12 pt         18
//	Size10              10       FreeSans Regular 9 pt       13
//	Small               8        font8x8                     7
//	Tiny                5        Picopixel                   5
var (
	Wordmark = Face{Font: &freesans.Regular18pt7b, Scale: 2}
	Size32   = Face{Font: &freesans.Regular24pt7b, Scale: 1}
	Size16   = Face{Font: &freesans.Regular12pt7b, Scale: 1}
	Title    = Face{Font: &freesans.Bold12pt7b, Scale: 1}
	Size10   = Face{Font: &freesans.Regular9pt7b, Scale: 1}
	Small    = Face{Font: &font8x8, Scale: 1}
	Tiny     = Face{Font: &tinyfont.Picopixel, Scale: 1}
)

// glyph returns the glyph for r, or the blank glyph when the face lacks it
// (the FreeSans and Picopixel faces hold ASCII only).
func (f *Face) glyph(r rune) tinyfont.Glypher { return f.Font.GetGlyph(r) }
