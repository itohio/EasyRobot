package demo

import (
	"image/color"

	"github.com/itohio/tinygui/examples/framebuffer"
)

// blockDisplay is the display tinyfont draws a scaled glyph into: every
// SetPixel at (x, y) becomes a k×k block at the same offset from (ox, oy),
// drawn on the framebuffer. It lives in the Renderer, so passing it to a
// glyph's Draw does not allocate.
type blockDisplay struct {
	f      *framebuffer.RGB565
	ox, oy int16
	k      int16
}

func (b *blockDisplay) Size() (int16, int16) { return b.f.Size() }
func (b *blockDisplay) Display() error       { return nil }
func (b *blockDisplay) SetPixel(x, y int16, c color.RGBA) {
	_ = b.f.FillRectangle(b.ox+(x-b.ox)*b.k, b.oy+(y-b.oy)*b.k, b.k, b.k, c)
}

// drawText draws s with its baseline at y and its first glyph's origin at x.
// At scale 1 the glyphs go straight to the framebuffer. It allocates nothing.
func (r *Renderer) drawText(f *Face, x, y int, s string, c color.RGBA) {
	for _, ch := range s {
		g := f.glyph(ch)
		if f.Scale == 1 {
			g.Draw(r.band, int16(x), int16(y), c)
		} else {
			r.blocks = blockDisplay{f: r.band, ox: int16(x), oy: int16(y), k: int16(f.Scale)}
			g.Draw(&r.blocks, int16(x), int16(y), c)
		}
		x += int(g.Info().XAdvance) * f.Scale
	}
}

// textInk returns where s's ink lies relative to its origin: the x of its
// leftmost ink and its ink width, at the face's scale. A string with no ink
// has width 0.
func (f *Face) textInk(s string) (left, width int) {
	adv, first, last := 0, true, 0
	for _, ch := range s {
		in := f.glyph(ch).Info()
		if in.Width > 0 {
			l := adv + int(in.XOffset)*f.Scale
			if first {
				left, first = l, false
			}
			last = adv + (int(in.XOffset)+int(in.Width))*f.Scale
		}
		adv += int(in.XAdvance) * f.Scale
	}
	if first {
		return 0, 0
	}
	return left, last - left
}

// advance is the width s takes, glyph advances summed, at the face's scale.
func (f *Face) advance(s string) int {
	n := 0
	for _, ch := range s {
		n += int(f.glyph(ch).Info().XAdvance) * f.Scale
	}
	return n
}

// centreX is the x that puts the middle of s's ink on x 200.
func (f *Face) centreX(s string) int {
	left, w := f.textInk(s)
	return Width/2 - w/2 - left
}

// rightX is the x that puts the end of s's advance at the right edge.
func (f *Face) rightX(s string, right int) int { return right - f.advance(s) }
