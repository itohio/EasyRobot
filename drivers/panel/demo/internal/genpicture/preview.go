package main

import (
	"fmt"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
)

// The host preview: the four-level picture as the glass is expected to show it,
// each level drawn at the grey its picture's targets say. Each half is drawn at
// the targets it was dithered to, so the pair compares the methods and nothing
// else: the Floyd-Steinberg picture the demo had, at 255/170/85/0, and the
// -dither picture at its -levels.

// levelImage draws level numbers as the grey values of the targets.
func levelImage(lv *[w * h]uint8, values [4]int32) *image.Gray {
	im := image.NewGray(image.Rect(0, 0, w, h))
	for i, l := range lv {
		im.Pix[i] = uint8(values[l])
	}
	return im
}

// labelled puts a header of text rows (font8x8, black on white) above images
// side by side.
func labelled(images []*image.Gray, lines []string) (*image.Gray, error) {
	glyphs, err := font8x8Glyphs()
	if err != nil {
		return nil, err
	}
	head := 10 * len(lines)
	out := image.NewGray(image.Rect(0, 0, w*len(images), head+h))
	for i := range out.Pix {
		out.Pix[i] = 255
	}
	for r, s := range lines {
		for c, ch := range s {
			rows, ok := glyphs[ch]
			if !ok {
				continue
			}
			for y, bits := range rows {
				for b := 0; b < 8; b++ {
					if bits>>(7-b)&1 != 0 {
						out.SetGray(4+8*c+b, 1+10*r+y, color.Gray{0})
					}
				}
			}
		}
	}
	for i, im := range images {
		for y := 0; y < h; y++ {
			copy(out.Pix[(head+y)*out.Stride+w*i:], im.Pix[y*im.Stride:y*im.Stride+w])
		}
	}
	return out, nil
}

func writePNG(path string, im image.Image) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return png.Encode(f, im)
}

// writePreviews writes, into dir: earthrise-before.png (the Floyd-Steinberg
// picture the demo had), earthrise-after-provisional.png (the -dither picture)
// and earthrise-before-after-provisional.png (the two next to each other, headed
// with the method and targets of each and that the new targets are provisional).
func writePreviews(img image.Image, dir string, o options) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	before := fsOptions()
	a := quantiseWith(gray(img), before)
	b := quantiseWith(gray(img), o)
	ia, ib := levelImage(&a, before.values), levelImage(&b, o.values)
	tag := func(v [4]int32) string { return fmt.Sprintf("%d/%d/%d/%d", v[0], v[1], v[2], v[3]) }
	if err := writePNG(filepath.Join(dir, "earthrise-before.png"), ia); err != nil {
		return err
	}
	if err := writePNG(filepath.Join(dir, "earthrise-after-provisional.png"), ib); err != nil {
		return err
	}
	cmp, err := labelled([]*image.Gray{ia, ib}, []string{
		"BEFORE (left): Floyd-Steinberg " + tag(before.values) + "  AFTER (right): " + o.method + " " + tag(o.values),
		"PROVISIONAL: the new targets are from an inflated ruler; host preview, not the glass",
	})
	if err != nil {
		return err
	}
	return writePNG(filepath.Join(dir, "earthrise-before-after-provisional.png"), cmp)
}
