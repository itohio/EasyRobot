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
// each level drawn at the grey its target says. The shipped method is dithered
// to its nominal targets (that is what is in picture_grey_data.go) and shown at
// the glass's grey for each level, so the two pictures compare as the glass
// would show them.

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

// writePreviews writes, into dir: earthrise-current.png (the shipped method),
// earthrise-<method>-provisional.png and earthrise-compare-provisional.png (the
// two next to each other, headed with what they are and that the targets are
// provisional).
func writePreviews(img image.Image, dir string, o options) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	cur := defaults()
	a := quantiseWith(gray(img), cur)
	b := quantiseWith(gray(img), o)
	ia, ib := levelImage(&a, o.values), levelImage(&b, o.values)
	t := o.values
	tag := fmt.Sprintf("%d/%d/%d/%d", t[0], t[1], t[2], t[3])
	if err := writePNG(filepath.Join(dir, "earthrise-current.png"), ia); err != nil {
		return err
	}
	if err := writePNG(filepath.Join(dir, "earthrise-"+o.method+"-provisional.png"), ib); err != nil {
		return err
	}
	cmp, err := labelled([]*image.Gray{ia, ib}, []string{
		"PROVISIONAL preview, host only: levels drawn at " + tag + " (the inflated ruler, not the glass)",
		"LEFT: shipped Floyd-Steinberg   RIGHT: " + o.method + " dither in linear light",
	})
	if err != nil {
		return err
	}
	return writePNG(filepath.Join(dir, "earthrise-compare-provisional.png"), cmp)
}
