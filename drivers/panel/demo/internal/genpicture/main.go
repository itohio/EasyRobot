// Command genpicture writes the demo's Picture scene: the Apollo 8 Earthrise
// photograph (NASA, public domain) cropped to 4:3 around the Earth and the
// horizon, scaled to 400×300 by 5×5 averaging, levelled, dithered (left half
// Floyd–Steinberg, right half Atkinson), cut by a 1 px hairline at x 200 and
// labelled in 5 px type. It writes the 15,000-byte packed bitmap (bit 7 the
// leftmost pixel, 1 white) as a Go string constant, so the firmware keeps it
// in flash and computes nothing. With -mode grey it writes the four-grey
// picture instead: the same crop quantised to four levels with a gamma-aware
// blue-noise dither (-dither fs: Floyd–Steinberg error diffusion), as two 15,000-byte planes whose bit pairs pick the four
// pair states of the controller's tables (uc8179.GreyPair, the one level-to-pair map),
// plus the strip of the ramp that is added at 10 s. Run it with go generate in
// drivers/panel/demo.
package main

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"image"
	"image/color"
	_ "image/jpeg"
	"os"

	"tinygo.org/x/tinyfont"
)

const (
	w, h     = 400, 300
	rowBytes = w / 8
	// The crop of the 2400×2400 original: 2000×1500, so every output pixel is
	// 5×5 source pixels. It puts the Earth on the hairline and keeps the horizon.
	cropX, cropY = 362, 850
	scale        = 5
	// levels: the Moon is mid grey; stretch 0–200 to 0–255 so it dithers lighter.
	levelsMax = 200
	hairlineX = 200
)

// sourceSHA is the SHA-256 of the source photograph, NASA AS08-14-2383.
const sourceSHA = "24fd2a4f833534ca6741ed96d03b028ac1d8fda2cd129ded4d208535f541d4da"

// sourcePath is the source photograph: the -src flag, or $EARTHRISE_JPG when
// the flag is empty. There is no default path: the 311 KB photograph is not in
// the tree, and neither is a guess at where a checkout keeps it.
func sourcePath(flagValue string) (string, error) {
	if flagValue != "" {
		return flagValue, nil
	}
	if p := os.Getenv("EARTHRISE_JPG"); p != "" {
		return p, nil
	}
	return "", errors.New("no source photograph: give -src <file> or set EARTHRISE_JPG to NASA AS08-14-2383 (SHA-256 " + sourceSHA + ")")
}

func decode(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	return img, err
}

// gray is the cropped, scaled and levelled picture, 0–255 a pixel.
func gray(img image.Image) *[w * h]int32 {
	var g [w * h]int32
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			var sum int32
			for dy := 0; dy < scale; dy++ {
				for dx := 0; dx < scale; dx++ {
					r, gg, b, _ := img.At(cropX+x*scale+dx, cropY+y*scale+dy).RGBA()
					sum += int32((299*(r>>8) + 587*(gg>>8) + 114*(b>>8)) / 1000)
				}
			}
			v := sum / (scale * scale) * 255 / levelsMax
			g[y*w+x] = min(v, 255)
		}
	}
	return &g
}

// tap is one error-diffusion neighbour: its offset and its share, in 1/den.
type tap struct{ dx, dy, n int32 }

var (
	floydSteinberg = []tap{{1, 0, 7}, {-1, 1, 3}, {0, 1, 5}, {1, 1, 1}}                       // /16
	atkinson       = []tap{{1, 0, 1}, {2, 0, 1}, {-1, 1, 1}, {0, 1, 1}, {1, 1, 1}, {0, 2, 1}} // /8
)

// dither quantises columns x0…x1-1 of g in place to 0 or 255, diffusing the
// error with taps (share n/den) inside those columns only.
func dither(g *[w * h]int32, x0, x1 int32, taps []tap, den int32) {
	for y := int32(0); y < h; y++ {
		for x := x0; x < x1; x++ {
			old := g[y*w+x]
			nv := int32(0)
			if old >= 128 {
				nv = 255
			}
			g[y*w+x] = nv
			e := old - nv
			for _, t := range taps {
				nx, ny := x+t.dx, y+t.dy
				if nx >= x0 && nx < x1 && ny < h {
					g[ny*w+nx] += e * t.n / den
				}
			}
		}
	}
}

// label draws s in the 5 px Picopixel face with its baseline at y and its
// left edge at x, on a white plate one pixel larger on each side.
type bitmap [h * rowBytes]byte

func (b *bitmap) set(x, y int, white bool) {
	if x < 0 || x >= w || y < 0 || y >= h {
		return
	}
	if white {
		b[y*rowBytes+x/8] |= 0x80 >> (x % 8)
	} else {
		b[y*rowBytes+x/8] &^= 0x80 >> (x % 8)
	}
}

type pen struct{ b *bitmap }

func (p pen) Size() (int16, int16)              { return w, h }
func (p pen) Display() error                    { return nil }
func (p pen) SetPixel(x, y int16, c color.RGBA) { p.b.set(int(x), int(y), c.R > 127) }

func (b *bitmap) label(x, base int, s string) {
	adv := 0
	for _, ch := range s {
		adv += int(tinyfont.Picopixel.GetGlyph(ch).Info().XAdvance)
	}
	for yy := base - 6; yy <= base+2; yy++ {
		for xx := x - 2; xx < x+adv+1; xx++ {
			b.set(xx, yy, true)
		}
	}
	px := pen{b}
	for _, ch := range s {
		g := tinyfont.Picopixel.GetGlyph(ch)
		g.Draw(px, int16(x), int16(base), color.RGBA{A: 255})
		x += int(g.Info().XAdvance)
	}
}

// render makes the packed bitmap.
func render(img image.Image) []byte {
	g := gray(img)
	dither(g, 0, hairlineX, floydSteinberg, 16)
	dither(g, hairlineX+1, w, atkinson, 8)
	var b bitmap
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			b.set(x, y, g[y*w+x] == 255)
		}
	}
	for y := 0; y < h; y++ {
		b.set(hairlineX, y, false)
	}
	b.label(6, 296, "FLOYD-STEINBERG")
	b.label(w-6-textWidth("ATKINSON"), 296, "ATKINSON")
	return b[:]
}

func textWidth(s string) int {
	n := 0
	for _, ch := range s {
		n += int(tinyfont.Picopixel.GetGlyph(ch).Info().XAdvance)
	}
	return n
}

// source is the Go file: the bitmap as a string constant, one row a line.
func source(bm []byte) []byte {
	var out bytes.Buffer
	out.WriteString("// Code generated by internal/genpicture; DO NOT EDIT.\n\n")
	out.WriteString("package demo\n\n")
	out.WriteString("// pictureBits is scene 3's 400×300 bitmap, packed 1 bit a pixel (bit 7 the\n")
	out.WriteString("// leftmost, 1 white), 15,000 bytes. It is a string constant so it stays in flash.\n")
	out.WriteString("const pictureBits = \"\" +\n")
	for y := 0; y < h; y++ {
		out.WriteString("\t\"")
		for _, c := range bm[y*rowBytes : (y+1)*rowBytes] {
			fmt.Fprintf(&out, "\\x%02x", c)
		}
		out.WriteString("\"")
		if y < h-1 {
			out.WriteString(" +")
		}
		out.WriteString("\n")
	}
	return out.Bytes()
}

func main() {
	src := flag.String("src", "", "the source photograph (not in the tree); $EARTHRISE_JPG when empty")
	out := flag.String("out", "picture_data.go", "the Go file to write")
	mode := flag.String("mode", "bit", "bit: the split-dither bitmap; grey: the four-grey planes and ramp strip; preview: host PNGs of the four-grey picture, shipped method and -dither next to each other, written into the directory -out")
	levels := flag.String("levels", "", "the four targets, white to black, 0-255 (grey, preview); empty: "+glassLevels+" for bluenoise, "+nominalLevels+" for fs")
	method := flag.String("dither", "bluenoise", "grey, preview: bluenoise, the gamma-aware blue-noise ordered dither; fs, the Floyd-Steinberg the picture had before")
	gamma := flag.Float64("gamma", 2.2, "bluenoise: the levelled picture's display gamma")
	flag.Parse()
	opt, err := parseOptions(*levels, *method, *gamma)
	if err != nil {
		fmt.Fprintln(os.Stderr, "genpicture:", err)
		os.Exit(2)
	}
	path, err := sourcePath(*src)
	if err != nil {
		fmt.Fprintln(os.Stderr, "genpicture:", err)
		os.Exit(2)
	}
	img, err := decode(path)
	if err != nil {
		fmt.Fprintln(os.Stderr, "genpicture:", err)
		os.Exit(1)
	}
	data := source(render(img))
	switch *mode {
	case "grey":
		data = greySource(renderGreyWith(img, opt))
	case "preview":
		if err := writePreviews(img, *out, opt); err != nil {
			fmt.Fprintln(os.Stderr, "genpicture:", err)
			os.Exit(1)
		}
		return
	}
	if err := os.WriteFile(*out, data, 0o644); err != nil {
		fmt.Fprintln(os.Stderr, "genpicture:", err)
		os.Exit(1)
	}
}
