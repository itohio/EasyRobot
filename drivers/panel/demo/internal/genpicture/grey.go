package main

import (
	"bytes"
	"fmt"
	"image"
	"os"
	"regexp"
	"strconv"
	"strings"
)

// greyPair is the one table that maps a level to the pair of plane bits the
// controller sees: {bit in the plane written to 0x10 (old), bit in the plane
// written to 0x13 (new)}, 1 = white in a plane (as in the 1-bit frames). The
// level is 0 white, 1 light grey, 2 dark grey, 3 black. The pair picks the
// controller's table: (1,1) WW, (1,0) WB, (0,1) BW, (0,0) BB; the inferred grey
// order is white < WB < BW < black (PANEL-GRAY-3, section 2, final pulses
// `VDL 4, VDH 1` for WB against `VDL 3, VDH 4` for BW). PANEL-LADDER-1 settles
// which pair is which grey on this glass: if the photographs reorder them, this
// table is the only line that changes (then go generate).
//
// The PANEL-GRAY-3 ladder table writes its pairs with 0 for white; the planes
// here follow the 1-bit frames' convention, 1 for white, so its (0,1) WB is
// (1,0) here.
var greyPair = [4][2]byte{
	{1, 1}, // 0 white: WW
	{1, 0}, // 1 light grey: WB
	{0, 1}, // 2 dark grey: BW
	{0, 0}, // 3 black: BB
}

// greyValue is the 0–255 value a level stands for in the quantiser.
var greyValue = [4]int32{255, 170, 85, 0}

// The ramp frame, made at 10 s, has its own band apart from the picture: the
// bottom of the glass, y 256-299, full width, white, with no picture in it. A 2 px
// black rule at y 256-257 separates it from the picture. Four 64×28 patches, a
// 1 px black border and an interior of one level each (white, light, dark,
// black), sit 12 px apart, centred, at y 261-288, with a font8x8 label under each
// at y 290-297. The strip is the band, full width, the rows the planes carry.
const (
	bandY0, bandY1 = 256, 299
	ruleRows       = 2
	patchY, patchW = 261, 64
	patchH         = 28
	labelY         = 290
	stripY0        = bandY0
	stripRows      = bandY1 - bandY0 + 1
	stripBytes     = rowBytes
)

var (
	patchX      = [4]int{54, 130, 206, 282}
	patchLabels = [4]string{"WHITE", "LIGHT", "DARK", "BLACK"}
)

// greyImage is the four-level picture and everything made from it.
type greyImage struct {
	levels     [w * h]uint8 // the quantised picture
	ramp       [w * h]uint8 // the same with the plate, patches and label
	plane      [2][]byte    // levels as two planes: 0x10 and 0x13
	stripPlane [2][]byte    // the ramp image's plate rows, x 0–191, as two planes
}

// quantise maps the levelled picture to four levels with Floyd–Steinberg error
// diffusion over the whole frame.
func quantise(g *[w * h]int32) (lv [w * h]uint8) {
	for y := int32(0); y < h; y++ {
		for x := int32(0); x < w; x++ {
			old := g[y*w+x]
			best, bd := 0, int32(1<<30)
			for l, v := range greyValue {
				if d := abs(old - v); d < bd {
					best, bd = l, d
				}
			}
			lv[y*w+x] = uint8(best)
			e := old - greyValue[best]
			for _, t := range floydSteinberg {
				nx, ny := x+t.dx, y+t.dy
				if nx >= 0 && nx < w && ny < h {
					g[ny*w+nx] += e * t.n / 16
				}
			}
		}
	}
	return lv
}

func abs(v int32) int32 {
	if v < 0 {
		return -v
	}
	return v
}

// planes packs levels' rows y0…y0+rows-1, byte columns 0…cols-1, into the two
// planes (bit 7 the leftmost pixel).
func planes(lv *[w * h]uint8, y0, rows, cols int) (p [2][]byte) {
	for i := range p {
		p[i] = make([]byte, rows*cols)
	}
	for y := 0; y < rows; y++ {
		for x := 0; x < cols*8; x++ {
			pair := greyPair[lv[(y0+y)*w+x]]
			for i := range p {
				if pair[i] == 1 {
					p[i][y*cols+x/8] |= 0x80 >> (x % 8)
				}
			}
		}
	}
	return p
}

// font8x8Glyphs reads the 8-row bitmaps of font8x8.go (the demo's own face, one
// source for the glyphs): rune to eight rows, bit 7 the leftmost pixel.
func font8x8Glyphs() (map[rune][8]byte, error) {
	var data []byte
	var err error
	for _, p := range []string{"font8x8.go", "../../font8x8.go"} {
		if data, err = os.ReadFile(p); err == nil {
			break
		}
	}
	if err != nil {
		return nil, err
	}
	re := regexp.MustCompile(`Rune: (\d+),.*?Bitmaps: \[\]uint8\{([^}]*)\}`)
	m := map[rune][8]byte{}
	for _, g := range re.FindAllStringSubmatch(string(data), -1) {
		r, _ := strconv.Atoi(g[1])
		var rows [8]byte
		for i, f := range strings.Split(g[2], ",") {
			v, err := strconv.ParseUint(strings.TrimSpace(f), 0, 8)
			if err != nil || i >= 8 {
				return nil, fmt.Errorf("font8x8.go: glyph %d: bad bitmap %q", r, g[2])
			}
			rows[i] = byte(v)
		}
		m[rune(r)] = rows
	}
	return m, nil
}

func fillLevel(lv *[w * h]uint8, x0, y0, x1, y1 int, l uint8) {
	for y := y0; y <= y1; y++ {
		for x := x0; x <= x1; x++ {
			lv[y*w+x] = l
		}
	}
}

// renderGrey makes the four-level picture, its two planes, and the ramp frame.
func renderGrey(img image.Image) *greyImage {
	g := &greyImage{}
	f := gray(img)
	g.levels = quantise(f)
	g.plane = planes(&g.levels, 0, h, rowBytes)

	glyphs, err := font8x8Glyphs()
	if err != nil {
		panic(err)
	}
	g.ramp = g.levels
	fillLevel(&g.ramp, 0, bandY0, w-1, bandY1, 0)            // the band: white, no picture
	fillLevel(&g.ramp, 0, bandY0, w-1, bandY0+ruleRows-1, 3) // the rule
	for i, x := range patchX {
		fillLevel(&g.ramp, x, patchY, x+patchW-1, patchY+patchH-1, 3)            // the border
		fillLevel(&g.ramp, x+1, patchY+1, x+patchW-2, patchY+patchH-2, uint8(i)) // the interior
		lx := x + (patchW-8*len(patchLabels[i]))/2
		for c, ch := range patchLabels[i] {
			rows, ok := glyphs[ch]
			if !ok {
				panic(fmt.Sprintf("font8x8.go has no glyph %q", ch))
			}
			for r, bits := range rows {
				for b := 0; b < 8; b++ {
					if bits>>(7-b)&1 != 0 {
						g.ramp[(labelY+r)*w+lx+8*c+b] = 3
					}
				}
			}
		}
	}
	g.stripPlane = planes(&g.ramp, stripY0, stripRows, stripBytes)
	return g
}

// decode is the level the planes give at (x, y).
func (g *greyImage) decode(x, y int) uint8 { return decodePair(g.plane[0], g.plane[1], rowBytes, x, y) }

// rampDecode is the level the picture with the ramp gives at (x, y): the
// strip's planes inside the strip, the picture's outside.
func (g *greyImage) rampDecode(x, y int) uint8 {
	if y >= stripY0 && y < stripY0+stripRows {
		return decodePair(g.stripPlane[0], g.stripPlane[1], stripBytes, x, y-stripY0)
	}
	return g.decode(x, y)
}

func decodePair(a, b []byte, cols, x, y int) uint8 {
	o := a[y*cols+x/8] >> (7 - x%8) & 1
	n := b[y*cols+x/8] >> (7 - x%8) & 1
	for l, p := range greyPair {
		if p[0] == o && p[1] == n {
			return uint8(l)
		}
	}
	panic("pair is no level")
}

func writeConst(out *bytes.Buffer, name, doc string, p []byte, cols int) {
	fmt.Fprintf(out, "%s\nconst %s = \"\" +\n", doc, name)
	rows := len(p) / cols
	for y := 0; y < rows; y++ {
		out.WriteString("\t\"")
		for _, c := range p[y*cols : (y+1)*cols] {
			fmt.Fprintf(out, "\\x%02x", c)
		}
		out.WriteString("\"")
		if y < rows-1 {
			out.WriteString(" +")
		}
		out.WriteString("\n")
	}
	out.WriteString("\n")
}

// greySource is the Go file of the four-grey picture.
func greySource(g *greyImage) []byte {
	var out bytes.Buffer
	out.WriteString("// Code generated by internal/genpicture -mode grey; DO NOT EDIT.\n\n")
	out.WriteString("package demo\n\n")
	out.WriteString("// greyPair is the one level-to-pair table (generator: greyPair): per level, 0 white,\n")
	out.WriteString("// 1 light grey, 2 dark grey, 3 black, the bit in the plane written to 0x10 and the bit in\n")
	out.WriteString("// the plane written to 0x13, 1 = white in a plane.\n")
	out.WriteString("var greyPair = [4][2]byte{\n")
	for l, p := range greyPair {
		fmt.Fprintf(&out, "\t{%d, %d}, // %d\n", p[0], p[1], l)
	}
	out.WriteString("}\n\n")
	fmt.Fprintf(&out, "// The ramp strip: rows rampY0 … rampY0+rampRows-1, byte columns 0 … rampBytes-1.\nconst (\n\trampY0    = %d\n\trampRows  = %d\n\trampBytes = %d\n)\n\n", stripY0, stripRows, stripBytes)
	writeConst(&out, "pictureGreyOld", "// pictureGreyOld is the four-grey picture's plane for 0x10, 400×300 packed 1 bit a\n// pixel (bit 7 the leftmost), 15,000 bytes, a string constant so it stays in flash.", g.plane[0], rowBytes)
	writeConst(&out, "pictureGreyNew", "// pictureGreyNew is its plane for 0x13.", g.plane[1], rowBytes)
	writeConst(&out, "rampOld", "// rampOld is the ramp strip's plane for 0x10.", g.stripPlane[0], stripBytes)
	writeConst(&out, "rampNew", "// rampNew is the ramp strip's plane for 0x13.", g.stripPlane[1], stripBytes)
	return append(bytes.TrimRight(out.Bytes(), "\n"), '\n')
}
