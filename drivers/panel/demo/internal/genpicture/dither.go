package main

import (
	"errors"
	"math"
	"strconv"
	"strings"
)

// The four-grey picture's dither is a choice of method and of targets.
//
//	-dither fs        Floyd-Steinberg error diffusion on the levelled picture, as
//	                  it is, against the targets: the method the picture had
//	                  until PANEL-STILL-6 (-levels 255,170,85,0 reproduces it).
//	-dither bluenoise (default) gamma-aware blue-noise ordered dither: the levelled picture
//	                  and the four targets are taken from their display gamma to
//	                  linear light, and each pixel picks between the two levels
//	                  around it by a threshold from a blue-noise mask.
//
// -levels gives the four targets, white to black, 0-255; empty is the method's
// own (glassLevels for bluenoise, nominalLevels for fs). For fs they are the
// values the levelled picture is compared with. For bluenoise they are the reflectances the
// glass shows for the four levels, on the same 0-255 display scale as the
// picture: the dither takes both from that scale to linear light and keeps the
// mean light of every neighbourhood equal to the picture's, which an error
// diffusion run in encoded values does not.

// glassLevels are the targets of the shipped picture: the four greys the glass
// shows for the levels, white to black, on the picture's 0-255 display scale.
// PROVISIONAL: 255/180/89/0 came from an inflated ruler (PANEL-STILL-10); page R
// of the clean-ruler run (cmd/still4) replaces them, here and nowhere else.
const glassLevels = "255,180,89,0"

// nominalLevels are the targets the Floyd-Steinberg picture was made at before
// (-dither fs, the levels the picture is compared with).
const nominalLevels = "255,170,85,0"

// options is how the four-grey picture is quantised.
type options struct {
	values [4]int32 // the four targets, white first
	method string   // "fs" or "bluenoise"
	gamma  float64  // the picture's display gamma, bluenoise only
}

// defaults is the method and targets of the committed data: blue noise at
// glassLevels.
func defaults() options {
	v, err := parseLevels(glassLevels)
	if err != nil {
		panic(err)
	}
	return options{values: v, method: "bluenoise", gamma: 2.2}
}

// fsOptions is the method the picture had before: Floyd-Steinberg at the
// nominal targets.
func fsOptions() options { return options{values: greyValue, method: "fs", gamma: 2.2} }

// parseLevels reads "255,180,89,0": four values, strictly descending, 0-255.
func parseLevels(s string) (v [4]int32, err error) {
	f := strings.Split(s, ",")
	if len(f) != 4 {
		return v, errors.New("levels: want four comma-separated values, white to black")
	}
	for i, x := range f {
		n, err := strconv.Atoi(strings.TrimSpace(x))
		if err != nil || n < 0 || n > 255 {
			return v, errors.New("levels: each value is 0 to 255")
		}
		v[i] = int32(n)
		if i > 0 && v[i] >= v[i-1] {
			return v, errors.New("levels: the values must descend from white to black")
		}
	}
	return v, nil
}

// parseOptions checks the flags.
func parseOptions(levels, method string, gamma float64) (options, error) {
	if levels == "" {
		levels = glassLevels
		if method == "fs" {
			levels = nominalLevels
		}
	}
	v, err := parseLevels(levels)
	if err != nil {
		return options{}, err
	}
	if method != "fs" && method != "bluenoise" {
		return options{}, errors.New("dither: fs or bluenoise")
	}
	if gamma < 1 || gamma > 3 {
		return options{}, errors.New("gamma: 1 to 3")
	}
	return options{values: v, method: method, gamma: gamma}, nil
}

// quantiseWith quantises the levelled picture g (which fs changes in place) to
// level numbers 0 (white) to 3 (black) by the method.
func quantiseWith(g *[w * h]int32, o options) [w * h]uint8 {
	if o.method == "bluenoise" {
		return quantiseBlue(g, o.values, o.gamma, blueMask())
	}
	return quantiseTo(g, o.values)
}

// The blue-noise mask: a maskSize x maskSize tile (tiled across the frame) of
// ranks 0 to maskSize^2-1, a permutation, whose every threshold set (the pixels
// with a rank under k) is spread as evenly as the tile allows. It is made by the
// void-and-cluster method (R. Ulichney, "The void-and-cluster method for dither
// array generation", SPIE 1913, 1993; a published algorithm, no mask file is
// copied) with a Gaussian of sigma 1.5 on the torus, in integer arithmetic so
// that the mask is the same on every machine.
const (
	maskSize = 64
	maskN    = maskSize * maskSize
	maskR    = 7 // kernel radius, 4.7 sigma
)

var (
	maskKernel [2*maskR + 1][2*maskR + 1]int64
	maskCache  *[maskN]uint16
)

func init() {
	for dy := -maskR; dy <= maskR; dy++ {
		for dx := -maskR; dx <= maskR; dx++ {
			d2 := float64(dx*dx + dy*dy)
			maskKernel[dy+maskR][dx+maskR] = int64(math.Round(1e6 * math.Exp(-d2/(2*1.5*1.5))))
		}
	}
}

// energy of a set of pixels: for every pixel, the Gaussian-weighted count of
// the members around it.
type energy [maskN]int64

func (e *energy) add(p int, sign int64) {
	px, py := p%maskSize, p/maskSize
	for dy := -maskR; dy <= maskR; dy++ {
		row := ((py + dy + maskSize) % maskSize) * maskSize
		for dx := -maskR; dx <= maskR; dx++ {
			e[row+(px+dx+maskSize)%maskSize] += sign * maskKernel[dy+maskR][dx+maskR]
		}
	}
}

// tightestCluster is the member pixel with the most energy around it, voidest
// the non-member with the least; the first of equals, so the mask is fixed.
func tightestCluster(e *energy, set *[maskN]bool) int {
	best, be := -1, int64(-1)
	for p := range e {
		if set[p] && e[p] > be {
			best, be = p, e[p]
		}
	}
	return best
}

func voidest(e *energy, set *[maskN]bool) int {
	best, be := -1, int64(math.MaxInt64)
	for p := range e {
		if !set[p] && e[p] < be {
			best, be = p, e[p]
		}
	}
	return best
}

// blueMask returns the ranks of the blue-noise mask, made once.
func blueMask() *[maskN]uint16 {
	if maskCache != nil {
		return maskCache
	}
	var ones, zeros energy
	var set [maskN]bool
	flip := func(p int, on bool) {
		set[p] = on
		if on {
			ones.add(p, 1)
			zeros.add(p, -1)
		} else {
			ones.add(p, -1)
			zeros.add(p, 1)
		}
	}
	for p := range zeros {
		zeros.add(p, 1)
	}
	// The prototype: a tenth of the pixels from a fixed generator, relaxed until
	// removing the tightest cluster and filling the largest void pick the same
	// pixel.
	rng := uint64(0x9E3779B97F4A7C15)
	next := func() uint64 {
		rng ^= rng << 13
		rng ^= rng >> 7
		rng ^= rng << 17
		return rng
	}
	n0 := maskN / 10
	for c := 0; c < n0; {
		p := int(next() % maskN)
		if !set[p] {
			flip(p, true)
			c++
		}
	}
	for {
		c := tightestCluster(&ones, &set)
		flip(c, false)
		v := voidest(&ones, &set)
		flip(v, true)
		if v == c {
			break
		}
	}
	var rank [maskN]uint16
	proto := set
	protoOnes, protoZeros := ones, zeros
	// Phase 1: from the prototype, remove the tightest cluster, ranks n0-1 to 0.
	for r := n0 - 1; r >= 0; r-- {
		c := tightestCluster(&ones, &set)
		rank[c] = uint16(r)
		flip(c, false)
	}
	// Phase 2: from the prototype, fill the largest void, ranks n0 to half.
	set, ones, zeros = proto, protoOnes, protoZeros
	r := n0
	for ; r < maskN/2; r++ {
		v := voidest(&ones, &set)
		rank[v] = uint16(r)
		flip(v, true)
	}
	// Phase 3: the rest, by the tightest cluster of the zeros.
	for ; r < maskN; r++ {
		best, be := -1, int64(-1)
		for p := range zeros {
			if !set[p] && zeros[p] > be {
				best, be = p, zeros[p]
			}
		}
		rank[best] = uint16(r)
		flip(best, true)
	}
	maskCache = &rank
	return maskCache
}

// quantiseBlue is the blue-noise ordered dither in linear light. The levelled
// picture g and the targets (0-255, display gamma) become light, 255*(v/255)^gamma;
// a pixel between the light of two adjacent levels takes the darker one when its
// share of the way down exceeds the threshold the mask gives its place.
func quantiseBlue(g *[w * h]int32, values [4]int32, gamma float64, mask *[maskN]uint16) (lv [w * h]uint8) {
	var lin [4]float64
	for i, v := range values {
		lin[i] = 255 * math.Pow(float64(v)/255, gamma)
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			l := 255 * math.Pow(float64(g[y*w+x])/255, gamma)
			lv[y*w+x] = blueLevel(l, lin, (float64(mask[(y%maskSize)*maskSize+x%maskSize])+0.5)/maskN)
		}
	}
	return lv
}

// blueLevel picks the level for light l (0-255) against threshold t in (0,1):
// the lighter level of the pair around l unless l's share of the way to the
// darker one exceeds t.
func blueLevel(l float64, light [4]float64, t float64) uint8 {
	if l >= light[0] {
		return 0
	}
	if l <= light[3] {
		return 3
	}
	k := 0
	for l < light[k+1] {
		k++
	}
	share := (light[k] - l) / (light[k] - light[k+1])
	if share > t {
		return uint8(k + 1)
	}
	return uint8(k)
}
