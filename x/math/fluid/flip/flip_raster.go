// Rasterising the liquid into an image.

package flip

// Raster counts the particles over a w×h raster covering the whole box
// (wall ring included), saturating at 255: dst[y*w+x] is how many
// particles sit in that pixel. It is how a display draws the liquid at any
// pixel size; dst must hold w*h bytes.
func (l *Liquid) Raster(dst []uint8, w, h int) {
	dst = dst[:w*h]
	clear(dst)
	// pixels per cell in Q8, so x·w/W needs no divide per particle:
	// (position, 1/256 cell)·(Q8 scale) >> 16 is a pixel
	sx, sy := int32(w<<8/l.W), int32(h<<8/l.H)
	for i := range l.X {
		px := int(int32(l.X[i]) * sx >> 16)
		py := int(int32(l.Y[i]) * sy >> 16)
		if px >= w || py >= h {
			continue
		}
		if k := py*w + px; dst[k] < 255 {
			dst[k]++
		}
	}
}
