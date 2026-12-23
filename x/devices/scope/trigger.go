package scope

// Trigger returns the start of a trace of width samples in snap: the first rising zero crossing (the mean of the four samples before it
// is negative, of the four from it on positive) in the older part of snap, so that a whole trace follows it. ok is false when there is
// none (silence, a constant, or a signal slower than the window); the trace then starts at the middle of the older part. It runs on the
// display core and uses no memory of its own.
func Trigger(snap []int16, width int) (start int, ok bool) {
	last := len(snap) - width
	for i := 4; i < last && i+4 <= len(snap); i++ {
		if snap[i-1] < 0 && snap[i] >= 0 {
			var before, after int
			for k := 1; k <= 4; k++ {
				before += int(snap[i-k])
				after += int(snap[i+k-1])
			}
			if before < 0 && after > 0 {
				return i, true
			}
		}
	}
	return max(last/2, 0), false
}

// Gain returns the power of two (1, 2, ... 64) that scales the trace's peak to at most full height, and so the trace is not tiny for a
// quiet input: peak is the trace's largest |sample|. It is the g that tinygui's draw.Plot takes.
func Gain(peak int) int {
	g := 1
	for g < 64 && peak*g*2 <= 32767 {
		g *= 2
	}
	return g
}
