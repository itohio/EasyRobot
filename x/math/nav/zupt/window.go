package zupt

// ringLen is how many samples of the world acceleration, and of the wrapped
// velocity and position, are kept: twice the window (the rest before the
// window gives the wrapped drift) at 100 Hz. A window that needs more is cut
// to ringLen/2-1 samples.
const ringLen = 320

// window is the last Window seconds of the wrapped estimator's output, in samples, with the sums of the world
// acceleration over its two halves: what the window test and the end of a rest read.
type window struct {
	n, h2 int // the window's samples, and its newer half's
	hn    int // samples pushed
	aHist [ringLen][3]float32
	vHist [ringLen][3]float32
	pHist [ringLen][3]float32
	sumA  [3]float32 // the older half's world acceleration summed
	sumB  [3]float32 // the newer half's
}

// clear forgets the samples, in place (a composite literal of the whole window would be built on the heap on a
// microcontroller).
func (w *window) clear() {
	w.n, w.h2, w.hn = 0, 0, 0
	w.sumA, w.sumB = [3]float32{}, [3]float32{}
	w.aHist, w.vHist, w.pHist = [ringLen][3]float32{}, [ringLen][3]float32{}, [ringLen][3]float32{}
}

// size sets the window to seconds at a sample interval of dt: at least 2 samples, at most ringLen/2-1.
func (w *window) size(dt, seconds float32) {
	w.n = min(int(seconds/dt+0.5), ringLen/2-1)
	w.n = max(w.n, 2)
	w.h2 = w.n / 2
}

// push adds one sample: the world acceleration aw (less gravity) and the wrapped velocity vE and position pE. It
// reports whether it was the first sample since clear.
func (w *window) push(aw, vE, pE [3]float32) (first bool) {
	first = w.hn == 0
	k := w.hn
	mid, old := w.aHist[(k-w.h2+ringLen)%ringLen], w.aHist[(k-w.n+ringLen)%ringLen]
	for i := range aw {
		if k-w.h2 < 0 {
			mid[i] = 0
		}
		if k-w.n < 0 {
			old[i] = 0
		}
		w.sumB[i] += aw[i] - mid[i]
		w.sumA[i] += mid[i] - old[i]
	}
	w.aHist[k%ringLen], w.vHist[k%ringLen], w.pHist[k%ringLen] = aw, vE, pE
	w.hn++
	return first
}

// back is the ring index of the sample lag samples before the newest.
func (w *window) back(lag int) int { return (w.hn - 1 - lag + ringLen) % ringLen }

// settled is the window test (SPEC.md, 3): the world acceleration's mean over the newer half differs from the older
// half's by less than StepAccel, and the wrapped velocity's second difference over the window, with vE the newest, is
// under StepVel. It is false until the window is full.
func (w *window) settled(c *Config, vE [3]float32) bool {
	if w.hn <= w.n {
		return false
	}
	k := w.hn - 1
	vMid, vOld := w.vHist[(k-w.h2+ringLen)%ringLen], w.vHist[(k-w.n+ringLen)%ringLen]
	var mA, mB, d2 [3]float32
	for i := range mA {
		mA[i] = w.sumA[i] / float32(w.n-w.h2)
		mB[i] = w.sumB[i] / float32(w.h2)
		d2[i] = vE[i] - 2*vMid[i] + vOld[i]
	}
	return dist2(mA, mB) < c.StepAccel*c.StepAccel && norm2(d2) < c.StepVel*c.StepVel
}
