package noise

import "math"

// Clustered onsets (Neyman-Scott): parents arrive as a Poisson process; each parent brings a random number of children, spread over a
// short window after it. Cluster 0 has no children: the onsets are plain Poisson. A higher Cluster step gives more children per parent,
// and the parent rate is lowered by the same factor, so the MEAN event rate stays what the Rate control says while the events bunch.
//
// All of it is integer and table-driven on the audio core: the number of children comes from clusterN (one row per Cluster step, read
// by 6 random bits), their offsets from clusterOff (n sorted uniform offsets in a window of 1, Q15, many rows to pick from), scaled by
// the effect's window. The floating point (how much to lower the parent rate) is done by the New...Params functions on the other core.

// ClusterMax is the top Cluster step.
const ClusterMax = 10

// clusterKidsPerStep is the mean number of children per parent at Cluster step s: 0.6 s, so 6 at the top step (the table truncates the
// count at clusterMaxKids, which lowers the real mean a little: ClusterMeanKids reads the table).
const clusterKidsPerStep = 0.6

// ClusterMeanKids returns the mean number of children per parent at Cluster step level, from the table the audio core draws from.
func ClusterMeanKids(level int) float64 {
	level = min(max(level, 0), ClusterMax)
	var s float64
	for _, n := range clusterN[level] {
		s += float64(n)
	}
	return s / quantiles
}

// poissonQuantile returns the smallest k with P(X <= k) >= u for a Poisson of mean m, at most clusterMaxKids.
func poissonQuantile(m, u float64) uint8 {
	p, cdf := math.Exp(-m), 0.0
	for k := 0; k < clusterMaxKids; k++ {
		cdf += p
		if cdf >= u {
			return uint8(k)
		}
		p *= m / float64(k+1)
	}
	return clusterMaxKids
}

// beginEvent is called as an event starts. If it is a parent (not a child of the cluster in progress) it draws the gap to the next
// parent and its children: how many, and where in the window.
func (e *events) beginEvent() {
	if e.inKid {
		return
	}
	e.parentGap = e.gap()
	e.nkids, e.kid, e.prevOff = 0, 0, 0
	if e.cluster <= 0 {
		return
	}
	n := int32(clusterN[min(e.cluster, ClusterMax)][e.rng.Next()>>26])
	if n == 0 {
		return
	}
	row := int(n-1)*clusterRows + int(e.rng.Next()>>28)
	e.maxKids, e.maxRow = max(e.maxKids, uint16(n)), max(e.maxRow, uint16(row))
	for k := range n {
		// the Q15 fraction times the window can pass 32 bits (32767 x the scratch births' 72,000 samples is 2.36e9): widen it
		e.kidOff[k] = max(int32(int64(clusterOff[row][k])*int64(e.clWin)>>15), k+1) // at least a sample after the parent and after the previous child
	}
	e.nkids = n
}

// nextGap is called as the event ends: the gap to the next child while the cluster has any, then what is left of the gap to the next
// parent (the parents are Poisson on their own, children do not push them back).
func (e *events) nextGap() int32 {
	if e.kid < e.nkids {
		off := e.kidOff[e.kid]
		e.kid++
		e.inKid = true
		g := max(off-e.prevOff, 1)
		e.prevOff = off
		return g
	}
	e.inKid = false
	return max(e.parentGap-e.prevOff, 1)
}
