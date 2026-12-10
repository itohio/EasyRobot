package noise

// IndexLimit is the exclusive limit of every table index the effects keep a health counter for: a counter at or over its limit means an
// out-of-range read happened (the reads are bounds-checked on the host, so there it panics; on the board an overrun would read what is
// next to the table). The counters themselves are MaxIndex on Pops, Dust and Scratch and MaxCluster on any of the three.
var IndexLimit = struct {
	Thump, Crack, Dust, ScratchHit, ScratchProfile, ScratchLength, ClusterKids, ClusterRow int
}{
	Thump: popLen, Crack: crackLen, Dust: dustLen, ScratchHit: scratchLen, ScratchProfile: profilePts, ScratchLength: quantiles,
	ClusterKids: clusterMaxKids + 1, ClusterRow: clusterMaxKids * clusterRows,
}
