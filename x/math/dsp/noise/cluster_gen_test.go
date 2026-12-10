package noise

import (
	"math"
	"sort"
)

// genCluster fills the clustering tables: clusterN, the child count at each Cluster step (Poisson quantiles, mean 0.6 per step, at
// most clusterMaxKids), and clusterOff, for each child count n and each of clusterRows rows, n sorted uniform offsets in Q15 of the
// window (0 is the parent itself, so offsets run 1 to 32767).
func genCluster(n *[ClusterMax + 1][quantiles]uint8, off *[clusterMaxKids * clusterRows][clusterMaxKids]uint16) {
	for s := range n {
		for q := range n[s] {
			if s > 0 {
				n[s][q] = poissonQuantile(clusterKidsPerStep*float64(s), (float64(q)+0.5)/quantiles)
			}
		}
	}
	r := NewRand(0xC1057E4)
	for kids := 1; kids <= clusterMaxKids; kids++ {
		for row := range clusterRows {
			u := make([]float64, kids)
			for i := range u {
				u[i] = unit(&r)
			}
			sort.Float64s(u)
			for i, v := range u {
				off[(kids-1)*clusterRows+row][i] = uint16(math.Max(1, math.Round(v*32767)))
			}
		}
	}
}
