//go:build race

package graph

// raceEnabled: under -race sync.Pool drops items at random and the runtime allocates for the detector, so allocation counts are not meaningful.
const raceEnabled = true
