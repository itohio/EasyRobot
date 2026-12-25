//go:build race

package graph_test

// raceOn: under -race sync.Pool drops items at random, so a reused child map is not reused on every call.
const raceOn = true
