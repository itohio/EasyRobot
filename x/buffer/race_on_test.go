//go:build race

package buffer

// raceOn is true when the tests are built with -race. sync.Pool drops one Put in four at random under the race
// detector, so a test that counts the allocations of a Get/Put cycle is skipped there.
const raceOn = true
