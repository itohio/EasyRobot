//go:build !race

package eager

// raceOn is true when the tests are built with -race. sync.Pool drops one Put in four at random under the race
// detector, so a row that takes a scratch buffer from buffer.Pool is not counted there.
const raceOn = false
