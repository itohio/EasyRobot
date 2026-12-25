//go:build !race

package buffer

// raceOn is true when the tests are built with -race; see race_on_test.go.
const raceOn = false
