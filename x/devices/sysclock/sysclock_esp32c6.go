//go:build esp32c6

package sysclock

import "machine"

// Set accepts only the clock the C6 already runs, 160 MHz (MHz160), and writes nothing: TinyGo has no setter for the C6 and its runtime sets the
// clock tree once at start-up (runtime_esp32c6.go:55-60). Any other plan is refused, not approximated.
func Set(p Plan) error { return c6Check(p, machine.CPUFrequency()) }
