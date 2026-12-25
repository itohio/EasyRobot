package graph

import (
	"testing"
	"time"
)

// deadline makes the whole run fail if the calling test is still going after 20 s; call it as `defer deadline(t)()`.
func deadline(t *testing.T) func() {
	timer := time.AfterFunc(20*time.Second, func() { panic(t.Name() + ": did not finish within 20s") })
	return func() { timer.Stop() }
}
