package mt

import (
	"errors"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/workers"
)

// Execute panics with the pool's error when the pool refuses the job; the message names this package, workers/mt.
func TestExecutePanicsNamingThisPackageWhenThePoolFails(t *testing.T) {
	pool.Close()
	defer func() {
		if err := pool.Init(); err != nil {
			t.Fatalf("restarting the pool: %v", err)
		}
	}()

	var got any
	func() {
		defer func() { got = recover() }()
		Execute(10, func(start, end int) {})
	}()
	err, ok := got.(error)
	if !ok {
		t.Fatalf("Execute on a closed pool: recovered %v, want an error panic", got)
	}
	if !errors.Is(err, workers.ErrPoolClosed) {
		t.Errorf("panic %q does not wrap workers.ErrPoolClosed", err)
	}
	if !strings.HasPrefix(err.Error(), "workers/mt: ") {
		t.Errorf("panic message %q, want it to begin %q (the package's path, not its old name)", err, "workers/mt: ")
	}
}

func TestExecuteStillRunsAfterThePoolWasRestarted(t *testing.T) {
	total := 1000
	hit := make([]int32, total)
	Execute(total, func(start, end int) {
		for i := start; i < end; i++ {
			hit[i]++
		}
	})
	for i, n := range hit {
		if n != 1 {
			t.Fatalf("index %d visited %d times", i, n)
		}
	}
}
