package link

import (
	"context"
	"net"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/itohio/dndm"
)

const (
	// settleDeadline bounds every wait for the handler count to reach a value.
	settleDeadline = 5 * time.Second
	// holdWindow is how long the count must stay at one handler: a second
	// handler from a double Init appears well inside it.
	holdWindow = 200 * time.Millisecond
	// pollEvery is the polling period of the waits above.
	pollEvery = 5 * time.Millisecond
)

// handlers counts the goroutines running the remote endpoint's message handler:
// each one reads the serial stream, so more than one splits frames between them.
func handlers() int {
	buf := make([]byte, 1<<20)
	buf = buf[:runtime.Stack(buf, true)]
	return strings.Count(string(buf), "remote.(*Endpoint).messageHandler")
}

// waitFor polls until ok(handlers()) holds and reports whether it did before
// settleDeadline.
func waitFor(ok func(n int) bool) bool {
	deadline := time.Now().Add(settleDeadline)
	for !ok(handlers()) {
		if time.Now().After(deadline) {
			return false
		}
		time.Sleep(pollEvery)
	}
	return true
}

func none(n int) bool       { return n == 0 }
func atLeastOne(n int) bool { return n >= 1 }

// holdsAt reports whether handlers() stays equal to want for the whole holdWindow.
func holdsAt(want int) (got int, ok bool) {
	end := time.Now().Add(holdWindow)
	for time.Now().Before(end) {
		if got = handlers(); got != want {
			return got, false
		}
		time.Sleep(pollEvery)
	}
	return want, true
}

func TestAttachStartsOneReaderOnTheStream(t *testing.T) {
	// A previous run's handler may still be exiting: measure from none.
	if !waitFor(none) {
		t.Fatalf("%d message handlers left over before the test", handlers())
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	local, err := dndm.PeerFromString("serial:///easyrobot.manipulator")
	if err != nil {
		t.Fatal(err)
	}
	peer, err := dndm.PeerFromString("serial:///easyrobot.host")
	if err != nil {
		t.Fatal(err)
	}
	container := dndm.NewContainer("manipulator", QueueSize)
	router, err := dndm.New(dndm.WithContext(ctx), dndm.WithQueueSize(QueueSize), dndm.WithEndpoint(container))
	if err != nil {
		t.Fatal(err)
	}
	defer router.Close()
	defer container.Close() // closes the attached remote endpoint, ending its handler

	device, host := net.Pipe()
	defer host.Close()
	if err := Attach(ctx, local, peer, device, container); err != nil {
		t.Fatal(err)
	}

	if !waitFor(atLeastOne) {
		t.Fatalf("no message handler started: %d", handlers())
	}
	if got, ok := holdsAt(1); !ok {
		t.Fatalf("message handlers on one stream = %d, want 1", got)
	}
}
