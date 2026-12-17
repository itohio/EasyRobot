package main

import (
	"context"
	"net"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/itohio/dndm"
)

// handlers counts the goroutines running the remote endpoint's message handler:
// each one reads the serial stream, so more than one splits frames between them.
func handlers() int {
	buf := make([]byte, 1<<20)
	buf = buf[:runtime.Stack(buf, true)]
	return strings.Count(string(buf), "remote.(*Endpoint).messageHandler")
}

func TestNewRouterStartsOneReaderOnTheStream(t *testing.T) {
	before := handlers() // goroutines left over from earlier runs of this test
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	host, err := dndm.PeerFromString("serial:///easyrobot.host")
	if err != nil {
		t.Fatal(err)
	}
	device, err := dndm.PeerFromString("serial:///easyrobot.manipulator")
	if err != nil {
		t.Fatal(err)
	}
	hostEnd, deviceEnd := net.Pipe()
	defer deviceEnd.Close()

	router, err := newRouter(ctx, host, device, hostEnd)
	if err != nil {
		t.Fatal(err)
	}
	defer router.Close()

	time.Sleep(100 * time.Millisecond) // let the handler goroutines start
	if got := handlers() - before; got != 1 {
		t.Fatalf("message handlers on one stream = %d, want 1", got)
	}
}
