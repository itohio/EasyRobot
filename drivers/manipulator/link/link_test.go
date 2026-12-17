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

// handlers counts the goroutines running the remote endpoint's message handler:
// each one reads the serial stream, so more than one splits frames between them.
func handlers() int {
	buf := make([]byte, 1<<20)
	buf = buf[:runtime.Stack(buf, true)]
	return strings.Count(string(buf), "remote.(*Endpoint).messageHandler")
}

func TestAttachStartsOneReaderOnTheStream(t *testing.T) {
	before := handlers() // goroutines left over from earlier runs of this test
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

	device, host := net.Pipe()
	defer host.Close()
	if err := Attach(ctx, local, peer, device, container); err != nil {
		t.Fatal(err)
	}

	time.Sleep(100 * time.Millisecond) // let the handler goroutines start
	if got := handlers() - before; got != 1 {
		t.Fatalf("message handlers on one stream = %d, want 1", got)
	}
}
