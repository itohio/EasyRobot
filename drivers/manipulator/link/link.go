// Package link attaches one serial peer to the arm's dndm container.
//
// It holds the connection setup that used to sit inside the firmware's
// setupRouter, so the host can test it: it depends on io.ReadWriteCloser and
// dndm's Container, not on machine.Serial.
package link

import (
	"context"
	"io"
	"time"

	"github.com/itohio/dndm"
	"github.com/itohio/dndm/endpoint/remote"
	"github.com/itohio/dndm/network/stream"
)

const (
	// QueueSize is the remote endpoint's message queue depth.
	QueueSize = 10
	// PingEvery is how often the remote endpoint pings its peer.
	PingEvery = 10 * time.Second
	// PingTimeout is how long the remote endpoint waits for a ping reply.
	PingTimeout = 3 * time.Second
)

// Attach connects rwc to container as one remote endpoint.
func Attach(ctx context.Context, local, peer dndm.Peer, rwc io.ReadWriteCloser, container *dndm.Container) error {
	conn := stream.NewWithContext(ctx, local, peer, rwc, nil)
	ep := remote.New(local, conn, QueueSize, PingEvery, PingTimeout)
	err := ep.Init(ctx, dndm.NopLogger(),
		func(dndm.Intent, dndm.Endpoint) error { return nil },
		func(dndm.Interest, dndm.Endpoint) error { return nil },
	)
	if err != nil {
		return err
	}
	return container.Add(ep)
}
