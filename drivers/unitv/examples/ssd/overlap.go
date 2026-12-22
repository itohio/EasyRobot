package main

import "errors"

// startWaiter is the camera as the overlapped source uses it: Start arms the
// capture of the next frame into buf and returns, Wait returns that frame's
// data (an alias of buf), waiting if it is not complete.
type startWaiter interface {
	Start(buf []byte) error
	Wait() ([]byte, error)
}

// pipelined is a frameSource that keeps the camera capturing the next frame
// while the loop works on the last one.
type pipelined struct {
	cam startWaiter
}

// newPipelined returns a source over cam with the two frame buffers a and b.
func newPipelined(cam startWaiter, a, b []byte) *pipelined { return &pipelined{cam: cam} }

// Capture returns the next frame, valid until the next call.
func (p *pipelined) Capture(buf []byte) ([]byte, error) {
	return nil, errors.New("not implemented")
}
