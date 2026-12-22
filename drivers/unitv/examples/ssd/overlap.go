package main

// startWaiter is the camera as the overlapped source uses it: Start arms the
// capture of the next frame into buf and returns, Wait returns that frame's
// data (an alias of buf), waiting if it is not complete.
type startWaiter interface {
	Start(buf []byte) error
	Wait() ([]byte, error)
}

// pipelined is a frameSource that keeps the camera capturing the next frame
// while the loop works on the last one. It owns two frame buffers: the
// camera fills one while the loop holds the other, and they swap at every
// Capture, so the loop never reads a buffer the camera has been given.
type pipelined struct {
	cam   startWaiter
	bufs  [2][]byte
	fill  int   // the buffer the camera was, or is to be, started on
	armed bool  // a Start is waiting for its Wait
	err   error // a refused re-arm, returned by the next Capture
}

// newPipelined returns a source over cam with the two frame buffers a and b
// (each as the camera's Start needs).
func newPipelined(cam startWaiter, a, b []byte) *pipelined {
	return &pipelined{cam: cam, bufs: [2][]byte{a, b}}
}

// Capture returns the next frame, in one of the two buffers, valid until the
// next call; its argument is not used. The first call arms the camera. Every
// call collects the frame the camera filled, starts it on the other buffer
// and returns: the capture of the next frame runs while the caller works.
// A failed Wait (a timeout) leaves the camera disarmed and the next call
// starts it again; a refused re-arm is returned by the next call, so the
// frame that was collected is not lost to the error.
func (p *pipelined) Capture(_ []byte) ([]byte, error) {
	if p.err != nil {
		err := p.err
		p.err = nil
		return nil, err
	}
	if !p.armed {
		if err := p.cam.Start(p.bufs[p.fill]); err != nil {
			return nil, err
		}
		p.armed = true
	}
	data, err := p.cam.Wait()
	p.armed = false
	if err != nil {
		return nil, err
	}
	p.fill ^= 1
	if err := p.cam.Start(p.bufs[p.fill]); err != nil {
		p.err = err
	} else {
		p.armed = true
	}
	return data, nil
}
