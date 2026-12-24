package chain_test

import (
	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// pass is a processor that writes nothing; the examples below only show how the
// buffer factory is built, and they have no Output comment so they are compiled
// (keeping the doc examples in chain.go and adapter.go true) but not run.
type pass struct{}

func (pass) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int { return 0 }
func (pass) Reset()                                                       {}

func bitRingFactory(capacity int) *buffer.BitRing {
	br, _ := buffer.NewBitRing(8, capacity)
	return br
}

func ExampleNew_bitRing() {
	c := chain.New[byte, *buffer.BitRing](bitRingFactory, pass{}, pass{}, pass{})
	_ = c
}

func ExampleNewAdapter_bitRing() {
	a := chain.NewAdapter[byte, byte, byte, *buffer.BitRing](bitRingFactory, pass{}, pass{})
	_ = a
}
