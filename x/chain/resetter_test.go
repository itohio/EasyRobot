package chain_test

import (
	"testing"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// resetOnly is a Writer, Reader and Resetter with no Init or Grow: chain only ever empties its intermediate buffers.
type resetOnly struct{ v *buffer.Values[byte] }

func (b resetOnly) Write(p []byte) (int, error) { return b.v.Write(p) }
func (b resetOnly) Read(p []byte) (int, error)  { return b.v.Read(p) }
func (b resetOnly) Len() int                    { return b.v.Len() }
func (b resetOnly) Cap() int                    { return b.v.Cap() }
func (b resetOnly) Reset()                      { b.v.Reset() }

func TestChainNeedsOnlyReset(t *testing.T) {
	c := chain.New(func(int) resetOnly { return resetOnly{buffer.New(make([]byte, 0, 8))} }, pass{}, pass{})
	if got := c.Process(nil, buffer.New([]byte{1, 2, 3})); got < 0 {
		t.Fatalf("Process = %d", got)
	}
}
