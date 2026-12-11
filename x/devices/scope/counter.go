//go:build !tinygo

package scope

import "sync/atomic"

// counter is a word one core stores and the other loads (the ring's write count): atomic on the host, where the race detector checks it.
type counter struct{ v atomic.Uint32 }

func (c *counter) Load() uint32   { return c.v.Load() }
func (c *counter) Store(v uint32) { c.v.Store(v) }
