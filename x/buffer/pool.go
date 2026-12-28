package buffer

import (
	"fmt"
	"sync"
)

const (
	defaultTierCount  = 8
	defaultTierStart  = 16
	defaultTierFactor = 2
)

// Pool provides typed buffer reuse across several capacity tiers.
// It embeds sync.RWMutex to guard configuration and ensures tiered slices are not copied concurrently.
//
// The tiers are set up at the first Get or Put, from Tiers (or the defaults when it is empty). Tiers that are invalid (a length that is
// not positive, or lengths that do not increase) make that first Get or Put panic: it is a programmer error, found at first use, and
// a hot-path call is not changed to avoid it. Reconfigure returns the same error instead of panicking.
type Pool[T any] struct {
	sync.RWMutex
	Tiers     []int
	bounds    []int
	tierPools []sync.Pool // len(bounds)+1, last one is unbounded
	// boxes holds the *[]T that carried a buffer out of a tier pool and are empty now: Put fills one with the buffer it
	// is given and puts it in the tier pool. A sync.Pool stores interface values, and converting a slice to one
	// allocates a copy of its header; a pointer does not allocate, so after warm-up Get and Put allocate nothing.
	boxes sync.Pool
}

// Reconfigure replaces the pool's tier configuration.
func (p *Pool[T]) Reconfigure(lengths ...int) error {
	p.Lock()
	defer p.Unlock()

	if err := p.configureLocked(lengths...); err != nil {
		return err
	}

	if len(lengths) == 0 {
		p.Tiers = append([]int(nil), p.bounds...)
	} else {
		p.Tiers = append([]int(nil), lengths...)
	}

	return nil
}

// Get returns a buffer of length n with capacity within the configured tiers. It panics at the first Get or Put of a Pool whose Tiers
// are invalid (see Pool).
// IMPORTANT: Get DOES NOT guarantee initialized buffers! Clear the buffer yourself if you need zeros.
func (p *Pool[T]) Get(n int) []T {
	p.RLock()
	if len(p.bounds) == 0 {
		p.RUnlock()
		p.ensureDefault()
		p.RLock()
	}

	idx := tierIndex(p.bounds, n)
	pool := &p.tierPools[idx]
	raw := pool.Get()
	capacity := capacityFor(p.bounds, idx, n)
	p.RUnlock()

	var buf []T
	if raw != nil {
		box := raw.(*[]T)
		buf = *box
		*box = nil // the box no longer owns the buffer: it goes back to be filled by the next Put
		p.boxes.Put(box)
	}
	if buf == nil || cap(buf) < n {
		buf = make([]T, 0, capacity)
	}

	return buf[:n]
}

// Put returns buffer to appropriate tier. It panics at the first Get or Put of a Pool whose Tiers are invalid (see Pool).
func (p *Pool[T]) Put(buf []T) {
	if buf == nil {
		return
	}

	length := cap(buf)
	if length == 0 {
		return
	}

	p.RLock()
	if len(p.bounds) == 0 {
		p.RUnlock()
		p.ensureDefault()
		p.RLock()
	}
	idx := tierIndex(p.bounds, length)
	pool := &p.tierPools[idx]
	p.RUnlock()

	box, _ := p.boxes.Get().(*[]T)
	if box == nil {
		box = new([]T)
	}
	*box = buf[:0]
	pool.Put(box)
}

func (p *Pool[T]) ensureDefault() {
	p.Lock()
	defer p.Unlock()

	if len(p.bounds) != 0 {
		return
	}
	if err := p.configureLocked(p.Tiers...); err != nil {
		panic(err)
	}
	if len(p.Tiers) == 0 {
		p.Tiers = append([]int(nil), p.bounds...)
	}
}

func (p *Pool[T]) configureLocked(lengths ...int) error {
	if len(lengths) == 0 {
		lengths = defaultTierLengths()
	}

	bounds := make([]int, len(lengths))
	var prev int
	for i, maxLen := range lengths {
		if maxLen <= 0 {
			return fmt.Errorf("buffer: tier %d has non-positive length %d", i, maxLen)
		}
		if i > 0 && maxLen <= prev {
			return fmt.Errorf("buffer: tier %d length %d must be greater than previous %d", i, maxLen, prev)
		}
		bounds[i] = maxLen
		prev = maxLen
	}

	tierPools := make([]sync.Pool, len(bounds)+1)
	for i := range tierPools {
		if i < len(bounds) {
			maxLen := bounds[i]
			tierPools[i].New = makeTierFactory[T](maxLen)
		}
	}

	p.bounds = bounds
	p.tierPools = tierPools
	return nil
}

func defaultTierLengths() []int {
	lengths := make([]int, defaultTierCount)
	value := defaultTierStart
	for i := 0; i < defaultTierCount; i++ {
		lengths[i] = value
		value *= defaultTierFactor
	}
	return lengths
}

func tierIndex(bounds []int, length int) int {
	for i, bound := range bounds {
		if length <= bound {
			return i
		}
	}
	return len(bounds)
}

func capacityFor(bounds []int, idx, n int) int {
	if idx < len(bounds) {
		maxLen := bounds[idx]
		if n > maxLen {
			return n
		}
		return maxLen
	}
	return n
}

func makeTierFactory[T any](maxLen int) func() any {
	return func() any {
		buf := make([]T, 0, maxLen)
		return &buf
	}
}
