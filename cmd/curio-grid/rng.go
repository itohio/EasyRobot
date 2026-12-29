package main

// Rng is a splitmix64 generator: the same seed gives the same stream on every platform and Go version, which the paired-by-seed design needs.
type Rng struct{ s uint64 }

// NewRng returns a generator for seed; stream separates independent streams of one seed (map, dynamics, agent).
func NewRng(seed, stream uint64) *Rng {
	r := &Rng{s: seed*0x9E3779B97F4A7C15 + stream*0xD1B54A32D192ED03 + 1}
	r.Next()
	return r
}

// Next returns the next 64 random bits.
func (r *Rng) Next() uint64 {
	r.s += 0x9E3779B97F4A7C15
	z := r.s
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

// Intn returns a number in [0, n); n must be positive.
func (r *Rng) Intn(n int) int { return int(r.Next() % uint64(n)) }

// Float returns a number in [0, 1).
func (r *Rng) Float() float64 { return float64(r.Next()>>11) / (1 << 53) }
