package buffer

import (
	"io"
	"math/rand"
	"slices"
	"testing"
)

// Reference models: every buffer is checked, operation by operation on a seeded random sequence, against the plainest thing that has its documented
// behaviour: a slice for a FIFO of values, a []bool for a packed bit stream.

// FIFO of values: Values and Ring behave like a slice that Write appends to and Read takes from the front.
func TestValuesAndRingMatchASliceFIFO(t *testing.T) {
	for seed := int64(1); seed <= 20; seed++ {
		r := rand.New(rand.NewSource(seed))
		v := New(make([]int, 0, 8))
		ring := NewRing(make([]int, 0, 16))
		var mv, mr []int // models
		next := 0
		for step := 0; step < 400; step++ {
			switch r.Intn(4) {
			case 0, 1: // write 0..9 elements
				p := make([]int, r.Intn(10))
				for i := range p {
					next++
					p[i] = next
				}
				n, err := v.Write(p)
				if n != len(p) || err != nil {
					t.Fatalf("seed %d step %d: Values.Write(%d) = %d, %v", seed, step, len(p), n, err)
				}
				mv = append(mv, p...)
				room := 16 - len(mr)
				wantN := min(len(p), room)
				n, err = ring.Write(p)
				if n != wantN {
					t.Fatalf("seed %d step %d: Ring.Write(%d) with %d free = %d, want %d", seed, step, len(p), room, n, wantN)
				}
				if len(p) > 0 && room == 0 && err == nil {
					t.Fatalf("seed %d step %d: Ring.Write to a full ring returned a nil error", seed, step)
				}
				mr = append(mr, p[:wantN]...)
			case 2: // read 0..9 elements
				want := r.Intn(10)
				got := make([]int, want)
				n, err := v.Read(got)
				k := min(want, len(mv))
				if n != k || !slices.Equal(got[:n], mv[:k]) {
					t.Fatalf("seed %d step %d: Values.Read(%d) = %d %v, model has %v", seed, step, want, n, got[:n], mv[:k])
				}
				if (want > 0 && k < want) != (err == io.EOF) || (k == want && err != nil) {
					t.Fatalf("seed %d step %d: Values.Read(%d) of %d held: err %v", seed, step, want, len(mv), err)
				}
				mv = mv[k:]
				got = make([]int, want)
				n, err = ring.Read(got)
				k = min(want, len(mr))
				if n != k || !slices.Equal(got[:n], mr[:k]) {
					t.Fatalf("seed %d step %d: Ring.Read(%d) = %d %v, model has %v", seed, step, want, n, got[:n], mr[:k])
				}
				if (want > 0 && k < want) != (err == io.EOF) || (k == want && err != nil) {
					t.Fatalf("seed %d step %d: Ring.Read(%d) of %d held: err %v", seed, step, want, len(mr), err)
				}
				mr = mr[k:]
			case 3: // single items and the views
				if r.Intn(2) == 0 {
					x, err := ring.ReadItem()
					if len(mr) == 0 {
						if err != io.EOF {
							t.Fatalf("seed %d step %d: ReadItem of an empty ring: %v", seed, step, err)
						}
					} else if err != nil || x != mr[0] {
						t.Fatalf("seed %d step %d: ReadItem = %d, %v, want %d", seed, step, x, err, mr[0])
					} else {
						mr = mr[1:]
					}
				} else {
					next++
					err := ring.WriteItem(next)
					if len(mr) == 16 {
						if err == nil {
							t.Fatalf("seed %d step %d: WriteItem to a full ring succeeded", seed, step)
						}
					} else if err != nil {
						t.Fatalf("seed %d step %d: WriteItem: %v", seed, step, err)
					} else {
						mr = append(mr, next)
					}
				}
			}
			if v.Len() != len(mv) || ring.Len() != len(mr) {
				t.Fatalf("seed %d step %d: Len %d/%d, model %d/%d", seed, step, v.Len(), ring.Len(), len(mv), len(mr))
			}
			var view []int
			for _, s := range ring.ReadView() {
				view = append(view, s...)
			}
			if !slices.Equal(view, mr) && !(len(view) == 0 && len(mr) == 0) {
				t.Fatalf("seed %d step %d: ReadView %v, model %v", seed, step, view, mr)
			}
			free := 0
			for _, s := range ring.WriteView() {
				free += len(s)
			}
			if free != 16-len(mr) {
				t.Fatalf("seed %d step %d: WriteView has %d free, model %d", seed, step, free, 16-len(mr))
			}
		}
	}
}

// Grow keeps the held elements in order, whatever the wrap state.
func TestRingGrowKeepsTheContentsInOrder(t *testing.T) {
	for head := 0; head < 8; head++ {
		ring := NewRing(make([]int, 0, 8))
		for i := 0; i < head; i++ { // move the tail round the ring
			ring.WriteItem(-1)
			ring.ReadItem()
		}
		want := []int{1, 2, 3, 4, 5, 6}
		ring.Write(want)
		ring.Grow(10)
		if ring.Available() < 10 {
			t.Fatalf("head %d: Available %d after Grow(10)", head, ring.Available())
		}
		got := make([]int, 6)
		if n, _ := ring.Read(got); n != 6 || !slices.Equal(got, want) {
			t.Fatalf("head %d: after Grow read %v, want %v", head, got, want)
		}
	}
}

// A zero-capacity ring takes nothing and gives nothing, and says so.
func TestZeroCapacityRing(t *testing.T) {
	ring := NewRing[int](nil)
	if n, err := ring.Write([]int{1}); n != 0 || err != io.ErrShortWrite {
		t.Errorf("Write = %d, %v, want 0 io.ErrShortWrite", n, err)
	}
	if n, err := ring.Read(make([]int, 1)); n != 0 || err != io.EOF {
		t.Errorf("Read = %d, %v, want 0 io.EOF", n, err)
	}
	if !ring.Full() || !ring.Empty() || ring.Len() != 0 || ring.Cap() != 0 {
		t.Errorf("Full %v Empty %v Len %d Cap %d", ring.Full(), ring.Empty(), ring.Len(), ring.Cap())
	}
}

// Packed bit stream, MSB first: Bits against a []bool.
type bitModel struct {
	bits     []bool
	pos      int
	written  int
	bitLen   int
	storeLen int // bytes of packed storage the buffer holds
}

func (m *bitModel) put(i int, b bool) {
	for len(m.bits) <= i {
		m.bits = append(m.bits, false)
	}
	m.bits[i] = b
}

func (m *bitModel) packed() []byte {
	out := make([]byte, (m.written+7)/8)
	for i := 0; i < m.written; i++ {
		if m.bits[i] {
			out[i/8] |= 0x80 >> (i % 8)
		}
	}
	return out
}

func TestBitsMatchABitStream(t *testing.T) {
	for _, bitLen := range []int{1, 3, 4, 8} {
		for seed := int64(1); seed <= 15; seed++ {
			r := rand.New(rand.NewSource(seed))
			b, err := NewBits(bitLen)
			if err != nil {
				t.Fatal(err)
			}
			m := &bitModel{bitLen: bitLen}
			for step := 0; step < 300; step++ {
				op := r.Intn(9)
				switch op {
				case 0: // WriteBit
					bit := r.Intn(2) == 1
					b.WriteBit(bit)
					m.put(m.pos, bit)
					m.pos++
					m.written = max(m.written, m.pos)
				case 1, 2: // WriteByte
					v := byte(r.Intn(256))
					b.WriteByte(v)
					for i := bitLen - 1; i >= 0; i-- {
						m.put(m.pos, v>>uint(i)&1 == 1)
						m.pos++
					}
					m.written = max(m.written, m.pos)
				case 3: // ReadBit
					bit, ok := b.ReadBit()
					if m.pos >= m.written {
						if ok {
							t.Fatalf("bitLen %d seed %d step %d: ReadBit past the end returned a bit", bitLen, seed, step)
						}
					} else {
						if !ok || bit != m.bits[m.pos] {
							t.Fatalf("bitLen %d seed %d step %d: ReadBit = %v %v, want %v", bitLen, seed, step, bit, ok, m.bits[m.pos])
						}
						m.pos++
					}
				case 4: // ReadByte
					v, err := b.ReadByte()
					if m.written-m.pos < bitLen {
						if err != io.EOF {
							t.Fatalf("bitLen %d seed %d step %d: ReadByte with %d bits left: %v", bitLen, seed, step, m.written-m.pos, err)
						}
					} else {
						var want byte
						for i := 0; i < bitLen; i++ {
							want <<= 1
							if m.bits[m.pos+i] {
								want |= 1
							}
						}
						if err != nil || v != want {
							t.Fatalf("bitLen %d seed %d step %d: ReadByte = %d, %v, want %d", bitLen, seed, step, v, err, want)
						}
						m.pos += bitLen
					}
				case 5: // SetPosition
					p := r.Intn(m.written + 1)
					if err := b.SetPosition(p); err != nil {
						t.Fatalf("SetPosition(%d) of %d: %v", p, m.written, err)
					}
					m.pos = p
				case 6:
					if r.Intn(6) == 0 {
						b.Clear()
						*m = bitModel{bitLen: bitLen}
					} else {
						b.Reset()
						m.pos = 0
					}
				case 7: // ReadFromBytes
					src := make([]byte, 1+r.Intn(3))
					r.Read(src)
					b.ReadFromBytes(src)
					for _, x := range src {
						for i := 7; i >= 0; i-- {
							m.put(m.pos, x>>uint(i)&1 == 1)
							m.pos++
						}
					}
					m.written = max(m.written, m.pos)
					m.pos = 0
				case 8: // Compact
					consumed := b.Position() >> 3
					if consumed > 0 && consumed > b.Len()>>1 && b.Position()&7 == 0 {
						m.bits = m.bits[consumed*8:]
						m.written -= consumed * 8
						m.pos = 0
					}
					b.Compact()
				}
				if b.Position() != m.pos || b.Bits() != m.written {
					t.Fatalf("bitLen %d seed %d step %d (op %d): position %d bits %d, model %d %d", bitLen, seed, step, op, b.Position(), b.Bits(), m.pos, m.written)
				}
				if got, want := b.ToBytes(), m.packed(); !slices.Equal(got, want) {
					t.Fatalf("bitLen %d seed %d step %d (op %d): ToBytes %08b, model %08b", bitLen, seed, step, op, got, want)
				}
			}
		}
	}
}

// BitRing is a FIFO of bitLength-bit values; WriteBit and ReadBit move single bits of the same stream, so a value is bitLength bits however it got in.
func TestBitRingMatchesAValueFIFO(t *testing.T) {
	for _, bitLen := range []int{1, 3, 4, 8} {
		for seed := int64(1); seed <= 15; seed++ {
			r := rand.New(rand.NewSource(seed))
			const capacity = 10
			ring, err := NewBitRing(bitLen, capacity)
			if err != nil {
				t.Fatal(err)
			}
			var m []bool // the stream of bits held
			for step := 0; step < 300; step++ {
				switch r.Intn(4) {
				case 0: // WriteByte
					v := byte(r.Intn(256))
					err := ring.WriteByte(v)
					if len(m)+bitLen > capacity*bitLen {
						if err == nil {
							t.Fatalf("bitLen %d seed %d step %d: WriteByte to a full ring succeeded", bitLen, seed, step)
						}
						continue
					}
					if err != nil {
						t.Fatalf("bitLen %d seed %d step %d: WriteByte: %v", bitLen, seed, step, err)
					}
					for i := bitLen - 1; i >= 0; i-- {
						m = append(m, v>>uint(i)&1 == 1)
					}
				case 1: // ReadByte
					v, err := ring.ReadByte()
					if len(m) < bitLen {
						if err != io.EOF {
							t.Fatalf("bitLen %d seed %d step %d: ReadByte of %d bits: %v", bitLen, seed, step, len(m), err)
						}
						continue
					}
					var want byte
					for i := 0; i < bitLen; i++ {
						want <<= 1
						if m[i] {
							want |= 1
						}
					}
					if err != nil || v != want {
						t.Fatalf("bitLen %d seed %d step %d: ReadByte = %d, %v, want %d", bitLen, seed, step, v, err, want)
					}
					m = m[bitLen:]
				case 2: // WriteBit: bitLength of them make one value
					bit := r.Intn(2) == 1
					if len(m)+1 > capacity*bitLen {
						continue
					}
					if err := ring.WriteBit(bit); err != nil {
						t.Fatalf("bitLen %d seed %d step %d: WriteBit with room: %v", bitLen, seed, step, err)
					}
					m = append(m, bit)
				case 3: // ReadBit
					bit, err := ring.ReadBit()
					if len(m) == 0 {
						if err != io.EOF {
							t.Fatalf("bitLen %d seed %d step %d: ReadBit of nothing: %v", bitLen, seed, step, err)
						}
						continue
					}
					if err != nil || bit != m[0] {
						t.Fatalf("bitLen %d seed %d step %d: ReadBit = %v, %v, want %v", bitLen, seed, step, bit, err, m[0])
					}
					m = m[1:]
				}
				if ring.Bits() != len(m) {
					t.Fatalf("bitLen %d seed %d step %d: Bits() = %d, the stream holds %d", bitLen, seed, step, ring.Bits(), len(m))
				}
			}
		}
	}
}

// A BitRing set up with Init, as the Initializer interface offers, holds the capacity it was given.
func TestBitRingInitSetsTheCapacity(t *testing.T) {
	var ring BitRing
	if err := ring.Init(4, 0, 16); err != nil {
		t.Fatal(err)
	}
	if ring.Cap() != 16 {
		t.Fatalf("Cap() = %d after Init(4, 0, 16), want 16", ring.Cap())
	}
	if n, err := ring.Write([]byte{1, 2, 3}); n != 12 || err != nil {
		t.Fatalf("Write of 3 values = %d bits, %v, want 12 bits", n, err)
	}
}

// Pool: a buffer comes out the length asked for, with room for it, and two buffers out at once never share memory.
func TestPoolHandsOutDisjointBuffersOfTheLengthAsked(t *testing.T) {
	var p Pool[int]
	var out [][]int
	for _, n := range []int{0, 1, 15, 16, 17, 100, 5000, 20000} {
		for rep := 0; rep < 3; rep++ {
			b := p.Get(n)
			if len(b) != n || cap(b) < n {
				t.Fatalf("Get(%d): len %d cap %d", n, len(b), cap(b))
			}
			for i := range b {
				b[i] = len(out)
			}
			out = append(out, b)
		}
	}
	for k, b := range out {
		for i, v := range b {
			if v != k {
				t.Fatalf("buffer %d element %d was overwritten (%d): two Gets share memory", k, i, v)
			}
		}
	}
	for _, b := range out {
		p.Put(b)
	}
	// After Put, a Get of the same size may reuse; it must still be the right shape.
	for _, n := range []int{1, 16, 17, 5000} {
		if b := p.Get(n); len(b) != n || cap(b) < n {
			t.Fatalf("Get(%d) after Put: len %d cap %d", n, len(b), cap(b))
		}
	}
}

// Values: Next, Truncate and UnreadByte against the slice.
func TestValuesNextTruncateUnread(t *testing.T) {
	v := New(make([]int, 0, 4))
	v.Write([]int{1, 2, 3, 4, 5, 6})
	if got := v.Next(2); !slices.Equal(got, []int{1, 2}) {
		t.Fatalf("Next(2) = %v", got)
	}
	if err := v.UnreadByte(); err != nil || v.Len() != 5 {
		t.Fatalf("UnreadByte: %v, Len %d, want nil and 5", err, v.Len())
	}
	v.Truncate(3)
	if got := v.Items(); !slices.Equal(got, []int{2, 3, 4}) {
		t.Fatalf("Truncate(3) leaves %v, want [2 3 4]", got)
	}
	if got := v.Next(10); !slices.Equal(got, []int{2, 3, 4}) || v.Len() != 0 {
		t.Fatalf("Next(10) = %v, Len %d", got, v.Len())
	}
	if n, err := v.Read(make([]int, 1)); n != 0 || err != io.EOF {
		t.Fatalf("Read of an empty buffer: %d, %v", n, err)
	}
	v.Reset()
	v.Write([]int{9})
	if got := v.Items(); !slices.Equal(got, []int{9}) {
		t.Fatalf("after Reset and Write: %v", got)
	}
}

// Init starts a buffer afresh, whatever it held: a zero-capacity Init must not leave the old bytes behind.
func TestBitsInitDropsWhatItHeld(t *testing.T) {
	b, err := NewBits(4)
	if err != nil {
		t.Fatal(err)
	}
	b.Write([]byte{1, 2, 3})
	if err := b.Init(4, 0, 0); err != nil {
		t.Fatal(err)
	}
	if b.Len() != 0 || b.Bits() != 0 || len(b.ToBytes()) != 0 {
		t.Fatalf("after Init(4, 0, 0): Len %d Bits %d ToBytes %v, want an empty buffer", b.Len(), b.Bits(), b.ToBytes())
	}
}
