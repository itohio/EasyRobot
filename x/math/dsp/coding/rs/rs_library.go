package rs

import (
	"errors"
	"slices"
)

// The code is the systematic Reed-Solomon code over GF(2^8) that most libraries and standards that use bytes as
// symbols share, with the conventions of the Python reedsolo package (and of the QR-code and Wikiversity
// "Reed-Solomon codes for coders" derivations):
//
//   - the field is built on the primitive polynomial x^8+x^4+x^3+x^2+1 (0x11D), with the generator alpha = 2;
//   - the generator polynomial is g(x) = (x-alpha^0)(x-alpha^1)...(x-alpha^(n-k-1)): the first consecutive root is
//     alpha^0;
//   - a codeword is the k data bytes followed by the n-k parity bytes, the first byte the coefficient of the highest
//     power of x; with n < 255 the code is the 255-byte code shortened by 255-n leading zero bytes.
//
// It corrects up to t = (n-k)/2 byte errors per block (Berlekamp-Massey, Chien search and Forney's algorithm) and
// reports a block it cannot correct where it can tell: more than t errors are detected unless the received block lies
// within t errors of another codeword, in which case it is decoded to that codeword.
//
// Note that it is not the CCSDS/DVB RS(255,223), which uses the field polynomial 0x187 and a dual-basis symbol
// representation.

// The errors the decoder returns. They are values, not fmt.Errorf results, so that a Decoder probing for the block
// alignment of a stream does not allocate for each failed attempt.
var (
	errBlockLength   = errors.New("rs: block length does not match the code")
	errUncorrectable = errors.New("rs: block has more errors than the code corrects")
)

const gfPoly = 0x11D // x^8 + x^4 + x^3 + x^2 + 1

// gfExp[i] is alpha^i for i in 0..509, so that a product of two logarithms needs no reduction; gfLog is its inverse.
var (
	gfExp [510]byte
	gfLog [256]byte
)

func init() {
	x := 1
	for i := 0; i < 255; i++ {
		gfExp[i] = byte(x)
		gfLog[x] = byte(i)
		x <<= 1
		if x&0x100 != 0 {
			x ^= gfPoly
		}
	}
	for i := 255; i < len(gfExp); i++ {
		gfExp[i] = gfExp[i-255]
	}
}

func gfMul(a, b byte) byte {
	if a == 0 || b == 0 {
		return 0
	}
	return gfExp[int(gfLog[a])+int(gfLog[b])]
}

// gfDiv returns a/b; b must not be 0.
func gfDiv(a, b byte) byte {
	if a == 0 {
		return 0
	}
	return gfExp[int(gfLog[a])+255-int(gfLog[b])]
}

// libraryRSEncoder implements rsEncoderImpl.
type libraryRSEncoder struct {
	n, k, t int
	gen     []byte // generator polynomial, highest power first, without the leading 1: gen[j] is the coefficient of x^(n-k-1-j)
}

func newLibraryRSEncoder(n, k int) rsEncoderImpl {
	nsym := n - k
	// g(x) = (x+alpha^0)...(x+alpha^(nsym-1)), highest power first with g[0] = 1.
	g := make([]byte, 1, nsym+1)
	g[0] = 1
	for i := 0; i < nsym; i++ {
		g = append(g, 0)
		root := gfExp[i]
		for j := len(g) - 1; j >= 1; j-- {
			g[j] ^= gfMul(g[j-1], root)
		}
	}
	return &libraryRSEncoder{n: n, k: k, t: nsym / 2, gen: g[1:]}
}

// Encode appends the codeword of data to dst[:0] and returns it; dst is reused when it has room for n bytes. The
// parity is the remainder of data(x)*x^(n-k) divided by g(x), by long division with a shift register.
func (e *libraryRSEncoder) Encode(dst, data []byte) ([]byte, error) {
	if len(data) != e.k {
		return nil, errBlockLength
	}
	encoded := slices.Grow(dst[:0], e.n)[:e.n]
	copy(encoded, data)
	parity := encoded[e.k:]
	clear(parity)
	for _, d := range data {
		feedback := d ^ parity[0]
		copy(parity, parity[1:])
		parity[len(parity)-1] = 0
		if feedback != 0 {
			for j, g := range e.gen {
				parity[j] ^= gfMul(feedback, g)
			}
		}
	}
	return encoded, nil
}

func (e *libraryRSEncoder) Reset() {
	// No state to reset
}

// libraryRSDecoder implements rsDecoderImpl. Its slices are its working space, sized once in the constructor.
type libraryRSDecoder struct {
	n, k, t int
	syn     []byte // syndromes S_0..S_(n-k-1)
	lambda  []byte // error locator, lowest power first
	prev    []byte // previous locator of Berlekamp-Massey
	tmp     []byte
	omega   []byte // error evaluator
	loc     []int  // error positions as indices into the block
}

func newLibraryRSDecoder(n, k int) rsDecoderImpl {
	nsym := n - k
	return &libraryRSDecoder{
		n: n, k: k, t: nsym / 2,
		syn:    make([]byte, nsym),
		lambda: make([]byte, nsym+1),
		prev:   make([]byte, nsym+1),
		tmp:    make([]byte, nsym+1),
		omega:  make([]byte, nsym),
		loc:    make([]int, 0, nsym),
	}
}

// syndromes fills d.syn from block and reports whether any is not 0.
func (d *libraryRSDecoder) syndromes(block []byte) bool {
	nonzero := false
	for j := range d.syn {
		alpha := gfExp[j]
		var s byte
		for _, b := range block {
			s = gfMul(s, alpha) ^ b
		}
		d.syn[j] = s
		nonzero = nonzero || s != 0
	}
	return nonzero
}

// isCodeword reports whether block has all-zero syndromes, giving up at the first syndrome that is not 0: a random
// block costs about one syndrome, not n-k.
func (d *libraryRSDecoder) isCodeword(block []byte) bool {
	for j := 0; j < d.n-d.k; j++ {
		alpha := gfExp[j]
		var s byte
		for _, b := range block {
			s = gfMul(s, alpha) ^ b
		}
		if s != 0 {
			return false
		}
	}
	return true
}

// Decode appends the data of the block, corrected, to dst[:0] and returns it; dst is reused when it has room for n
// bytes. With exact it accepts only a block that is already a codeword, which it can tell without solving for errors.
// Otherwise it returns errUncorrectable when the errors cannot be located: the locator has more than t roots' worth of
// degree, its roots are not all positions in the block, or the corrected block still has a non-zero syndrome.
func (d *libraryRSDecoder) Decode(dst, data []byte, exact bool) ([]byte, error) {
	if len(data) != d.n {
		return nil, errBlockLength
	}
	if exact && !d.isCodeword(data) {
		return nil, errUncorrectable
	}
	decoded := slices.Grow(dst[:0], d.n)[:d.n]
	copy(decoded, data)
	if !d.syndromes(decoded) {
		return decoded[:d.k], nil
	}

	// Berlekamp-Massey: the shortest LFSR (the error locator lambda, lowest power first) that generates the syndromes.
	nsym := d.n - d.k
	clear(d.lambda)
	clear(d.prev)
	d.lambda[0], d.prev[0] = 1, 1
	l, m, b := 0, 1, byte(1)
	for i := 0; i < nsym; i++ {
		delta := d.syn[i]
		for j := 1; j <= l; j++ {
			delta ^= gfMul(d.lambda[j], d.syn[i-j])
		}
		if delta == 0 {
			m++
			continue
		}
		coef := gfDiv(delta, b)
		if 2*l <= i {
			copy(d.tmp, d.lambda)
		}
		for j := 0; j+m <= nsym; j++ {
			d.lambda[j+m] ^= gfMul(coef, d.prev[j])
		}
		if 2*l <= i {
			l = i + 1 - l
			copy(d.prev, d.tmp)
			b = delta
			m = 1
		} else {
			m++
		}
	}
	if l > d.t {
		return nil, errUncorrectable
	}

	// Chien search: position idx (power of x: n-1-idx) is in error when lambda(alpha^-(n-1-idx)) = 0.
	d.loc = d.loc[:0]
	for idx := 0; idx < d.n; idx++ {
		xinv := gfExp[(255-(d.n-1-idx))%255]
		var v byte
		for j := l; j >= 0; j-- {
			v = gfMul(v, xinv) ^ d.lambda[j]
		}
		if v == 0 {
			d.loc = append(d.loc, idx)
		}
	}
	if len(d.loc) != l {
		return nil, errUncorrectable
	}

	// Error evaluator omega(x) = S(x) lambda(x) mod x^nsym, then Forney: e = X * omega(1/X) / lambda'(1/X), X = alpha^power
	// (first consecutive root alpha^0).
	for i := 0; i < nsym; i++ {
		var v byte
		for j := 0; j <= i && j <= l; j++ {
			v ^= gfMul(d.lambda[j], d.syn[i-j])
		}
		d.omega[i] = v
	}
	for _, idx := range d.loc {
		power := d.n - 1 - idx
		xinv := gfExp[(255-power)%255]
		var num byte
		for j := nsym - 1; j >= 0; j-- {
			num = gfMul(num, xinv) ^ d.omega[j]
		}
		var den byte // lambda'(x) = sum over odd j of lambda[j] x^(j-1)
		for j := l; j >= 1; j-- {
			if j&1 == 1 {
				den ^= gfMul(d.lambda[j], gfExp[(255-power)*(j-1)%255])
			}
		}
		if den == 0 {
			return nil, errUncorrectable
		}
		decoded[idx] ^= gfMul(gfExp[power%255], gfDiv(num, den))
	}
	if d.syndromes(decoded) {
		return nil, errUncorrectable
	}
	return decoded[:d.k], nil
}

func (d *libraryRSDecoder) Reset() {
	// No state to reset
}
