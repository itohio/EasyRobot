package crsf

import "io"

// Decoder reads CRSF frames from a byte stream. It is a blocking io.Reader
// front end for Parser: it scans for sync bytes, resynchronises after garbage
// or a bad CRC and reassembles frames split across reads, without allocating.
type Decoder struct {
	r   io.Reader
	p   Parser
	in  [MaxFrameSize]byte // bytes read but not yet fed to p: in[pos:end]
	pos int
	end int
	err error // read error held back until buffered bytes are consumed
	f   Frame
}

// NewDecoder returns a Decoder reading from r.
func NewDecoder(r io.Reader) *Decoder {
	return &Decoder{r: r}
}

// ReadFrame reads the next valid frame from the stream. The returned Frame and
// its Payload belong to the Decoder and are valid until the next call to
// ReadFrame; copy the payload to keep it. Bytes read together with an error are
// processed first, so a complete frame delivered with io.EOF is returned and
// the error is reported by the next call.
func (d *Decoder) ReadFrame() (*Frame, error) {
	for {
		n, ok := d.p.Feed(d.in[d.pos:d.end])
		d.pos += n
		if ok {
			d.f = d.p.Frame()
			return &d.f, nil
		}
		if d.err != nil {
			err := d.err
			d.err = nil
			return nil, err
		}
		n, err := d.r.Read(d.in[:])
		d.pos, d.end = 0, n
		if err != nil {
			d.err = err
		} else if n == 0 {
			d.err = io.ErrNoProgress
		}
	}
}
