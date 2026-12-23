package crsf

import "encoding/binary"

// timingSubCmd is CRSF_HANDSET_SUBCMD_TIMING (crsf_protocol.h).
const timingSubCmd byte = 0x10

// TimingCorrection is the handset timing sync (Type 0x3A, sub-command 0x10) an
// ExpressLRS TX module sends so the handset can pace its RC frames. Both
// numbers are big-endian int32 in units of 0.1 µs ("10ths of us", ExpressLRS
// CRSFHandset.cpp: rate = htobe32(interval_us*10)).
type TimingCorrection struct {
	Dest   Address
	Origin Address
	// UpdateInterval100ns is the expected time between channel frames in
	// units of 0.1 µs (40000 = 4 ms = 250 Hz).
	UpdateInterval100ns int32
	// Offset100ns is the time offset to apply to the next frame in units of
	// 0.1 µs; positive means send later.
	Offset100ns int32
}

// DecodeTimingCorrection parses a timing correction extended frame.
func DecodeTimingCorrection(f *Frame) (*TimingCorrection, error) {
	tc := &TimingCorrection{}
	if err := DecodeTimingCorrectionInto(f, tc); err != nil {
		return nil, err
	}
	return tc, nil
}

// DecodeTimingCorrectionInto is DecodeTimingCorrection into a caller-owned
// value, without allocating.
func DecodeTimingCorrectionInto(f *Frame, tc *TimingCorrection) error {
	if f.Type != TypeTimingCorrect {
		return ErrTypeMismatch
	}
	if len(f.Payload) < 11 { // dest(1) + origin(1) + sub(1) + interval(4) + offset(4)
		return ErrFrameTooShort
	}
	p := f.Payload
	if p[2] != timingSubCmd {
		return ErrTypeMismatch
	}
	*tc = TimingCorrection{
		Dest:                Address(p[0]),
		Origin:              Address(p[1]),
		UpdateInterval100ns: int32(binary.BigEndian.Uint32(p[3:7])),
		Offset100ns:         int32(binary.BigEndian.Uint32(p[7:11])),
	}
	return nil
}

// EncodeTimingCorrection creates a timing correction frame.
func EncodeTimingCorrection(tc *TimingCorrection) *Frame {
	p := make([]byte, 11)
	p[0] = byte(tc.Dest)
	p[1] = byte(tc.Origin)
	p[2] = timingSubCmd
	binary.BigEndian.PutUint32(p[3:7], uint32(tc.UpdateInterval100ns))
	binary.BigEndian.PutUint32(p[7:11], uint32(tc.Offset100ns))
	return &Frame{Type: TypeTimingCorrect, Payload: p}
}
