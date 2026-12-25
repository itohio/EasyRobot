package crsf

import (
	"encoding/binary"
	"errors"
)

// ParamType identifies the data type of a CRSF parameter. The values are
// ExpressLRS crsf_value_type_e (crsf_protocol.h).
type ParamType uint8

const (
	// ParamUint8 is the parameter type 0: an unsigned 8-bit integer (CRSF_UINT8).
	ParamUint8 ParamType = 0 // CRSF_UINT8
	// ParamInt8 is the parameter type 1: a signed 8-bit integer (CRSF_INT8).
	ParamInt8 ParamType = 1 // CRSF_INT8
	// ParamUint16 is the parameter type 2: an unsigned 16-bit integer (CRSF_UINT16).
	ParamUint16 ParamType = 2 // CRSF_UINT16
	// ParamInt16 is the parameter type 3: a signed 16-bit integer (CRSF_INT16).
	ParamInt16 ParamType = 3 // CRSF_INT16
	// ParamUint32 is the parameter type 4: an unsigned 32-bit integer (CRSF_UINT32).
	ParamUint32 ParamType = 4 // CRSF_UINT32
	// ParamInt32 is the parameter type 5: a signed 32-bit integer (CRSF_INT32).
	ParamInt32 ParamType = 5 // CRSF_INT32
	// ParamUint64 is the parameter type 6: an unsigned 64-bit integer (CRSF_UINT64).
	ParamUint64 ParamType = 6 // CRSF_UINT64
	// ParamInt64 is the parameter type 7: a signed 64-bit integer (CRSF_INT64).
	ParamInt64 ParamType = 7 // CRSF_INT64
	// ParamFloat is the parameter type 8: a float (CRSF_FLOAT).
	ParamFloat ParamType = 8 // CRSF_FLOAT
	// ParamTextSelect is the parameter type 9: a selection from a list of texts (CRSF_TEXT_SELECTION).
	ParamTextSelect ParamType = 9 // CRSF_TEXT_SELECTION
	// ParamString is the parameter type 10: a string (CRSF_STRING).
	ParamString ParamType = 10 // CRSF_STRING
	// ParamFolder is the parameter type 11: a folder of other fields (CRSF_FOLDER).
	ParamFolder ParamType = 11 // CRSF_FOLDER
	// ParamInfo is the parameter type 12: a read-only name and value text (CRSF_INFO).
	ParamInfo ParamType = 12 // CRSF_INFO, a read-only name/value text
	// ParamCommand is the parameter type 13: a command field (CRSF_COMMAND).
	ParamCommand ParamType = 13 // CRSF_COMMAND
	// ParamVTX is the parameter type 15: a VTX field (CRSF_VTX).
	ParamVTX ParamType = 15 // CRSF_VTX
	// ParamOutOfRange is the parameter type 127: the out-of-range marker (CRSF_OUT_OF_RANGE).
	ParamOutOfRange ParamType = 127 // CRSF_OUT_OF_RANGE

	// ParamHiddenFlag is or'ed into the type byte on the wire to hide the
	// field from the normal Lua view (CRSF_FIELD_HIDDEN).
	ParamHiddenFlag = 0x80
)

// Command steps of a ParamCommand field (ExpressLRS commandStep_e). A handset
// starts a command by writing CommandStepClick; the module may answer
// CommandStepAskConfirm, which the handset confirms with CommandStepConfirmed.
const (
	CommandStepIdle       = 0
	CommandStepClick      = 1
	CommandStepExecuting  = 2
	CommandStepAskConfirm = 3
	CommandStepConfirmed  = 4
	CommandStepCancel     = 5
	CommandStepQuery      = 6
)

// ParamAccess flags for parameter read/write access.
type ParamAccess uint8

const (
	// ParamHidden is the ParamAccess value 0. It is declared only; nothing in this module uses it.
	ParamHidden ParamAccess = 0
	// ParamReadOnly is the ParamAccess value 1. It is declared only; nothing in this module uses it.
	ParamReadOnly ParamAccess = 1
	// ParamReadWrite is the ParamAccess value 3. It is declared only; nothing in this module uses it.
	ParamReadWrite ParamAccess = 3
)

var (
	// ErrParamChunkIncomplete is declared for an entry whose chunks are not all received; nothing in this module returns
	// it (ParamAssembler.Add reports done instead).
	ErrParamChunkIncomplete = errors.New("crsf: parameter chunk incomplete")
	// ErrParamInvalid is returned by ParseParamEntry when the entry data is shorter than 3 bytes or its name is not
	// NUL-terminated, and by ParamEntry.Command when the entry is not a ParamCommand or its value is shorter than 2 bytes.
	ErrParamInvalid = errors.New("crsf: invalid parameter data")
)

// ParamEntry is a parameter settings entry (Type 0x2B) once its first chunk
// (or all chunks, see ParamAssembler) is available.
type ParamEntry struct {
	Dest   Address
	Origin Address
	// Index is the field id the entry describes.
	Index uint8
	// ChunksRemaining is how many chunks follow the frame this entry was
	// decoded from; 0 means the entry was complete.
	ChunksRemaining uint8

	Parent uint8
	Type   ParamType
	// Hidden is set when the module marked the field hidden (ParamHiddenFlag).
	Hidden bool
	Name   string

	// Value holds the type-specific bytes after the name.
	Value []byte
}

// ParamRead is a request to read a parameter entry (Type 0x2C).
type ParamRead struct {
	Dest   Address
	Origin Address
	Index  uint8
	Chunk  uint8
}

// ParamWrite is a request to write a parameter value (Type 0x2D).
type ParamWrite struct {
	Dest   Address
	Origin Address
	Index  uint8
	Value  []byte
}

// EncodeParamRead creates a parameter read request frame.
func EncodeParamRead(pr *ParamRead) *Frame {
	p := []byte{byte(pr.Dest), byte(pr.Origin), pr.Index, pr.Chunk}
	return &Frame{Type: TypeParamRead, Payload: p}
}

// DecodeParamRead parses a parameter read request frame.
func DecodeParamRead(f *Frame) (*ParamRead, error) {
	if f.Type != TypeParamRead {
		return nil, ErrTypeMismatch
	}
	if len(f.Payload) < 4 {
		return nil, ErrFrameTooShort
	}
	return &ParamRead{
		Dest:   Address(f.Payload[0]),
		Origin: Address(f.Payload[1]),
		Index:  f.Payload[2],
		Chunk:  f.Payload[3],
	}, nil
}

// EncodeParamWrite creates a parameter write request frame.
func EncodeParamWrite(pw *ParamWrite) *Frame {
	p := make([]byte, 3+len(pw.Value))
	p[0] = byte(pw.Dest)
	p[1] = byte(pw.Origin)
	p[2] = pw.Index
	copy(p[3:], pw.Value)
	return &Frame{Type: TypeParamWrite, Payload: p}
}

// DecodeParamWrite parses a parameter write request frame.
func DecodeParamWrite(f *Frame) (*ParamWrite, error) {
	if f.Type != TypeParamWrite {
		return nil, ErrTypeMismatch
	}
	if len(f.Payload) < 4 {
		return nil, ErrFrameTooShort
	}
	return &ParamWrite{
		Dest:   Address(f.Payload[0]),
		Origin: Address(f.Payload[1]),
		Index:  f.Payload[2],
		Value:  f.Payload[3:],
	}, nil
}

// ParamChunk is one parameter settings entry frame (Type 0x2B). ExpressLRS
// sends [dest][origin][field][chunks remaining] followed by a slice of the
// entry; the frame does not say which chunk it is, the requester knows
// (ParamAssembler tracks it). Data aliases the frame payload.
type ParamChunk struct {
	Dest            Address
	Origin          Address
	Index           uint8
	ChunksRemaining uint8
	Data            []byte
}

// ParamChunkMax is the most entry data bytes one 0x2B frame can carry.
const ParamChunkMax = MaxPayload - 4

// ParamEntryMax bounds an assembled parameter entry (ExpressLRS builds
// entries of at most 256 bytes plus a 4 byte header).
const ParamEntryMax = 320

// DecodeParamChunk parses a parameter settings entry frame without
// interpreting its data.
func DecodeParamChunk(f *Frame) (ParamChunk, error) {
	if f.Type != TypeParamEntry {
		return ParamChunk{}, ErrTypeMismatch
	}
	if len(f.Payload) < 4 {
		return ParamChunk{}, ErrFrameTooShort
	}
	return ParamChunk{
		Dest:            Address(f.Payload[0]),
		Origin:          Address(f.Payload[1]),
		Index:           f.Payload[2],
		ChunksRemaining: f.Payload[3],
		Data:            f.Payload[4:],
	}, nil
}

// ParamAssembler joins the chunks of one parameter entry in a fixed buffer.
// The zero value is ready after Reset.
type ParamAssembler struct {
	buf    [ParamEntryMax]byte
	n      int
	index  uint8
	chunks uint8 // chunks received
}

// Reset starts assembling the entry of field index.
func (a *ParamAssembler) Reset(index uint8) {
	a.n, a.index, a.chunks = 0, index, 0
}

// NextChunk is the chunk number to request next (ParamRead.Chunk).
func (a *ParamAssembler) NextChunk() uint8 { return a.chunks }

// Add appends a chunk. done reports that the entry is complete. ok is false
// when the chunk belongs to another field or would overflow ParamEntryMax; the
// assembler keeps its state and the caller may ignore the chunk.
func (a *ParamAssembler) Add(c ParamChunk) (done, ok bool) {
	if c.Index != a.index || a.n+len(c.Data) > len(a.buf) {
		return false, false
	}
	a.n += copy(a.buf[a.n:], c.Data)
	a.chunks++
	return c.ChunksRemaining == 0, true
}

// Data returns the entry data assembled so far; it aliases the assembler.
func (a *ParamAssembler) Data() []byte { return a.buf[:a.n] }

// Index returns the field being assembled.
func (a *ParamAssembler) Index() uint8 { return a.index }

// ParseParamEntry parses assembled entry data: [parent][type|hidden][name NUL]
// followed by the type-specific value. Value aliases data.
func ParseParamEntry(index uint8, data []byte) (ParamEntry, error) {
	if len(data) < 3 {
		return ParamEntry{}, ErrParamInvalid
	}
	nameEnd := 2
	for nameEnd < len(data) && data[nameEnd] != 0 {
		nameEnd++
	}
	if nameEnd == len(data) {
		return ParamEntry{}, ErrParamInvalid // name not terminated
	}
	pe := ParamEntry{
		Index:  index,
		Parent: data[0],
		Type:   ParamType(data[1] &^ ParamHiddenFlag),
		Hidden: data[1]&ParamHiddenFlag != 0,
		Name:   string(data[2:nameEnd]),
	}
	if rest := data[nameEnd+1:]; len(rest) > 0 {
		pe.Value = rest
	}
	return pe, nil
}

// DecodeParamEntry parses a parameter entry frame that carries the first
// chunk of an entry (the whole entry when ChunksRemaining is 0). For entries
// that span several frames use DecodeParamChunk and ParamAssembler.
func DecodeParamEntry(f *Frame) (*ParamEntry, error) {
	c, err := DecodeParamChunk(f)
	if err != nil {
		return nil, err
	}
	pe, err := ParseParamEntry(c.Index, c.Data)
	if err != nil {
		return nil, err
	}
	pe.Dest, pe.Origin, pe.ChunksRemaining = c.Dest, c.Origin, c.ChunksRemaining
	return &pe, nil
}

// EncodeParamEntry creates a parameter entry frame holding the whole entry as
// its first chunk.
func EncodeParamEntry(pe *ParamEntry) *Frame {
	nameBytes := len(pe.Name) + 1 // null-terminated
	payload := make([]byte, 4+2+nameBytes+len(pe.Value))
	payload[0] = byte(pe.Dest)
	payload[1] = byte(pe.Origin)
	payload[2] = pe.Index
	payload[3] = pe.ChunksRemaining
	payload[4] = pe.Parent
	payload[5] = byte(pe.Type) &^ ParamHiddenFlag
	if pe.Hidden {
		payload[5] |= ParamHiddenFlag
	}
	copy(payload[6:], pe.Name)
	copy(payload[6+nameBytes:], pe.Value)
	return &Frame{Type: TypeParamEntry, Payload: payload}
}

// CommandState is the state carried by the value of a ParamCommand entry.
type CommandState struct {
	Step    uint8  // one of the CommandStep constants
	Timeout uint8  // in units of 10 ms
	Info    string // status text shown to the user
}

// Command decodes the value of a ParamCommand entry.
func (pe *ParamEntry) Command() (CommandState, error) {
	if pe.Type != ParamCommand || len(pe.Value) < 2 {
		return CommandState{}, ErrParamInvalid
	}
	info := pe.Value[2:]
	for i, c := range info {
		if c == 0 {
			info = info[:i]
			break
		}
	}
	return CommandState{Step: pe.Value[0], Timeout: pe.Value[1], Info: string(info)}, nil
}

// ParamValueUint8 extracts a uint8 value from a parameter entry's Value field.
func ParamValueUint8(pe *ParamEntry) (value, min, max, def uint8, err error) {
	if len(pe.Value) < 4 {
		return 0, 0, 0, 0, ErrParamInvalid
	}
	return pe.Value[0], pe.Value[1], pe.Value[2], pe.Value[3], nil
}

// ParamValueUint16 extracts a uint16 value from a parameter entry's Value field.
func ParamValueUint16(pe *ParamEntry) (value, min, max, def uint16, err error) {
	if len(pe.Value) < 8 {
		return 0, 0, 0, 0, ErrParamInvalid
	}
	return binary.LittleEndian.Uint16(pe.Value[0:2]),
		binary.LittleEndian.Uint16(pe.Value[2:4]),
		binary.LittleEndian.Uint16(pe.Value[4:6]),
		binary.LittleEndian.Uint16(pe.Value[6:8]),
		nil
}

// ParamValueTextSelect extracts a text-select value (current index + semicolon-separated options).
func ParamValueTextSelect(pe *ParamEntry) (current uint8, options string, err error) {
	if len(pe.Value) < 2 {
		return 0, "", ErrParamInvalid
	}
	current = pe.Value[0]
	// Options are null-terminated string following the value byte
	optEnd := 1
	for optEnd < len(pe.Value) && pe.Value[optEnd] != 0 {
		optEnd++
	}
	return current, string(pe.Value[1:optEnd]), nil
}
