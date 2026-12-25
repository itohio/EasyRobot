package peg

// State captures decoded fields and can be cloned for backtracking.
type State interface {
	Clone() State
	Merge(other State)
	ResetFields()

	AddField(field DecodedField)
	Fields() []DecodedField

	Packet() []byte
	SetPacket(data []byte)
	AppendPacket(data ...byte)

	DeclaredLength() int
	SetDeclaredLength(int)

	MaxLength() int
	SetMaxLength(int)

	CurrentLength() int

	SetDecision(Decision)
	Decision() Decision

	Offset() int
	SetOffset(int)
}

// DecodedField describes a parsed value.
type DecodedField struct {
	Name   string
	Offset int
	Type   FieldType
	Value  interface{}
}

// DefaultState provides a basic implementation.
type DefaultState struct {
	fields         []DecodedField
	packet         []byte
	declaredLength int
	maxLength      int
	decision       Decision
	offset         int
}

// NewDefaultState creates an empty state.
func NewDefaultState() *DefaultState {
	return &DefaultState{
		fields: make([]DecodedField, 0),
		packet: make([]byte, 0),
	}
}

// Clone returns a new DefaultState with a copy of the fields (shallow: each Value is shared), a copy of the packet, and
// the same declared length, maximum length and offset. The decision is not copied, so the clone's Decision is
// DecisionContinue.
func (s *DefaultState) Clone() State {
	cpFields := make([]DecodedField, len(s.fields))
	copy(cpFields, s.fields)
	return &DefaultState{
		fields:         cpFields,
		packet:         append([]byte{}, s.packet...),
		declaredLength: s.declaredLength,
		maxLength:      s.maxLength,
		offset:         s.offset,
	}
}

// Merge replaces the fields, packet, declared length, maximum length and offset of s with those of other, copying the
// slices; the decision is left as it was. It does nothing if other is not a *DefaultState.
func (s *DefaultState) Merge(other State) {
	if o, ok := other.(*DefaultState); ok {
		s.fields = append(s.fields[:0], o.fields...)
		s.packet = append(s.packet[:0], o.packet...)
		s.declaredLength = o.declaredLength
		s.maxLength = o.maxLength
		s.offset = o.offset
	}
}

// AddField appends field to the decoded fields.
func (s *DefaultState) AddField(field DecodedField) {
	s.fields = append(s.fields, field)
}

// Fields returns a copy of the decoded fields, in decode order; changing the slice does not change the state (a Value
// that is a reference is shared).
func (s *DefaultState) Fields() []DecodedField {
	return append([]DecodedField{}, s.fields...)
}

// ResetFields drops the decoded fields and keeps the packet, offset and lengths.
func (s *DefaultState) ResetFields() {
	s.fields = s.fields[:0]
}

// Packet returns a copy of the accumulated packet bytes.
func (s *DefaultState) Packet() []byte {
	return append([]byte{}, s.packet...)
}

// SetPacket replaces the packet with a copy of data, reusing the existing buffer when it is large enough.
func (s *DefaultState) SetPacket(data []byte) {
	if cap(s.packet) >= len(data) {
		s.packet = s.packet[:len(data)]
		copy(s.packet, data)
		return
	}
	s.packet = append(make([]byte, 0, len(data)), data...)
}

// AppendPacket appends bytes to the packet buffer.
func (s *DefaultState) AppendPacket(data ...byte) {
	s.packet = append(s.packet, data...)
}

// DeclaredLength returns the packet length announced by a length field, or 0 if none was set.
func (s *DefaultState) DeclaredLength() int {
	return s.declaredLength
}

// SetDeclaredLength sets the declared packet length, capped at MaxLength when a maximum is set; a length of 0 or less
// is ignored.
func (s *DefaultState) SetDeclaredLength(length int) {
	if length <= 0 {
		return
	}
	if s.maxLength > 0 && length > s.maxLength {
		s.declaredLength = s.maxLength
		return
	}
	s.declaredLength = length
}

// MaxLength returns the maximum packet length, or 0 if none was set.
func (s *DefaultState) MaxLength() int {
	return s.maxLength
}

// SetMaxLength lowers the maximum packet length to length: it only ever decreases (a larger value is ignored once a
// maximum is set), a length of 0 or less is ignored, and a declared length above the new maximum is lowered to it.
func (s *DefaultState) SetMaxLength(length int) {
	if length <= 0 {
		return
	}
	if s.maxLength == 0 || length < s.maxLength {
		s.maxLength = length
		if s.declaredLength > 0 && s.declaredLength > s.maxLength {
			s.declaredLength = s.maxLength
		}
	}
}

// CurrentLength returns the number of packet bytes accumulated so far.
func (s *DefaultState) CurrentLength() int {
	return len(s.packet)
}

// SetDecision records dec as the last decision of the pattern evaluation.
func (s *DefaultState) SetDecision(dec Decision) {
	s.decision = dec
}

// Decision returns the last recorded decision; it is DecisionContinue until SetDecision is called.
func (s *DefaultState) Decision() Decision {
	return s.decision
}

// Offset returns the index in the packet where the next field or literal is read.
func (s *DefaultState) Offset() int {
	return s.offset
}

// SetOffset sets the read position in the packet; it does not check it against the packet length.
func (s *DefaultState) SetOffset(offset int) {
	s.offset = offset
}
