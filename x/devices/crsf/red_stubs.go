package crsf

// Red-commit stubs: signatures only, replaced by the implementations that
// follow. Nothing here is correct yet.

type Parser struct{}

func (p *Parser) Feed(data []byte) (consumed int, ok bool) { return len(data), false }
func (p *Parser) Frame() Frame                             { return Frame{} }
func (p *Parser) Raw() []byte                              { return nil }
func (p *Parser) Reset()                                   {}
func (p *Parser) Dropped() uint32                          { return 0 }
func (p *Parser) BadCRC() uint32                           { return 0 }

func EncodeFrameTo(dst *[MaxFrameSize]byte, sync byte, typ Type, payload []byte) int { return 0 }
func EncodeChannelsTo(dst *[MaxFrameSize]byte, sync byte, ch *Channels) int          { return 0 }
func EncodeBindTo(dst *[MaxFrameSize]byte, sync byte, dest, origin Address) int      { return 0 }
func EncodeParamReadTo(dst *[MaxFrameSize]byte, sync byte, dest, origin Address, index, chunk uint8) int {
	return 0
}
func EncodeParamWriteByteTo(dst *[MaxFrameSize]byte, sync byte, dest, origin Address, index, value uint8) int {
	return 0
}
func EncodeBind(dest, origin Address) *Frame { return &Frame{} }

type ParamChunk struct {
	Dest, Origin    Address
	Index           uint8
	ChunksRemaining uint8
	Data            []byte
}

func DecodeParamChunk(f *Frame) (ParamChunk, error) { return ParamChunk{}, ErrParamInvalid }

const ParamEntryMax = 320

type ParamAssembler struct{}

func (a *ParamAssembler) Reset(index uint8)                {}
func (a *ParamAssembler) NextChunk() uint8                 { return 0 }
func (a *ParamAssembler) Add(c ParamChunk) (done, ok bool) { return false, false }
func (a *ParamAssembler) Data() []byte                     { return nil }
func (a *ParamAssembler) Index() uint8                     { return 0 }
func ParseParamEntry(index uint8, data []byte) (ParamEntry, error) {
	return ParamEntry{}, ErrParamInvalid
}

// Constants that only name wire values (correct from the start).
const (
	ParamUint64     ParamType = 6
	ParamInt64      ParamType = 7
	ParamInfo       ParamType = 12
	ParamVTX        ParamType = 15
	ParamHiddenFlag           = 0x80

	CmdRX CommandID = 0x10

	CommandStepIdle       = 0
	CommandStepClick      = 1
	CommandStepExecuting  = 2
	CommandStepAskConfirm = 3
	CommandStepConfirmed  = 4
	CommandStepCancel     = 5
	CommandStepQuery      = 6
)

type CommandState struct {
	Step, Timeout uint8
	Info          string
}

func (pe *ParamEntry) Command() (CommandState, error) { return CommandState{}, ErrParamInvalid }

func PowerMilliwatts(idx uint8) uint16 { return 0 }
func PowerIndex(mw uint16) uint8       { return 0 }
