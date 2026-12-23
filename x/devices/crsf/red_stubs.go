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

// CmdRX is the receiver command realm.
const CmdRX CommandID = 0x10

func EncodeBind(dest, origin Address) *Frame { return &Frame{} }

func PowerMilliwatts(idx uint8) uint16 { return 0 }
func PowerIndex(mw uint16) uint8       { return 0 }
