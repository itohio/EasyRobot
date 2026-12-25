package crsf

// CommandID identifies a direct command realm (first payload byte after the
// extended header).
type CommandID byte

const (
	// CmdGeneralFC is command ID 0x0A, the flight controller general commands; EncodeBaudProposal and EncodeBaudConfirm
	// send their sub-commands under it.
	CmdGeneralFC CommandID = 0x0A // Flight controller general commands
	// CmdGeneralBluetooth is kept for source compatibility. In ExpressLRS
	// (crsf_protocol.h) 0x10 is CRSF_COMMAND_SUBCMD_RX, the receiver realm that
	// carries bind: use CmdRX. No ExpressLRS source names 0x10 Bluetooth.
	CmdGeneralBluetooth CommandID = 0x10
	// CmdGeneralWifi is command ID 0x11. It is declared only; nothing in this package sends or matches it.
	CmdGeneralWifi CommandID = 0x11
	// CmdGeneralVTX is command ID 0x08, named VTX. It is declared only; nothing in this package sends or matches it.
	CmdGeneralVTX CommandID = 0x08
	// CmdGeneralOSD is command ID 0x09, named OSD. It is declared only; nothing in this package sends or matches it.
	CmdGeneralOSD CommandID = 0x09
	// CmdGeneralRX is kept for source compatibility. 0x20 is not the receiver
	// realm of an ExpressLRS TX module; a frame using it does not bind. Use
	// CmdRX with SubCmdBindRX, or EncodeBind.
	CmdGeneralRX CommandID = 0x20
	// CmdRX is the receiver command realm (CRSF_COMMAND_SUBCMD_RX).
	CmdRX CommandID = 0x10
)

// SubCommandID provides finer granularity within a CommandID.
type SubCommandID byte

const (
	// SubCmdBindRX is sub-command 0x01 of CmdRX, which puts the receiver in bind mode; EncodeBind builds the frame.
	SubCmdBindRX SubCommandID = 0x01 // Bind receiver (CRSF_COMMAND_SUBCMD_RX_BIND, under CmdRX)
	// SubCmdModelSelect is sub-command 0x05, selecting a model ID. It is declared only; nothing in this package sends or
	// matches it.
	SubCmdModelSelect SubCommandID = 0x05 // Select model ID
	// SubCmdSetRXBaud is sub-command 0x70 of CmdGeneralFC, proposing a new baud rate; EncodeBaudProposal sends it.
	SubCmdSetRXBaud SubCommandID = 0x70 // Propose baud rate change (RX→FC)
	// SubCmdConfirmBaud is sub-command 0x71 of CmdGeneralFC, confirming a proposed baud rate; EncodeBaudConfirm sends it.
	SubCmdConfirmBaud SubCommandID = 0x71 // Confirm baud rate change (FC→RX)
)

// Command represents a CRSF direct command frame (Type 0x32).
type Command struct {
	Dest       Address
	Origin     Address
	ID         CommandID
	SubCommand SubCommandID
	Data       []byte
}

// EncodeCommand creates a Command frame with the proper command CRC8 appended.
// Wire format: [dest][origin][cmdID][subCmd][data...][cmdCRC8]
// The command CRC8 covers: frame type + dest + origin + cmdID + subCmd + data.
func EncodeCommand(cmd *Command) *Frame {
	payloadLen := 2 + 2 + len(cmd.Data) + 1 // dest+origin + id+sub + data + cmdCRC
	p := make([]byte, payloadLen)
	p[0] = byte(cmd.Dest)
	p[1] = byte(cmd.Origin)
	p[2] = byte(cmd.ID)
	p[3] = byte(cmd.SubCommand)
	copy(p[4:], cmd.Data)

	// Command CRC8 covers: type byte + full payload (excluding the crc byte itself)
	crcBuf := make([]byte, 1+payloadLen-1)
	crcBuf[0] = byte(TypeCommand)
	copy(crcBuf[1:], p[:payloadLen-1])
	p[payloadLen-1] = CommandCRC8(crcBuf)

	return &Frame{Type: TypeCommand, Payload: p}
}

// EncodeBind creates the command that makes an ExpressLRS TX module enter bind
// mode: type 0x32, payload [dest][origin][0x10][0x01]. ExpressLRS
// (TXModuleEndpoint.cpp) matches those two bytes and accepts the frame without
// the optional command CRC that EncodeCommand appends, so this is the form a
// handset sends (golden frame ee0632eeea10018e for sync 0xEE).
func EncodeBind(dest, origin Address) *Frame {
	return &Frame{Type: TypeCommand, Payload: []byte{byte(dest), byte(origin), byte(CmdRX), byte(SubCmdBindRX)}}
}

// DecodeCommand parses a direct command frame and validates its command CRC8.
func DecodeCommand(f *Frame) (*Command, error) {
	if f.Type != TypeCommand {
		return nil, ErrTypeMismatch
	}
	if len(f.Payload) < 5 { // dest+origin+id+sub+crc
		return nil, ErrFrameTooShort
	}

	p := f.Payload
	// Verify command CRC8
	crcBuf := make([]byte, 1+len(p)-1)
	crcBuf[0] = byte(TypeCommand)
	copy(crcBuf[1:], p[:len(p)-1])
	if CommandCRC8(crcBuf) != p[len(p)-1] {
		return nil, ErrCRCMismatch
	}

	return &Command{
		Dest:       Address(p[0]),
		Origin:     Address(p[1]),
		ID:         CommandID(p[2]),
		SubCommand: SubCommandID(p[3]),
		Data:       p[4 : len(p)-1],
	}, nil
}
