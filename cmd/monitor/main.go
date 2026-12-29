package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"syscall"
	"time"

	devio "github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/math/protocol/peg"
)

var (
	serialPort      = flag.String("port", "", "Serial port device (e.g., /dev/ttyUSB0 or COM3)")
	baudRate        = flag.Int("baud", 115200, "Serial port baud rate")
	headerHex       = flag.String("header", "AA", "Packet pattern (e.g., AA*L or AA*2LL; at most one * without a number)")
	bytesPerLine    = flag.Int("bytes-per-line", 64, "Number of bytes per line in hex output (default: 64)")
	strictCRC       = flag.Bool("crc", false, "Discard packets with invalid CRC (default: warn only)")
	showHelp        = flag.Bool("h", false, "Print detailed packet parsing format guide")
	captureMode     = flag.Bool("capture", false, "Capture all raw data and print as hex to stdout")
	showText        = flag.Bool("text", false, "Show printable text alongside hex output (like hex viewers)")
	precisionDigits = flag.Int("precision", 2, "Decimal digits when printing float/derived values")
	maxPacketLen    = flag.Int("maxlen", 2048, "Maximum packet length in bytes (safety cap)")
)

// PacketProcessor handles packet processing logic
type PacketProcessor struct {
	program   *peg.Program
	printer   *Printer
	crcVal    *CRCValidator
	strictCRC bool
	maxLen    int
}

// NewPacketProcessor creates a new packet processor
func NewPacketProcessor(program *peg.Program, strictCRC bool, maxLen int) *PacketProcessor {
	crcVal := NewCRCValidator()
	printer := NewPrinter(crcVal, *precisionDigits)

	return &PacketProcessor{
		program:   program,
		printer:   printer,
		crcVal:    crcVal,
		strictCRC: strictCRC,
		maxLen:    maxLen,
	}
}

// ProcessPacket processes a complete packet
func (pp *PacketProcessor) ProcessPacket(state peg.State, packetCount int, isAlternative bool, showText bool) {
	packet := state.Packet()
	crcValid, _ := pp.crcVal.Validate(state)
	shouldDiscard := pp.strictCRC && !crcValid

	if shouldDiscard {
		slog.Debug("Discarded packet due to invalid CRC", "length", len(packet))
		return
	}

	fmt.Println("\n========================================")
	if isAlternative {
		fmt.Printf("Packet #%d (ALTERNATIVE, length: %d bytes)", packetCount, len(packet))
	} else {
		fmt.Printf("Packet #%d (length: %d bytes)", packetCount, len(packet))
	}
	if crcValid && pp.crcVal.HasCRC(state) {
		fmt.Print(" [CRC VALID]")
	}
	fmt.Println()
	pp.printer.PrintPacket(state, *bytesPerLine, isAlternative, pp.strictCRC, showText)
	fmt.Println("========================================")
}

// runCaptureMode handles raw data capture and prints hex to stdout
func runCaptureMode(ctx context.Context, ser devio.Serial, printer *Printer) error {
	slog.Info("Capture mode enabled",
		"port", *serialPort,
		"baud", *baudRate,
	)

	buf := make([]byte, 1024)
	lineBuffer := make([]byte, 0, *bytesPerLine)

	for {
		select {
		case <-ctx.Done():
			// Print any remaining bytes in buffer
			if len(lineBuffer) > 0 {
				printer.PrintHexLine(lineBuffer, *bytesPerLine, *showText)
			}
			return nil
		default:
		}

		n, err := ser.Read(buf)
		if n > 0 {
			// Process bytes in chunks to respect bytes-per-line
			for i := 0; i < n; i++ {
				lineBuffer = append(lineBuffer, buf[i])
				if len(lineBuffer) >= *bytesPerLine {
					printer.PrintHexLine(lineBuffer, *bytesPerLine, *showText)
					lineBuffer = lineBuffer[:0]
				}
			}
		}
		if err != nil {
			if err == io.EOF {
				slog.Debug("EOF received (continuing)")
				time.Sleep(10 * time.Millisecond)
				continue
			}
			slog.Warn("Read error", "err", err)
		}
	}
}

// ProcessSerialStream processes the serial stream for packet patterns
func processSerialStream(ctx context.Context, ser devio.Serial, processor *PacketProcessor) error {
	buf := make([]byte, 1024)
	packets := make([]peg.State, 0)
	packetCount := 0

	for {
		select {
		case <-ctx.Done():
			slog.Info("Stopping", "reason", "context cancelled", "packets", packetCount)
			return nil
		default:
		}

		n, err := ser.Read(buf)
		if n > 0 {
			packets, packetCount = processor.processBytes(buf[:n], packets, packetCount)
		}
		if err != nil {
			if err == io.EOF {
				slog.Debug("EOF received (continuing)", "packets", packetCount)
				time.Sleep(10 * time.Millisecond)
				continue
			}
			slog.Warn("Read error", "err", err, "packets", packetCount)
		}
	}
}

// processBytes processes incoming bytes using the PEG parser
// Follows the pattern from SPEC.md: maintain a list of packet states,
// append bytes to all, then evaluate and handle decisions
func (pp *PacketProcessor) processBytes(data []byte, packets []peg.State, packetCount int) ([]peg.State, int) {
	// Process each byte individually
	for _, b := range data {
		// Create new packet state if list is empty (per SPEC.md example)
		// This allows pattern matching to restart when all packets are dropped/emitted
		if len(packets) == 0 {
			state := peg.NewDefaultState()
			if pp.maxLen > 0 {
				state.SetMaxLength(pp.maxLen)
			}
			packets = append(packets, state)
		}

		// Add byte to all packet states
		for _, packet := range packets {
			packet.AppendPacket(b)
		}

		// Evaluate all packets
		for i := len(packets) - 1; i >= 0; i-- {
			packet := packets[i]
			decision, err := pp.program.Decide(packet)
			if err != nil {
				slog.Debug("Packet evaluation error", "err", err, "length", packet.CurrentLength())
				// Remove packet on error
				packets = append(packets[:i], packets[i+1:]...)
				continue
			}

			packetLen := packet.CurrentLength()
			slog.Debug("Packet decision",
				"decision", decision,
				"length", packetLen,
				"declared_length", packet.DeclaredLength(),
				"max_length", packet.MaxLength(),
			)

			switch decision {
			case peg.DecisionDrop:
				// Remove dropped packet
				slog.Debug("Dropping packet", "length", packetLen)
				packets = append(packets[:i], packets[i+1:]...)
			case peg.DecisionEmit:
				// Process complete packet
				packetCount++
				slog.Info("Emitting packet", "count", packetCount, "length", packetLen)
				pp.ProcessPacket(packet, packetCount, false, *showText)
				// Remove emitted packet
				packets = append(packets[:i], packets[i+1:]...)
			case peg.DecisionContinue:
				// Keep accumulating
				// Check for max length
				if pp.maxLen > 0 && packetLen > pp.maxLen {
					slog.Debug("Dropping packet (exceeded max length)", "length", packetLen, "max", pp.maxLen)
					packets = append(packets[:i], packets[i+1:]...)
				}
			}
		}
	}

	// Limit number of active packets to prevent memory issues
	maxPackets := 10
	if len(packets) > maxPackets {
		// Keep only the most recent packets
		packets = packets[len(packets)-maxPackets:]
	}

	return packets, packetCount
}

// formatGuide is the pattern help text. It is written as is, not through a
// Print function: its % decode-field prefixes are literal text, which vet's
// printf check flags in a Println argument.
const formatGuide = `Packet Pattern Format Guide
===========================

BASIC SYNTAX:
  - Hex bytes: AA, BB, 1C, etc. (exact match)
  - Wildcard: * (ignore/skip one byte)
  - Offset: #N (jump to absolute byte offset N)

LENGTH FIELDS:
  - L     : 1-byte length field
  - LL    : 2-byte length field (big-endian)
  - ll    : 2-byte length field (little-endian)

DECODE FIELDS (use % prefix):
  Integers (signed):
    %i     : int8
    %ii    : int16 (little-endian)
    %II    : int16 (big-endian)
    %iii   : int24 (little-endian)
    %III   : int24 (big-endian)
    %iiii  : int32 (little-endian)
    %IIII  : int32 (big-endian)

  Integers (unsigned):
    %u     : uint8
    %uu    : uint16 (little-endian)
    %UU    : uint16 (big-endian)
    %uuu   : uint24 (little-endian)
    %UUU   : uint24 (big-endian)
    %uuuu  : uint32 (little-endian)
    %UUUU  : uint32 (big-endian)

  Floating point:
    %f     : float32 (little-endian)
    %F     : float64 (little-endian)

  CRC:
    %c     : CRC8
    %cc    : CRC16 cumulative (little-endian)

  Arrays:
    %5f    : array of 5 float32 values
    %10u   : array of 10 uint8 values
    %3ii   : array of 3 int16 values (little-endian)

EXAMPLES:
  Simple header:
    AA                    -> Match 0xAA byte

  Header with length:
    AA*L                  -> 0xAA, skip 1 byte, 1-byte length
    AA**LL                -> 0xAA, skip 2 bytes, 2-byte length (big-endian)

  With offset jump:
    AA#7%ii               -> 0xAA at start, jump to offset 7, read int16
    AA#7%ii%5ii           -> 0xAA, jump to offset 7, read int16, then array of 5 int16

  Complex pattern:
    AA*L%u%ii%cc          -> 0xAA, skip 1, length, uint8, int16, CRC16

  With arrays:
    AA*L%10u%cc           -> 0xAA, skip 1, length, array of 10 uint8, CRC16

FLAGS:
  -crc                    : Discard packets with invalid CRC (default: warn only)
  -bytes-per-line N        : Number of bytes per line in hex output (default: 64)
  -capture                 : Capture all raw data and print as hex to stdout
  -text                    : Show printable text alongside hex output (like hex viewers)

NOTES:
  - Exact matches (hex bytes) must always match for packet detection
  - Offset (#N) jumps to absolute byte position N from packet start
  - Length fields are used to determine packet boundaries
  - CRC fields are validated; use -crc to discard invalid packets
  - Alternative packets with valid CRC are automatically promoted to main packets
  - Capture mode writes raw binary data for later analysis

`

func printFormatGuide() {
	io.WriteString(os.Stdout, formatGuide)
}

func main() {
	flag.Parse()

	if *showHelp {
		printFormatGuide()
		os.Exit(0)
	}

	if *serialPort == "" {
		slog.Error("Serial port required", "flag", "--serial")
		flag.Usage()
		os.Exit(1)
	}

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()

	config := devio.DefaultSerialConfig()
	config.BaudRate = *baudRate
	ser, err := devio.NewSerialWithConfig(*serialPort, config)
	if err != nil {
		slog.Error("Failed to open serial port", "port", *serialPort, "baud", *baudRate, "err", err)
		os.Exit(1)
	}
	defer func() {
		slog.Info("Closing serial port", "port", *serialPort)
		ser.Close()
	}()

	if *captureMode {
		crcVal := NewCRCValidator()
		printer := NewPrinter(crcVal, *precisionDigits)
		if err := runCaptureMode(ctx, ser, printer); err != nil {
			slog.Error("Capture mode failed", "err", err)
			os.Exit(1)
		}
		return
	}

	// Use pattern as-is; max length can be set via $N syntax or via state.SetMaxLength()
	pattern := *headerHex

	program, err := peg.Compile(pattern)
	if err != nil {
		slog.Error("Failed to compile packet pattern", "pattern", *headerHex, "err", err)
		os.Exit(1)
	}

	// Set max length on program if specified (via state.SetMaxLength in processBytes)

	slog.Info("Serial port opened successfully",
		"port", *serialPort,
		"baud", *baudRate,
		"pattern", *headerHex,
	)

	fmt.Println("Reading data from serial port (press Ctrl+C to stop)...")
	fmt.Printf("Pattern: %s\n", *headerHex)
	if *maxPacketLen > 0 {
		fmt.Printf("Max packet length: %d bytes\n", *maxPacketLen)
	}
	fmt.Println("Packet delimiter: ========================================")
	fmt.Println()

	processor := NewPacketProcessor(program, *strictCRC, *maxPacketLen)
	if err := processSerialStream(ctx, ser, processor); err != nil {
		slog.Error("Serial stream processing failed", "err", err)
		os.Exit(1)
	}
}
