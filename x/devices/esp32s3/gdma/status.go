package gdma

// Status is a channel's raw interrupt status (IN_INT_RAW). The bits are ESP-IDF's soc/esp32s3/include/soc/gdma_reg.h and TinyGo's SVD; the TRM
// v1.8 documents bits 0-5 only and marks the FIFO-fault bits 6-9 reserved; on the board they stayed clear on 80 good back-to-back frames
// (ER-ESP32CAM-E7 review fixes).
type Status uint32

// Bits of IN_INT_RAW the predicates read.
const (
	stEOF       = 1 << 1                    // IN_SUC_EOF
	stDscrErr   = 1 << 3                    // IN_DSCR_ERR
	stDscrEmpty = 1 << 4                    // IN_DSCR_EMPTY
	stFIFOFault = 1<<6 | 1<<7 | 1<<8 | 1<<9 // INFIFO_OVF_L1, UDF_L1, OVF_L3, UDF_L3
)

// EOF reports a received end-of-frame descriptor (IN_SUC_EOF).
func (s Status) EOF() bool { return uint32(s)&stEOF != 0 }

// DescErr reports a descriptor error (IN_DSCR_ERR).
func (s Status) DescErr() bool { return uint32(s)&stDscrErr != 0 }

// DescEmpty reports that the controller ran out of descriptors (IN_DSCR_EMPTY).
func (s Status) DescEmpty() bool { return uint32(s)&stDscrEmpty != 0 }

// FIFOFault reports an overflow or underflow of the channel's FIFO (L1 or L3).
func (s Status) FIFOFault() bool { return uint32(s)&stFIFOFault != 0 }

// Done reports a status that ends the wait for a frame: EOF, a descriptor problem or a FIFO fault. The FIFO watermark bit does not.
func (s Status) Done() bool { return uint32(s)&(stEOF|stDscrErr|stDscrEmpty|stFIFOFault) != 0 }

// Peripheral is the value of a channel's PERI_SEL: which peripheral the channel serves. Values come from ESP-IDF's gdma_reg.h / gdma_channel.h (0 SPI2, 1 SPI3, 2 UHCI0, 3 I2S0, 4 I2S1, 5 LCD_CAM ...), never from a guess; 0x3F is "none".
type Peripheral uint8

// PeriphLCDCAM selects LCD_CAM (PERI_SEL also gates the channel's memory access, ER-ESP32CAM-E3). Further peripherals are added when a user of
// one has been brought up on a board.
const PeriphLCDCAM Peripheral = 5

// Mem is the kind of memory a channel writes: how its bursts are set.
type Mem uint8

const (
	// MemInternal is DMA-capable internal SRAM: RX.Start sets descriptor and data bursts on.
	MemInternal Mem = iota // DMA-capable internal SRAM: descriptor and data bursts on
	// MemExternal is PSRAM behind the cache: RX.Start clears the bursts and the external-memory block-size field.
	MemExternal // PSRAM behind the cache: no bursts, external-memory block size 16 B (esp32-camera's psram_mode)
)
