package gdma

// Status is a channel's raw interrupt status (IN_INT_RAW). The bits are ESP-IDF's soc/esp32s3/include/soc/gdma_reg.h and TinyGo's SVD; the TRM
// v1.8 documents bits 0-5 only and marks the FIFO-fault bits 6-9 reserved; on the board they stayed clear on 80 good back-to-back frames
// (ER-ESP32CAM-E7 review fixes).
type Status uint32

// EOF reports a received end-of-frame descriptor (IN_SUC_EOF).
func (s Status) EOF() bool { return false }

// DescErr reports a descriptor error (IN_DSCR_ERR).
func (s Status) DescErr() bool { return false }

// DescEmpty reports that the controller ran out of descriptors (IN_DSCR_EMPTY).
func (s Status) DescEmpty() bool { return false }

// FIFOFault reports an overflow or underflow of the channel's FIFO (L1 or L3).
func (s Status) FIFOFault() bool { return false }

// Done reports a status that ends the wait for a frame: EOF, a descriptor problem or a FIFO fault. The FIFO watermark bit does not.
func (s Status) Done() bool { return false }

// Peripheral is the value of a channel's PERI_SEL: which peripheral the channel serves.
type Peripheral uint8

// PeriphLCDCAM selects LCD_CAM (PERI_SEL also gates the channel's memory access, ER-ESP32CAM-E3). Further peripherals are added when a user of
// one has been brought up on a board.
const PeriphLCDCAM Peripheral = 5

// Mem is the kind of memory a channel writes: how its bursts are set.
type Mem uint8

const (
	MemInternal Mem = iota // DMA-capable internal SRAM: descriptor and data bursts on
	MemExternal            // PSRAM behind the cache: no bursts, external-memory block size 16 B (esp32-camera's psram_mode)
)
