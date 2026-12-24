package esp32i2s

// RED STUB (ER-ESP32I2S-OVERRUN-1): the functions exist so the tests compile and fail; the next commit writes them.

// RingBlocks is the number of receive buffers TinyGo keeps.
const RingBlocks = 0

func blocksProduced(elapsedNs int64, milliHz uint64) uint64 { return 0 }

func overrunsAtLeast(produced uint64, taken uint32) uint32 { return 0 }

// Overruns is the red stub.
func (p *Port) Overruns() uint32 { return 0 }
