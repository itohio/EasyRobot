package crc

import "math/bits"

// algorithm is one parametrised CRC in the terms of the RevEng catalogue (https://reveng.sourceforge.io/crc-catalogue/):
// width, poly (normal form, the x^width term left out), init, xorout, and refin = refout = reflected. Encoder and
// Decoder share it, so both compute the same value.
type algorithm struct {
	start     uint32 // the register at the start: init (reversed when reflected, as the register runs LSB first)
	xorOut    uint32
	width     int // 8, 16 or 32
	reflected bool
	table     [CRC32TableSize]uint32
}

// init builds the table. reflected selects the catalogue's refin = refout = true (CRC-32/ISO-HDLC,
// CRC-8/MAXIM-DOW, CRC-16/KERMIT) over refin = refout = false (CRC-8/SMBUS, CRC-16/IBM-3740, CRC-16/XMODEM).
//
// It fills a in place: returning the 1 KiB struct by value made TinyGo copy it word by word, about 5 KB of code per
// constructor call.
func (a *algorithm) init(polynomial, initial, xorOut uint32, width int, reflected bool) {
	if width != 8 && width != 16 && width != 32 {
		panic("CRC width must be 8, 16, or 32")
	}
	a.xorOut, a.width, a.reflected = xorOut, width, reflected
	mask := a.mask()
	polynomial &= mask
	a.start = initial & mask
	if reflected {
		polynomial = bits.Reverse32(polynomial) >> (32 - width)
		a.start = bits.Reverse32(a.start) >> (32 - width)
	}
	top := uint32(1) << (width - 1)
	for i := range a.table {
		var crc uint32
		if reflected {
			crc = uint32(i)
			for range 8 {
				if crc&1 != 0 {
					crc = crc>>1 ^ polynomial
				} else {
					crc >>= 1
				}
			}
		} else {
			crc = uint32(i) << (width - 8)
			for range 8 {
				if crc&top != 0 {
					crc = crc<<1 ^ polynomial
				} else {
					crc <<= 1
				}
			}
		}
		a.table[i] = crc & mask
	}
}

func (a *algorithm) mask() uint32 { return uint32(uint64(1)<<a.width - 1) }

// update folds data into the running register crc (start with a.start).
func (a *algorithm) update(crc uint32, data []byte) uint32 {
	if a.reflected {
		for _, b := range data {
			crc = crc>>8 ^ a.table[byte(crc)^b]
		}
		return crc
	}
	shift := a.width - 8
	for _, b := range data {
		crc = crc<<8 ^ a.table[byte(crc>>shift)^b]
	}
	return crc & a.mask()
}

// finish turns the running register into the CRC that is sent.
func (a *algorithm) finish(crc uint32) uint32 {
	return (crc ^ a.xorOut) & a.mask()
}

// sum is the CRC of data in one go.
func (a *algorithm) sum(data []byte) uint32 {
	return a.finish(a.update(a.start, data))
}

// extractCRC extracts the CRC value from the CRC bytes (little-endian).
func (a *algorithm) extractCRC(crcBytes []byte) uint32 {
	var crc uint32
	for i, b := range crcBytes {
		crc |= uint32(b) << (i * 8)
	}
	mask := uint32((1 << a.width) - 1)
	if a.width == 32 {
		mask = 0xFFFFFFFF
	}
	return crc & mask
}
