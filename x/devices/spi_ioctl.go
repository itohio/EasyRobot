//go:build !tinygo

package devices

import "unsafe"

// spiIocTransfer is the kernel's struct spi_ioc_transfer (linux/spi/spidev.h): 32 bytes on every architecture.
type spiIocTransfer struct {
	txBuf       uint64
	rxBuf       uint64
	length      uint32
	speedHz     uint32
	delayUsecs  uint16
	bitsPerWord uint8
	csChange    uint8
	txNbits     uint8
	rxNbits     uint8
	pad         uint16
}

// iow is the kernel's _IOW(typ, nr, size) for the architectures Go runs on Linux with (amd64, arm64, 386, arm,
// riscv64): direction write = 1 in bits 30-31, size in bits 16-29, type in bits 8-15, number in bits 0-7.
// (MIPS, PowerPC and SPARC encode the direction differently; spidev is not used there.)
func iow(typ byte, nr uint8, size uintptr) uintptr {
	return 1<<30 | size<<16 | uintptr(typ)<<8 | uintptr(nr)
}

const spiIocMagic = 'k'

var (
	spiIocWrMode        = iow(spiIocMagic, 1, unsafe.Sizeof(uint8(0)))
	spiIocWrBitsPerWord = iow(spiIocMagic, 3, unsafe.Sizeof(uint8(0)))
	spiIocWrMaxSpeedHz  = iow(spiIocMagic, 4, unsafe.Sizeof(uint32(0)))
)

// spiIocMessage is SPI_IOC_MESSAGE(n): n chained transfers in one call. The size field is n structs; a size of 0
// is rejected by the driver.
func spiIocMessage(n int) uintptr {
	return iow(spiIocMagic, 0, uintptr(n)*unsafe.Sizeof(spiIocTransfer{}))
}
