//go:build !tinygo

package devices

import (
	"testing"
	"unsafe"
)

// The kernel's struct spi_ioc_transfer is 32 bytes on every architecture (fixed-width fields), and
// SPI_IOC_MESSAGE(n) is _IOW('k', 0, char[n*32]). The number is built from the struct's own size, so a change
// to the struct changes the number with it; 0x40206b00 is the kernel's value for one message.
func TestSPIMessageIoctlCarriesTheTransferSize(t *testing.T) {
	if got := unsafe.Sizeof(spiIocTransfer{}); got != 32 {
		t.Fatalf("spiIocTransfer is %d bytes; the kernel's struct is 32", got)
	}
	for _, c := range []struct {
		n    int
		want uintptr
	}{{1, 0x40206b00}, {2, 0x40406b00}, {4, 0x40806b00}} {
		if got := spiIocMessage(c.n); got != c.want {
			t.Errorf("SPI_IOC_MESSAGE(%d) = %#x, want %#x", c.n, got, c.want)
		}
	}
}

// The configuration requests: _IOW('k', nr, size of the value).
func TestSPIConfigIoctlNumbers(t *testing.T) {
	for _, c := range []struct {
		name      string
		got, want uintptr
	}{
		{"WR_MODE", spiIocWrMode, 0x40016b01},
		{"WR_BITS_PER_WORD", spiIocWrBitsPerWord, 0x40016b03},
		{"WR_MAX_SPEED_HZ", spiIocWrMaxSpeedHz, 0x40046b04},
	} {
		if c.got != c.want {
			t.Errorf("SPI_IOC_%s = %#x, want %#x", c.name, c.got, c.want)
		}
	}
}
