package noise

import (
	"crypto/md5"
	"encoding/binary"
	"encoding/hex"
	"testing"
)

// The scratch bank is the accepted sound of the pedal image E4 (lofi-pedal 48e6719): its table is E4's byte for byte. The MD5 is of the table's
// int16 values, little endian, as rs_bank.go of that commit holds them.
const e4BankMD5 = "10a92cfd762cd4adf2e407b806d79473"

func TestScratchBankIsE4sBank(t *testing.T) {
	buf := make([]byte, 0, 2*len(rsBankData))
	for _, v := range rsBankData {
		buf = binary.LittleEndian.AppendUint16(buf, uint16(v))
	}
	if len(buf) != 38392 {
		t.Errorf("the table is %d bytes, want 38392", len(buf))
	}
	if sum := md5.Sum(buf); hex.EncodeToString(sum[:]) != e4BankMD5 {
		t.Errorf("the table's MD5 is %x, E4's is %s", sum, e4BankMD5)
	}
}

// The table is what its generator promised: offsets chain, no variant longer than 40 ms at the port's rate, each peaks at 30,000 over both
// channels, each begins and ends on near silence.
func TestScratchBankStructure(t *testing.T) {
	off := int32(0)
	for v := range rsBankVariants {
		if rsBankOff[v] != off {
			t.Errorf("variant %d starts at frame %d, the previous one ends at %d", v, rsBankOff[v], off)
		}
		n := rsBankLen[v]
		if n < 100 || float64(n)/48046.875 > 0.0401 {
			t.Errorf("variant %d is %d frames (%.1f ms), want at most 40 ms", v, n, 1000*float64(n)/48046.875)
		}
		var pk int32
		for i := 2 * off; i < 2*(off+n); i++ {
			pk = max(pk, abs32(int32(rsBankData[i])))
		}
		if pk != 30000 {
			t.Errorf("variant %d peaks at %d, want 30000", v, pk)
		}
		for _, i := range []int32{2 * off, 2*off + 1, 2*(off+n) - 2, 2*(off+n) - 1} {
			if abs32(int32(rsBankData[i])) > 1500 { // the first and last frames of a variant: a fade in and out
				t.Errorf("variant %d: sample %d is %d at an edge, want near silence", v, i, rsBankData[i])
			}
		}
		off += n
	}
	if off != rsBankFrames {
		t.Errorf("the variants end at frame %d, rsBankFrames is %d", off, rsBankFrames)
	}
}
