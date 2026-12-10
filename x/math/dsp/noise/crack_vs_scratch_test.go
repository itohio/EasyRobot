package noise

import (
	"encoding/binary"
	"os"
	"testing"
)

// TestWriteCrackVsScratch writes a mono 16-bit WAV for listening, only when NOISE_CRACKVS_WAV names the file: four isolated cracks (the
// pops' crack bank, variants 0, 5, 10 and 15), half a second of silence between them, then four isolated scratch hits (variants 0, 2,
// 4 and 6), all at the same peak (-12 dBFS), each read at the bank's own rate.
//
//	NOISE_CRACKVS_WAV=/tmp/crack-vs-scratch.wav go test -run WriteCrackVsScratch ./x/math/dsp/noise
func TestWriteCrackVsScratch(t *testing.T) {
	path := os.Getenv("NOISE_CRACKVS_WAV")
	if path == "" {
		t.Skip("set NOISE_CRACKVS_WAV to write the listening file")
	}
	var pcm []int16
	gap := make([]int16, LinkRate/2)
	add := func(hit []int16) {
		pcm = append(pcm, gap...)
		for _, v := range hit {
			pcm = append(pcm, int16(int32(v)/4)) // -12 dBFS
		}
	}
	for _, v := range []int{0, 5, 10, 15} {
		add(crackBank[v][:crackLen])
	}
	pcm = append(pcm, gap...)
	pcm = append(pcm, gap...) // a longer pause between the two kinds
	for _, v := range []int{0, 2, 4, 6} {
		add(scratchBank[v][:scratchLen])
	}
	pcm = append(pcm, gap...)
	b := make([]byte, 0, 44+2*len(pcm))
	b = append(b, "RIFF"...)
	b = binary.LittleEndian.AppendUint32(b, uint32(36+2*len(pcm)))
	b = append(b, "WAVEfmt "...)
	b = binary.LittleEndian.AppendUint32(b, 16)
	b = binary.LittleEndian.AppendUint16(b, 1)
	b = binary.LittleEndian.AppendUint16(b, 1)
	b = binary.LittleEndian.AppendUint32(b, LinkRate)
	b = binary.LittleEndian.AppendUint32(b, 2*LinkRate)
	b = binary.LittleEndian.AppendUint16(b, 2)
	b = binary.LittleEndian.AppendUint16(b, 16)
	b = append(b, "data"...)
	b = binary.LittleEndian.AppendUint32(b, uint32(2*len(pcm)))
	for _, s := range pcm {
		b = binary.LittleEndian.AppendUint16(b, uint16(s))
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}
