package crsf

import (
	"bytes"
	"encoding/hex"
	"strings"
	"testing"
)

// The module side of the parameter protocol: builders for the entries a TX
// module serves and the chunk frames that carry them. The golden vectors were
// produced by the module simulator of an independent implementation (the one
// whose sim these builders replace); they are not computed with the code
// under test.

func TestParamEntryBuildersGolden(t *testing.T) {
	tests := []struct {
		name string
		got  []byte
		want string
	}{
		{"command", AppendParamCommand(nil, 3, "Bind", CommandStepIdle, 200, ""), "030d42696e640000c800"},
		{"command asking", AppendParamCommand(nil, 3, "Update", CommandStepAskConfirm, 200, "Enter?"), "030d5570646174650003c8456e7465723f00"},
		{"folder", AppendParamFolder(nil, 0, "Settings", []uint8{4, 5}), "000b53657474696e6773000405ff"},
		{"info", AppendParamInfo(nil, 0, "Version", "3.5.6"), "000c56657273696f6e00332e352e3600"},
	}
	for _, tt := range tests {
		if got := hex.EncodeToString(tt.got); got != tt.want {
			t.Errorf("%s: %s, want %s", tt.name, got, tt.want)
		}
	}
}

func TestEncodeParamChunkToGolden(t *testing.T) {
	var buf [MaxFrameSize]byte
	n := EncodeParamChunkTo(&buf, SyncByte, AddrRemoteControl, AddrTransmitter, 7, 1, []byte{1, 2, 3, 4})
	if got := hex.EncodeToString(buf[:n]); got != "c80a2beaee0701010203045a" {
		t.Errorf("chunk %s", got)
	}
	n = EncodeParamChunkTo(&buf, SyncByte, AddrRemoteControl, AddrTransmitter, 7, 0, nil)
	if got := hex.EncodeToString(buf[:n]); got != "c8062beaee0700a6" {
		t.Errorf("empty chunk %s", got)
	}
	// The sync byte is the caller's: a module answering over the link uses 0xC8,
	// a handset-side tool may use 0xEA.
	n = EncodeParamChunkTo(&buf, 0xEA, AddrRemoteControl, AddrTransmitter, 7, 0, nil)
	if n != 8 || buf[0] != 0xEA || CRC8(buf[2:n-1]) != buf[n-1] {
		t.Errorf("sync %#x len %d", buf[0], n)
	}
}

func TestEncodeParamChunkToRefusesMoreThanOneFrameCarries(t *testing.T) {
	var buf [MaxFrameSize]byte
	if n := EncodeParamChunkTo(&buf, SyncByte, AddrRemoteControl, AddrTransmitter, 1, 0, make([]byte, ParamChunkMax+1)); n != 0 {
		t.Errorf("%d bytes written for %d data bytes", n, ParamChunkMax+1)
	}
	if n := EncodeParamChunkTo(&buf, SyncByte, AddrRemoteControl, AddrTransmitter, 1, 0, make([]byte, ParamChunkMax)); n != MaxFrameSize {
		t.Errorf("a full chunk is %d bytes, want %d", n, MaxFrameSize)
	}
}

// The builders are the inverse of ParseParamEntry.
func TestParamEntryBuildersRoundTrip(t *testing.T) {
	t.Run("command", func(t *testing.T) {
		e, err := ParseParamEntry(9, AppendParamCommand(nil, 3, "Update Mode", CommandStepAskConfirm, 200, "Enter update mode?"))
		if err != nil {
			t.Fatal(err)
		}
		if e.Index != 9 || e.Parent != 3 || e.Type != ParamCommand || e.Name != "Update Mode" || e.Hidden {
			t.Fatalf("entry %+v", e)
		}
		c, err := e.Command()
		if err != nil || c.Step != CommandStepAskConfirm || c.Timeout != 200 || c.Info != "Enter update mode?" {
			t.Fatalf("command %+v, %v", c, err)
		}
	})
	t.Run("command without status text", func(t *testing.T) {
		e, err := ParseParamEntry(1, AppendParamCommand(nil, 0, "Go", CommandStepIdle, 0, ""))
		if err != nil {
			t.Fatal(err)
		}
		if c, err := e.Command(); err != nil || c.Step != CommandStepIdle || c.Info != "" {
			t.Fatalf("command %+v, %v", c, err)
		}
	})
	t.Run("folder", func(t *testing.T) {
		e, err := ParseParamEntry(3, AppendParamFolder(nil, 0, "Settings", []uint8{4, 5, 9}))
		if err != nil {
			t.Fatal(err)
		}
		if e.Type != ParamFolder || e.Name != "Settings" || !bytes.Equal(e.Value, []byte{4, 5, 9, 0xFF}) {
			t.Fatalf("entry %+v", e)
		}
	})
	t.Run("empty folder", func(t *testing.T) {
		e, err := ParseParamEntry(3, AppendParamFolder(nil, 0, "Empty", nil))
		if err != nil || e.Type != ParamFolder || !bytes.Equal(e.Value, []byte{0xFF}) {
			t.Fatalf("entry %+v, %v", e, err)
		}
	})
	t.Run("info", func(t *testing.T) {
		e, err := ParseParamEntry(6, AppendParamInfo(nil, 2, "Version", "3.5.6"))
		if err != nil {
			t.Fatal(err)
		}
		if e.Type != ParamInfo || e.Parent != 2 || e.Name != "Version" || !bytes.Equal(e.Value, []byte("3.5.6\x00")) {
			t.Fatalf("entry %+v", e)
		}
	})
}

func TestBuildersAppendToWhatTheCallerHas(t *testing.T) {
	got := AppendParamInfo([]byte{0xAA}, 0, "V", "1")
	if want := []byte{0xAA, 0, byte(ParamInfo), 'V', 0, '1', 0}; !bytes.Equal(got, want) {
		t.Fatalf("%x, want %x", got, want)
	}
}

// chunkRoundTrip splits data the way a module does, sends every chunk through
// the wire (encode, Parser, DecodeParamChunk) and joins them with the
// ParamAssembler a handset uses.
func chunkRoundTrip(t *testing.T, field uint8, data []byte) []byte {
	t.Helper()
	total := (len(data) + ParamChunkMax - 1) / ParamChunkMax
	if total == 0 {
		total = 1
	}
	var (
		p   Parser
		a   ParamAssembler
		buf [MaxFrameSize]byte
	)
	a.Reset(field)
	for k := 0; k < total; k++ {
		end := min((k+1)*ParamChunkMax, len(data))
		n := EncodeParamChunkTo(&buf, SyncByte, AddrRemoteControl, AddrTransmitter, field, uint8(total-k-1), data[k*ParamChunkMax:end])
		if n == 0 {
			t.Fatalf("chunk %d not encoded", k)
		}
		consumed, ok := p.Feed(buf[:n])
		if !ok || consumed != n {
			t.Fatalf("chunk %d: parser consumed %d of %d, ok %v", k, consumed, n, ok)
		}
		f := p.Frame()
		c, err := DecodeParamChunk(&f)
		if err != nil {
			t.Fatalf("chunk %d: %v", k, err)
		}
		if c.Dest != AddrRemoteControl || c.Origin != AddrTransmitter || c.Index != field || int(c.ChunksRemaining) != total-k-1 {
			t.Fatalf("chunk %d decoded as %+v", k, c)
		}
		done, ok := a.Add(c)
		if !ok || done != (k == total-1) {
			t.Fatalf("chunk %d: done %v ok %v", k, done, ok)
		}
		if a.NextChunk() != uint8(k+1) {
			t.Fatalf("after chunk %d the assembler wants chunk %d", k, a.NextChunk())
		}
	}
	return a.Data()
}

func TestEntrySplitAcrossChunksRoundTrips(t *testing.T) {
	// Lengths around the chunk boundary: 1 chunk, exactly full, one byte over,
	// three chunks.
	for _, infoLen := range []int{3, ParamChunkMax - 10, ParamChunkMax - 9, ParamChunkMax - 8, 2*ParamChunkMax - 9, 2*ParamChunkMax + 20} {
		info := strings.Repeat("x", infoLen)
		data := AppendParamCommand(nil, 19, "Long Confirm", CommandStepAskConfirm, 200, info)
		got := chunkRoundTrip(t, 20, data)
		if !bytes.Equal(got, data) {
			t.Fatalf("info %d: assembled %d bytes, want %d", infoLen, len(got), len(data))
		}
		e, err := ParseParamEntry(20, got)
		if err != nil {
			t.Fatal(err)
		}
		c, err := e.Command()
		if err != nil || c.Info != info || c.Step != CommandStepAskConfirm {
			t.Fatalf("info %d: command %v, %v", infoLen, len(c.Info), err)
		}
	}
	// A longer status text: the entry needs a second chunk.
	data := AppendParamCommand(nil, 19, "Enable WiFi", CommandStepAskConfirm, 200, "Enter WiFi Update? This text is long enough to need a second chunk!")
	if len(data) <= ParamChunkMax {
		t.Fatalf("entry fits one chunk (%d)", len(data))
	}
	if got := chunkRoundTrip(t, 20, data); !bytes.Equal(got, data) {
		t.Fatal("two-chunk entry changed on the wire")
	}
}

func TestParamBuildersDoNotAllocateWithRoomInTheBuffer(t *testing.T) {
	buf := make([]byte, 0, 128)
	var frame [MaxFrameSize]byte
	children := []uint8{4, 5}
	data := []byte{1, 2, 3}
	allocs := testing.AllocsPerRun(100, func() {
		_ = AppendParamCommand(buf[:0], 3, "Bind", CommandStepIdle, 200, "status")
		_ = AppendParamFolder(buf[:0], 0, "Settings", children)
		_ = AppendParamInfo(buf[:0], 0, "Version", "3.5.6")
		_ = EncodeParamChunkTo(&frame, SyncByte, AddrRemoteControl, AddrTransmitter, 7, 0, data)
	})
	if allocs != 0 {
		t.Fatalf("%v allocations", allocs)
	}
}

func BenchmarkAppendParamCommand(b *testing.B) {
	buf := make([]byte, 0, 128)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = AppendParamCommand(buf[:0], 3, "Update Mode", CommandStepAskConfirm, 200, "Enter update mode?")
	}
}

func BenchmarkEncodeParamChunkTo(b *testing.B) {
	var frame [MaxFrameSize]byte
	data := make([]byte, ParamChunkMax)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = EncodeParamChunkTo(&frame, SyncByte, AddrRemoteControl, AddrTransmitter, 7, 0, data)
	}
}
