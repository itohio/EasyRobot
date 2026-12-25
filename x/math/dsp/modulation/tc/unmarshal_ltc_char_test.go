package tc

import (
	"fmt"
	"testing"
)

// ltcFrame is a valid frame for 12:34:56:07 with the drop-frame and color-frame flags and user bits A1 B2 C3.
func ltcFrame(t *testing.T) []byte {
	t.Helper()
	frame, err := MarshalLTC(&SMPTETimeCode{
		Hours: 12, Minutes: 34, Seconds: 56, Frames: 7, FrameRate: FrameRate30,
		DropFrame: true, ColorFrame: true, UserBits: [3]byte{0xA1, 0xB2, 0xC3},
	})
	if err != nil {
		t.Fatal(err)
	}
	return frame
}

func flipBit(frame []byte, bit int) []byte {
	out := append([]byte(nil), frame...)
	out[bit/8] ^= 1 << (bit % 8)
	return out
}

// withDigit returns frame with the 4-bit field at bit set to v (any nibble, valid BCD or not).
func withDigit(frame []byte, bit int, v byte) []byte {
	out := append([]byte(nil), frame...)
	for i := 0; i < 4; i++ {
		setBit(out, bit+i, v&(1<<i) != 0)
	}
	return out
}

func unmarshalText(data []byte) string {
	got, err := UnmarshalLTC(data)
	if err != nil {
		return "error: " + err.Error()
	}
	return fmt.Sprintf("%+v", *got)
}

// TestUnmarshalLTCCharacterisation pins what UnmarshalLTC makes of a frame: the fields it reads (and the bits it
// ignores), which check fires first, and the text of each error.
func TestUnmarshalLTCCharacterisation(t *testing.T) {
	frame := ltcFrame(t)
	const valid = "{Hours:12 Minutes:34 Seconds:56 Frames:7 FrameRate:0 DropFrame:true ColorFrame:true UserBits:[161 178 195]}"
	if got := unmarshalText(frame); got != valid {
		t.Fatalf("valid frame: %s, want %s", got, valid)
	}
	// bit 14, 23, 32 and 79 are not part of any field
	for _, bit := range []int{14, 23, 32, 79} {
		if got := unmarshalText(flipBit(frame, bit)); got != valid {
			t.Errorf("bit %d changed the result: %s", bit, got)
		}
	}
	if got := unmarshalText(append(append([]byte(nil), frame...), 0xFF, 0xFF)); got != valid {
		t.Errorf("trailing bytes changed the result: %s", got)
	}
	// each flag and user bit
	for _, c := range []struct {
		bit  int
		want string
	}{
		{4, "{Hours:12 Minutes:34 Seconds:56 Frames:7 FrameRate:0 DropFrame:false ColorFrame:true UserBits:[161 178 195]}"},
		{5, "{Hours:12 Minutes:34 Seconds:56 Frames:7 FrameRate:0 DropFrame:true ColorFrame:false UserBits:[161 178 195]}"},
		{35, "{Hours:12 Minutes:34 Seconds:56 Frames:7 FrameRate:0 DropFrame:true ColorFrame:true UserBits:[160 178 195]}"},
		{58, "{Hours:12 Minutes:34 Seconds:56 Frames:7 FrameRate:0 DropFrame:true ColorFrame:true UserBits:[161 178 67]}"},
	} {
		if got := unmarshalText(flipBit(frame, c.bit)); got != c.want {
			t.Errorf("bit %d: %s, want %s", c.bit, got, c.want)
		}
	}

	for _, c := range []struct {
		name string
		data []byte
		want string
	}{
		{"short", frame[:9], "error: LTC frame must be at least 10 bytes (80 bits)"},
		{"empty", nil, "error: LTC frame must be at least 10 bytes (80 bits)"},
		{"frame units", withDigit(frame, 0, 0xA), "error: invalid frame units BCD: invalid BCD value: 0xA"},
		{"frame tens", withDigit(frame, 6, 0xB), "error: invalid frame tens BCD: invalid BCD value: 0xB"},
		{"second units", withDigit(frame, 10, 0xC), "error: invalid second units BCD: invalid BCD value: 0xC"},
		{"second tens", withDigit(frame, 15, 0xD), "error: invalid second tens BCD: invalid BCD value: 0xD"},
		{"minute units", withDigit(frame, 19, 0xE), "error: invalid minute units BCD: invalid BCD value: 0xE"},
		{"minute tens", withDigit(frame, 24, 0xF), "error: invalid minute tens BCD: invalid BCD value: 0xF"},
		{"hour units", withDigit(frame, 28, 0xA), "error: invalid hour units BCD: invalid BCD value: 0xA"},
		{"first bad digit wins", withDigit(withDigit(frame, 28, 0xA), 10, 0xC), "error: invalid second units BCD: invalid BCD value: 0xC"},
		{"sync word", flipBit(frame, 59), "error: invalid sync word: got 0x3FFC, expected 0x3FFD"},
		{"sync before range", flipBit(withDigit(frame, 28, 5), 62), "error: invalid sync word: got 0x3FF5, expected 0x3FFD"},
		{"hour 25", withDigit(flipBit(flipBit(frame, 33), 34), 28, 5), "error: hours out of range: 25 (must be 0-23)"},
		{"minute 60", withDigit(withDigit(frame, 24, 6), 19, 0), "error: minutes out of range: 60 (must be 0-59)"},
		{"second 60", withDigit(withDigit(frame, 15, 6), 10, 0), "error: seconds out of range: 60 (must be 0-59)"},
		{"frame 31", withDigit(withDigit(frame, 6, 3), 0, 1), "error: frames out of range: 31 (must be 0-30)"},
		{"frame 30 is accepted", withDigit(withDigit(frame, 6, 3), 0, 0), "{Hours:12 Minutes:34 Seconds:56 Frames:30 FrameRate:0 DropFrame:true ColorFrame:true UserBits:[161 178 195]}"},
		{"hour 23, minute 59, second 59", withDigit(withDigit(withDigit(withDigit(withDigit(flipBit(flipBit(frame, 33), 34), 28, 3), 24, 5), 19, 9), 15, 5), 10, 9), "{Hours:23 Minutes:59 Seconds:59 Frames:7 FrameRate:0 DropFrame:true ColorFrame:true UserBits:[161 178 195]}"},
	} {
		if got := unmarshalText(c.data); got != c.want {
			t.Errorf("%s: %s\n   want %s", c.name, got, c.want)
		}
	}
}
