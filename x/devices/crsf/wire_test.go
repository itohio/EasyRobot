package crsf

import (
	"encoding/hex"
	"testing"
)

// frameFromHex splits a hex dump of a whole frame into type and payload after
// checking its length byte and CRC; it does not use Parser.
func frameFromHex(t *testing.T, s string) *Frame {
	t.Helper()
	raw, err := hex.DecodeString(s)
	if err != nil || len(raw) < MinFrameSize || int(raw[1])+2 != len(raw) || CRC8(raw[2:len(raw)-1]) != raw[len(raw)-1] {
		t.Fatalf("bad test frame %s", s)
	}
	return &Frame{Type: Type(raw[2]), Payload: raw[3 : len(raw)-1]}
}

// Golden vectors come from ExpressLRS (src/python/crsf.py send(), with the
// sync byte 0xEE a handset uses towards a TX module) and from the CRC-8/DVB-S2
// catalogue check value; none of them is computed with the code under test.

func TestCRC8ExternalVectors(t *testing.T) {
	tests := []struct {
		name string
		data string
		want byte
	}{
		{"CRC-8/DVB-S2 check value", "123456789", 0xBC},
		// ExpressLRS bootloader.py calc_crc8: BIND_SEQ and INIT_SEQ.
		{"bootloader bind", "\x32bd", 0x23},
		{"bootloader init", "\x32bl", 0x0A},
	}
	for _, tt := range tests {
		if got := CRC8([]byte(tt.data)); got != tt.want {
			t.Errorf("%s: CRC8 = %#02x, want %#02x", tt.name, got, tt.want)
		}
	}
}

func TestGoldenEncodedFrames(t *testing.T) {
	ch := &Channels{Ch: [NumChannels]uint16{992, 992, 172, 992, 172, 992, 992, 992, 992, 992, 992, 992, 992, 992, 992, 992}}
	tests := []struct {
		name string
		enc  func(b *[MaxFrameSize]byte) int
		want string
	}{
		{"rc", func(b *[MaxFrameSize]byte) int { return EncodeChannelsTo(b, byte(AddrTransmitter), ch) },
			"ee1816e0031f2bc0c70af0810f7ce0031ff8c0073ef0810f7c45"},
		{"ping", func(b *[MaxFrameSize]byte) int {
			return EncodeFrameTo(b, byte(AddrTransmitter), TypePingDevices, []byte{byte(AddrTransmitter), byte(AddrRemoteControl)})
		}, "ee0428eeea97"},
		{"bind", func(b *[MaxFrameSize]byte) int {
			return EncodeBindTo(b, byte(AddrTransmitter), AddrTransmitter, AddrRemoteControl)
		},
			"ee0632eeea10018e"},
		{"param read", func(b *[MaxFrameSize]byte) int {
			return EncodeParamReadTo(b, byte(AddrTransmitter), AddrTransmitter, AddrRemoteControl, 5, 0)
		}, "ee062ceeea0500aa"},
		{"param write click", func(b *[MaxFrameSize]byte) int {
			return EncodeParamWriteByteTo(b, byte(AddrTransmitter), AddrTransmitter, AddrRemoteControl, 5, CommandStepClick)
		}, "ee062deeea0501c9"},
	}
	for _, tt := range tests {
		var b [MaxFrameSize]byte
		n := tt.enc(&b)
		if got := hex.EncodeToString(b[:n]); got != tt.want {
			t.Errorf("%s:\n got  %s\n want %s", tt.name, got, tt.want)
		}
	}
}

// ELRS CRSFHandset.cpp:177,190-191: rate = htobe32(interval_us*10), offset =
// htobe32(...), "in 10ths of us".
func TestTimingCorrectionBigEndianTenthsOfMicrosecond(t *testing.T) {
	const wire = "ee0d3aeaee1000009c400000007810" // rate 40000, offset 120
	got, err := DecodeTimingCorrection(frameFromHex(t, wire))
	if err != nil {
		t.Fatal(err)
	}
	if got.UpdateInterval100ns != 40000 || got.Offset100ns != 120 {
		t.Fatalf("interval=%d offset=%d, want 40000 and 120 (0.1 us units)", got.UpdateInterval100ns, got.Offset100ns)
	}
	if got.Dest != AddrRemoteControl || got.Origin != AddrTransmitter {
		t.Fatalf("dest=%#02x origin=%#02x", byte(got.Dest), byte(got.Origin))
	}

	enc := EncodeTimingCorrection(&TimingCorrection{Dest: AddrRemoteControl, Origin: AddrTransmitter, UpdateInterval100ns: 40000, Offset100ns: -200})
	if h := hex.EncodeToString(enc.Payload); h != "eaee1000009c40ffffff38" {
		t.Fatalf("payload %s, want eaee1000009c40ffffff38", h)
	}
}

func TestParamTypeValues(t *testing.T) {
	// crsf_protocol.h:130-146 (crsf_value_type_e).
	tests := []struct {
		name string
		got  ParamType
		want ParamType
	}{
		{"UINT8", ParamUint8, 0}, {"INT8", ParamInt8, 1}, {"UINT16", ParamUint16, 2}, {"INT16", ParamInt16, 3},
		{"UINT32", ParamUint32, 4}, {"INT32", ParamInt32, 5}, {"UINT64", ParamUint64, 6}, {"INT64", ParamInt64, 7},
		{"FLOAT", ParamFloat, 8}, {"TEXT_SELECTION", ParamTextSelect, 9}, {"STRING", ParamString, 10},
		{"FOLDER", ParamFolder, 11}, {"INFO", ParamInfo, 12}, {"COMMAND", ParamCommand, 13},
		{"VTX", ParamVTX, 15}, {"OUT_OF_RANGE", ParamOutOfRange, 127},
	}
	for _, tt := range tests {
		if tt.got != tt.want {
			t.Errorf("%s = %d, want %d", tt.name, tt.got, tt.want)
		}
	}
	if ParamHiddenFlag != 0x80 {
		t.Errorf("ParamHiddenFlag = %#02x, want 0x80", ParamHiddenFlag)
	}
}

func TestCommandStepValues(t *testing.T) {
	// ExpressLRS commandStep_e.
	want := []uint8{0, 1, 2, 3, 4, 5, 6}
	got := []uint8{CommandStepIdle, CommandStepClick, CommandStepExecuting, CommandStepAskConfirm,
		CommandStepConfirmed, CommandStepCancel, CommandStepQuery}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("CommandStep %d = %d", i, got[i])
		}
	}
}

// crsf_protocol.h:97-102: CRSF_COMMAND_SUBCMD_RX = 0x10, SUBCMD_RX_BIND = 0x01;
// TXModuleEndpoint.cpp:53-58 matches payload[0..1] after dest/origin.
func TestBindCommand(t *testing.T) {
	if CmdRX != 0x10 || SubCmdBindRX != 0x01 {
		t.Fatalf("CmdRX=%#02x SubCmdBindRX=%#02x, want 0x10 and 0x01", byte(CmdRX), byte(SubCmdBindRX))
	}
	f := EncodeBind(AddrTransmitter, AddrRemoteControl)
	if f.Type != TypeCommand || hex.EncodeToString(f.Payload) != "eeea1001" {
		t.Fatalf("bind frame type=%#02x payload=%x, want 0x32 eeea1001", byte(f.Type), f.Payload)
	}
}

// Wire frames below are hand built from ELRS CRSFEndpoint.cpp:185-191: after
// dest/origin a 0x2B frame carries [field][chunks remaining] and then data;
// the first chunk's data starts [parent][type|0x80 hidden][name NUL]...
func TestParamEntryWireLayout(t *testing.T) {
	// field 5, last chunk, parent 0, COMMAND|hidden, "Bind", step 0, timeout 200, info "".
	payload := []byte{0xEA, 0xEE, 5, 0, 0, 0x80 | 13, 'B', 'i', 'n', 'd', 0, 0, 200, 0}
	pe, err := DecodeParamEntry(&Frame{Type: TypeParamEntry, Payload: payload})
	if err != nil {
		t.Fatal(err)
	}
	if pe.Index != 5 || pe.ChunksRemaining != 0 || pe.Parent != 0 || pe.Type != ParamCommand || !pe.Hidden || pe.Name != "Bind" {
		t.Fatalf("entry %+v", pe)
	}
	cs, err := pe.Command()
	if err != nil || cs.Step != CommandStepIdle || cs.Timeout != 200 || cs.Info != "" {
		t.Fatalf("command state %+v err %v", cs, err)
	}
	back := EncodeParamEntry(pe)
	if string(back.Payload) != string(payload) {
		t.Fatalf("re-encoded % x, want % x", back.Payload, payload)
	}
}

func TestParamAssemblerJoinsChunks(t *testing.T) {
	data := []byte{0, byte(ParamTextSelect), 'R', 'a', 't', 'e', 0, 1, '5', '0', ';', '1', '5', '0', 0, 0, 0, 0}
	frame := func(remaining uint8, part []byte) *Frame {
		return &Frame{Type: TypeParamEntry, Payload: append([]byte{0xEA, 0xEE, 7, remaining}, part...)}
	}
	var a ParamAssembler
	a.Reset(7)
	for i, part := range [][]byte{data[:6], data[6:12], data[12:]} {
		c, err := DecodeParamChunk(frame(uint8(2-i), part))
		if err != nil {
			t.Fatal(err)
		}
		if a.NextChunk() != uint8(i) {
			t.Fatalf("NextChunk = %d, want %d", a.NextChunk(), i)
		}
		done, ok := a.Add(c)
		if !ok || done != (i == 2) {
			t.Fatalf("chunk %d: done=%v ok=%v", i, done, ok)
		}
	}
	if string(a.Data()) != string(data) {
		t.Fatalf("assembled % x, want % x", a.Data(), data)
	}
	pe, err := ParseParamEntry(a.Index(), a.Data())
	if err != nil || pe.Name != "Rate" || pe.Type != ParamTextSelect || pe.Index != 7 {
		t.Fatalf("entry %+v err %v", pe, err)
	}
	// A chunk of another field is refused and leaves the state alone.
	c, _ := DecodeParamChunk(&Frame{Type: TypeParamEntry, Payload: []byte{0xEA, 0xEE, 9, 0, 1, 2}})
	if _, ok := a.Add(c); ok {
		t.Fatal("foreign chunk accepted")
	}
	// An entry larger than ParamEntryMax is refused.
	a.Reset(7)
	big := ParamChunk{Index: 7, ChunksRemaining: 1, Data: make([]byte, ParamEntryMax+1)}
	if _, ok := a.Add(big); ok {
		t.Fatal("overflowing chunk accepted")
	}
}

// crsf_protocol.h:394-406: RSSI fields are uint8 "dBm * -1"; 130 means -130 dBm.
func TestLinkStatsRSSIWireIsUnsignedNegatedDBm(t *testing.T) {
	f := frameFromHex(t, "c80c1482c86409010703ff62fc75")
	ls, err := DecodeLinkStats(f)
	if err != nil {
		t.Fatal(err)
	}
	if ls.UplinkRSSI1 != -130 || ls.UplinkRSSI2 != -200 || ls.DownlinkRSSI != -255 {
		t.Fatalf("rssi %d %d %d, want -130 -200 -255", ls.UplinkRSSI1, ls.UplinkRSSI2, ls.DownlinkRSSI)
	}
	if ls.UplinkQuality != 100 || ls.UplinkSNR != 9 || ls.UplinkPower != 3 || ls.DownlinkQuality != 98 || ls.DownlinkSNR != -4 {
		t.Fatalf("stats %+v", ls)
	}
	back := EncodeLinkStats(ls)
	if string(back.Payload) != string(f.Payload) {
		t.Fatalf("re-encoded % x, want % x", back.Payload, f.Payload)
	}
	// Out-of-range values saturate instead of wrapping.
	sat := EncodeLinkStats(&LinkStatistics{UplinkRSSI1: -300, UplinkRSSI2: 12})
	if sat.Payload[0] != 255 || sat.Payload[1] != 0 {
		t.Fatalf("saturation % x", sat.Payload[:2])
	}
}

func TestLinkStatsRXTXRSSI(t *testing.T) {
	rx, err := DecodeLinkStatsRX(&Frame{Type: TypeLinkStatsRX, Payload: []byte{140, 50, 90, 3, 2}})
	if err != nil || rx.RSSIDB != -140 {
		t.Fatalf("rx %+v err %v", rx, err)
	}
	tx, err := DecodeLinkStatsTX(&Frame{Type: TypeLinkStatsTX, Payload: []byte{140, 50, 90, 3, 2, 0x01, 0xF4}})
	if err != nil || tx.RSSIDB != -140 || tx.FPS != 500 {
		t.Fatalf("tx %+v err %v", tx, err)
	}
}

// crsf_protocol.h:357: groundspeed is "km/h / 10", i.e. 0.1 km/h units.
func TestGPSSpeedIsTenthsOfKmh(t *testing.T) {
	g, err := DecodeGPS(frameFromHex(t, "c81102075bcd15fa1cf58802712328044c0993"))
	if err != nil {
		t.Fatal(err)
	}
	if g.Speed != 62.5 {
		t.Fatalf("speed %v km/h, want 62.5 (wire 625)", g.Speed)
	}
	if g.Heading != 90 || g.Altitude != 100 || g.Satellites != 9 {
		t.Fatalf("gps %+v", g)
	}
	enc := EncodeGPS(g)
	if enc.Payload[8] != 0x02 || enc.Payload[9] != 0x71 {
		t.Fatalf("speed wire % x, want 02 71", enc.Payload[8:10])
	}
}

// crsf_protocol.h CRSF_to_US / US_to_CRSF: 172..1811 <-> 988..2012 us.
func TestChannelMapMatchesELRS(t *testing.T) {
	if ChannelMin != 172 || ChannelCenter != 992 || ChannelMax != 1811 {
		t.Fatalf("range %d %d %d, want 172 992 1811", ChannelMin, ChannelCenter, ChannelMax)
	}
	tests := []struct{ us, ticks uint16 }{{988, 172}, {1500, 992}, {2012, 1811}, {1000, 191}, {2000, 1792}}
	var ch Channels
	for _, tt := range tests {
		ch.SetMicroseconds(0, tt.us)
		if ch.Ch[0] != tt.ticks {
			t.Errorf("%d us -> %d ticks, want %d", tt.us, ch.Ch[0], tt.ticks)
		}
		if got := ch.Microseconds(0); got != tt.us {
			t.Errorf("%d ticks -> %d us, want %d", tt.ticks, got, tt.us)
		}
	}
}

func TestChannelMapClampsWithoutWrap(t *testing.T) {
	var ch Channels
	for _, tc := range []struct{ us, want uint16 }{{0, 0}, {100, 0}, {3000, 2047}, {65535, 2047}} {
		ch.SetMicroseconds(0, tc.us)
		if ch.Ch[0] != tc.want {
			t.Errorf("SetMicroseconds(%d) = %d ticks, want %d", tc.us, ch.Ch[0], tc.want)
		}
	}
	ch.Ch[0] = 2047
	if got := ch.Microseconds(0); got < 2012 || got > 2200 {
		t.Errorf("2047 ticks = %d us", got)
	}
}

func TestPowerTable(t *testing.T) {
	// crsf_protocol.h:387 lists 0, 10, 25, 100, 500, 1000, 2000 mW for 0..6.
	// 7 and 8 (250 and 50 mW) are later ExpressLRS additions.
	want := map[uint8]uint16{0: 0, 1: 10, 2: 25, 3: 100, 4: 500, 5: 1000, 6: 2000, 7: 250, 8: 50, 9: 0, 255: 0}
	for idx, mw := range want {
		if got := PowerMilliwatts(idx); got != mw {
			t.Errorf("PowerMilliwatts(%d) = %d, want %d", idx, got, mw)
		}
	}
	for mw, idx := range map[uint16]uint8{0: 0, 10: 1, 25: 2, 50: 8, 100: 3, 250: 7, 500: 4, 1000: 5, 2000: 6, 99: 8} {
		if got := PowerIndex(mw); got != idx {
			t.Errorf("PowerIndex(%d) = %d, want %d", mw, got, idx)
		}
	}
}
