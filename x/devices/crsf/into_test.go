package crsf

import "testing"

func TestDecodeIntoMatchesDecodeWithoutAllocating(t *testing.T) {
	var ch Channels
	for i := range ch.Ch {
		ch.Ch[i] = uint16(172 + i*97)
	}
	chFrame := EncodeChannels(&ch)
	ls := &LinkStatistics{UplinkRSSI1: -130, UplinkRSSI2: -90, UplinkQuality: 99, UplinkSNR: -3, UplinkPower: 4, DownlinkRSSI: -70, DownlinkQuality: 97, DownlinkSNR: 8}
	lsFrame := EncodeLinkStats(ls)
	rx := &LinkStatsRX{RSSIDB: -140, RSSIPercent: 40, LinkQuality: 90, SNR: -5, RFPower: 3}
	rxFrame := EncodeLinkStatsRX(rx)

	var gotCh Channels
	var gotLS LinkStatistics
	var gotRX LinkStatsRX
	if err := DecodeChannelsInto(chFrame, &gotCh); err != nil || gotCh != ch {
		t.Fatalf("DecodeChannelsInto: %v %v", gotCh, err)
	}
	if err := UnmarshalChannelsInto(chFrame.Payload, &gotCh); err != nil || gotCh != ch {
		t.Fatalf("UnmarshalChannelsInto: %v %v", gotCh, err)
	}
	if err := DecodeLinkStatsInto(lsFrame, &gotLS); err != nil || gotLS != *ls {
		t.Fatalf("DecodeLinkStatsInto: %+v %v", gotLS, err)
	}
	if err := DecodeLinkStatsRXInto(rxFrame, &gotRX); err != nil || gotRX != *rx {
		t.Fatalf("DecodeLinkStatsRXInto: %+v %v", gotRX, err)
	}

	if a := testing.AllocsPerRun(100, func() {
		_ = DecodeChannelsInto(chFrame, &gotCh)
		_ = DecodeLinkStatsInto(lsFrame, &gotLS)
		_ = DecodeLinkStatsRXInto(rxFrame, &gotRX)
	}); a != 0 {
		t.Errorf("%v allocs, want 0", a)
	}

	if err := DecodeChannelsInto(lsFrame, &gotCh); err != ErrTypeMismatch {
		t.Errorf("channels from link stats frame: %v", err)
	}
	if err := DecodeChannelsInto(&Frame{Type: TypeChannelsPacked, Payload: make([]byte, 21)}, &gotCh); err != ErrFrameTooShort {
		t.Errorf("short channels: %v", err)
	}
	if err := DecodeLinkStatsInto(chFrame, &gotLS); err != ErrTypeMismatch {
		t.Errorf("link stats from channels frame: %v", err)
	}
	if err := DecodeLinkStatsRXInto(lsFrame, &gotRX); err != ErrTypeMismatch {
		t.Errorf("0x1C decoder on a 0x14 frame: %v", err)
	}
	if err := DecodeLinkStatsRXInto(&Frame{Type: TypeLinkStatsRX, Payload: make([]byte, 4)}, &gotRX); err != ErrFrameTooShort {
		t.Errorf("short 0x1C: %v", err)
	}
}

func TestSensorDecodeIntoMatchesDecodeWithoutAllocating(t *testing.T) {
	bat := &Battery{Voltage: 11.1, Current: 2.5, CapacityUsed: 1234, Remaining: 80}
	gps := &GPS{Latitude: 54.6872, Longitude: 25.2797, Speed: 62.5, Heading: 90, Altitude: 100, Satellites: 9}
	att := &Attitude{Pitch: 0.1, Roll: -0.2, Yaw: 0.3}
	bf, gf, af := EncodeBattery(bat), EncodeGPS(gps), EncodeAttitude(att)

	var b Battery
	var g GPS
	var a Attitude
	if err := DecodeBatteryInto(bf, &b); err != nil || b != *mustBattery(t, bf) {
		t.Fatalf("battery %+v %v", b, err)
	}
	if err := DecodeGPSInto(gf, &g); err != nil || g != *mustGPS(t, gf) || g.Speed != 62.5 {
		t.Fatalf("gps %+v %v", g, err)
	}
	if err := DecodeAttitudeInto(af, &a); err != nil || a != *mustAttitude(t, af) {
		t.Fatalf("attitude %+v %v", a, err)
	}
	if n := testing.AllocsPerRun(100, func() {
		_ = DecodeBatteryInto(bf, &b)
		_ = DecodeGPSInto(gf, &g)
		_ = DecodeAttitudeInto(af, &a)
	}); n != 0 {
		t.Errorf("%v allocs, want 0", n)
	}
	if err := DecodeBatteryInto(gf, &b); err != ErrTypeMismatch {
		t.Errorf("battery from gps frame: %v", err)
	}
	if err := DecodeGPSInto(&Frame{Type: TypeGPS, Payload: make([]byte, 14)}, &g); err != ErrFrameTooShort {
		t.Errorf("short gps: %v", err)
	}
	if err := DecodeAttitudeInto(&Frame{Type: TypeAttitude, Payload: make([]byte, 5)}, &a); err != ErrFrameTooShort {
		t.Errorf("short attitude: %v", err)
	}
}

func mustBattery(t *testing.T, f *Frame) *Battery {
	b, err := DecodeBattery(f)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func mustGPS(t *testing.T, f *Frame) *GPS {
	g, err := DecodeGPS(f)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func mustAttitude(t *testing.T, f *Frame) *Attitude {
	a, err := DecodeAttitude(f)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func TestDecodeTimingCorrectionIntoMatchesDecodeWithoutAllocating(t *testing.T) {
	tc := &TimingCorrection{Dest: AddrRemoteControl, Origin: AddrTransmitter, UpdateInterval100ns: 40000, Offset100ns: -200}
	f := EncodeTimingCorrection(tc)
	var got TimingCorrection
	if err := DecodeTimingCorrectionInto(f, &got); err != nil || got != *tc {
		t.Fatalf("got %+v %v", got, err)
	}
	if n := testing.AllocsPerRun(100, func() { _ = DecodeTimingCorrectionInto(f, &got) }); n != 0 {
		t.Errorf("%v allocs, want 0", n)
	}
	if err := DecodeTimingCorrectionInto(&Frame{Type: TypeGPS}, &got); err != ErrTypeMismatch {
		t.Errorf("wrong type: %v", err)
	}
	if err := DecodeTimingCorrectionInto(&Frame{Type: TypeTimingCorrect, Payload: make([]byte, 10)}, &got); err != ErrFrameTooShort {
		t.Errorf("short: %v", err)
	}
	if err := DecodeTimingCorrectionInto(&Frame{Type: TypeTimingCorrect, Payload: make([]byte, 11)}, &got); err != ErrTypeMismatch {
		t.Errorf("wrong sub-command: %v", err)
	}
}

// ExpressLRS packs the firmware version as 0x00MMmmpp (VersionStrToU32).
func TestDeviceInfoSoftwareVersion(t *testing.T) {
	di := DeviceInfo{SoftwareVersion: 3<<16 | 5<<8 | 6}
	if a, b, c := di.SoftwareVersionParts(); a != 3 || b != 5 || c != 6 {
		t.Errorf("parts %d.%d.%d, want 3.5.6", a, b, c)
	}
	if s := di.SoftwareVersionString(); s != "3.5.6" {
		t.Errorf("string %q", s)
	}
	di.SoftwareVersion = 12<<16 | 0<<8 | 255
	if s := di.SoftwareVersionString(); s != "12.0.255" {
		t.Errorf("string %q, want 12.0.255", s)
	}
}
