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
