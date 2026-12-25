package crsf

import (
	"encoding/binary"
	"math"
)

// rssiFromWire converts a link statistics RSSI byte ("dBm * -1", uint8 in
// crsf_protocol.h) to dBm. 130 is -130 dBm; an int8 would wrap at 128.
func rssiFromWire(b byte) int16 { return -int16(b) }

// rssiToWire is the inverse of rssiFromWire; values above 0 dBm encode as 0
// and values below -255 dBm saturate at 255.
func rssiToWire(dBm int16) byte {
	switch {
	case dBm >= 0:
		return 0
	case dBm < -255:
		return 255
	}
	return byte(-dBm)
}

// LinkStatistics represents uplink/downlink RF quality (Type 0x14).
type LinkStatistics struct {
	UplinkRSSI1     int16 // dBm; the wire byte is dBm * -1 (uint8)
	UplinkRSSI2     int16 // dBm
	UplinkQuality   uint8 // 0..100 %
	UplinkSNR       int8  // dB
	ActiveAntenna   uint8
	RFProfile       uint8
	UplinkPower     uint8 // enum index (see RFPowerDBm, RFPowerMilliwatts)
	DownlinkRSSI    int16 // dBm
	DownlinkQuality uint8 // 0..100 %
	DownlinkSNR     int8  // dB
}

// RFPowerDBm converts the UplinkPower enum to dBm.
var RFPowerDBm = [...]int{0, 10, 14, 20, 27, 30, 33, 24, 17}

// RFPowerMilliwatts converts the UplinkPower enum to mW. Indexes 0..6 are
// listed in crsf_protocol.h (0, 10, 25, 100, 500, 1000, 2000 mW); 7 and 8
// (250 and 50 mW) are later ExpressLRS additions [not in the pinned source
// tree, matches RFPowerDBm].
var RFPowerMilliwatts = [...]uint16{0, 10, 25, 100, 500, 1000, 2000, 250, 50}

// PowerMilliwatts returns the mW of an UplinkPower index, 0 when unknown.
func PowerMilliwatts(idx uint8) uint16 {
	if int(idx) >= len(RFPowerMilliwatts) {
		return 0
	}
	return RFPowerMilliwatts[idx]
}

// PowerIndex returns the UplinkPower index of the largest power not above mw.
func PowerIndex(mw uint16) uint8 {
	best := uint8(0)
	for i, v := range RFPowerMilliwatts {
		if v <= mw && v >= RFPowerMilliwatts[best] {
			best = uint8(i)
		}
	}
	return best
}

// DecodeLinkStats parses a link statistics frame (type 0x14, at least 10 payload bytes) into a new LinkStatistics. It
// returns ErrTypeMismatch or ErrFrameTooShort.
func DecodeLinkStats(f *Frame) (*LinkStatistics, error) {
	ls := &LinkStatistics{}
	if err := DecodeLinkStatsInto(f, ls); err != nil {
		return nil, err
	}
	return ls, nil
}

// DecodeLinkStatsInto is DecodeLinkStats into a caller-owned value, without
// allocating.
func DecodeLinkStatsInto(f *Frame, ls *LinkStatistics) error {
	if f.Type != TypeLinkStats {
		return ErrTypeMismatch
	}
	if len(f.Payload) < 10 {
		return ErrFrameTooShort
	}
	p := f.Payload
	*ls = LinkStatistics{
		UplinkRSSI1:     rssiFromWire(p[0]),
		UplinkRSSI2:     rssiFromWire(p[1]),
		UplinkQuality:   p[2],
		UplinkSNR:       int8(p[3]),
		ActiveAntenna:   p[4],
		RFProfile:       p[5],
		UplinkPower:     p[6],
		DownlinkRSSI:    rssiFromWire(p[7]),
		DownlinkQuality: p[8],
		DownlinkSNR:     int8(p[9]),
	}
	return nil
}

// EncodeLinkStats builds a link statistics frame (type 0x14, 10 payload bytes) from ls. The RSSI fields are written as
// dBm * -1 bytes, saturating at 0 and 255.
func EncodeLinkStats(ls *LinkStatistics) *Frame {
	p := []byte{
		rssiToWire(ls.UplinkRSSI1),
		rssiToWire(ls.UplinkRSSI2),
		ls.UplinkQuality,
		byte(ls.UplinkSNR),
		ls.ActiveAntenna,
		ls.RFProfile,
		ls.UplinkPower,
		rssiToWire(ls.DownlinkRSSI),
		ls.DownlinkQuality,
		byte(ls.DownlinkSNR),
	}
	return &Frame{Type: TypeLinkStats, Payload: p}
}

// LinkStatsRX provides per-antenna receiver statistics (Type 0x1C).
type LinkStatsRX struct {
	RSSIDB      int16
	RSSIPercent uint8
	LinkQuality uint8
	SNR         int8
	RFPower     uint8
}

// DecodeLinkStatsRX parses a receiver link statistics frame (type 0x1C, at least 5 payload bytes) into a new
// LinkStatsRX. It returns ErrTypeMismatch or ErrFrameTooShort.
func DecodeLinkStatsRX(f *Frame) (*LinkStatsRX, error) {
	ls := &LinkStatsRX{}
	if err := DecodeLinkStatsRXInto(f, ls); err != nil {
		return nil, err
	}
	return ls, nil
}

// DecodeLinkStatsRXInto is DecodeLinkStatsRX into a caller-owned value,
// without allocating.
func DecodeLinkStatsRXInto(f *Frame, ls *LinkStatsRX) error {
	if f.Type != TypeLinkStatsRX {
		return ErrTypeMismatch
	}
	if len(f.Payload) < 5 {
		return ErrFrameTooShort
	}
	p := f.Payload
	*ls = LinkStatsRX{
		RSSIDB:      rssiFromWire(p[0]),
		RSSIPercent: p[1],
		LinkQuality: p[2],
		SNR:         int8(p[3]),
		RFPower:     p[4],
	}
	return nil
}

// EncodeLinkStatsRX builds a receiver link statistics frame (type 0x1C, 5 payload bytes) from ls. RSSIDB is written as
// a dBm * -1 byte, saturating at 0 and 255.
func EncodeLinkStatsRX(ls *LinkStatsRX) *Frame {
	p := []byte{
		rssiToWire(ls.RSSIDB),
		ls.RSSIPercent,
		ls.LinkQuality,
		byte(ls.SNR),
		ls.RFPower,
	}
	return &Frame{Type: TypeLinkStatsRX, Payload: p}
}

// LinkStatsTX provides transmitter-side statistics (Type 0x1D).
type LinkStatsTX struct {
	RSSIDB      int16
	RSSIPercent uint8
	LinkQuality uint8
	SNR         int8
	RFPower     uint8
	FPS         uint16
}

// DecodeLinkStatsTX parses a transmitter link statistics frame (type 0x1D, at least 7 payload bytes) into a new
// LinkStatsTX; FPS is big-endian. It returns ErrTypeMismatch or ErrFrameTooShort.
func DecodeLinkStatsTX(f *Frame) (*LinkStatsTX, error) {
	if f.Type != TypeLinkStatsTX {
		return nil, ErrTypeMismatch
	}
	if len(f.Payload) < 7 {
		return nil, ErrFrameTooShort
	}
	p := f.Payload
	return &LinkStatsTX{
		RSSIDB:      rssiFromWire(p[0]),
		RSSIPercent: p[1],
		LinkQuality: p[2],
		SNR:         int8(p[3]),
		RFPower:     p[4],
		FPS:         binary.BigEndian.Uint16(p[5:7]),
	}, nil
}

// EncodeLinkStatsTX builds a transmitter link statistics frame (type 0x1D, 7 payload bytes) from ls; FPS is written
// big-endian and RSSIDB as a dBm * -1 byte.
func EncodeLinkStatsTX(ls *LinkStatsTX) *Frame {
	p := make([]byte, 7)
	p[0] = rssiToWire(ls.RSSIDB)
	p[1] = ls.RSSIPercent
	p[2] = ls.LinkQuality
	p[3] = byte(ls.SNR)
	p[4] = ls.RFPower
	binary.BigEndian.PutUint16(p[5:7], ls.FPS)
	return &Frame{Type: TypeLinkStatsTX, Payload: p}
}

// Battery represents battery sensor telemetry (Type 0x08).
type Battery struct {
	Voltage      float32 // Volts
	Current      float32 // Amps
	CapacityUsed uint32  // mAh
	Remaining    uint8   // percent
}

// DecodeBattery parses a battery sensor frame (type 0x08, at least 8 payload bytes) into a new Battery: voltage and
// current in units of 0.1 V and 0.1 A, capacity as 24 bits in mAh, then the remaining percent. It returns
// ErrTypeMismatch or ErrFrameTooShort.
func DecodeBattery(f *Frame) (*Battery, error) {
	b := &Battery{}
	if err := DecodeBatteryInto(f, b); err != nil {
		return nil, err
	}
	return b, nil
}

// DecodeBatteryInto is DecodeBattery into a caller-owned value, without
// allocating.
func DecodeBatteryInto(f *Frame, b *Battery) error {
	if f.Type != TypeBattery {
		return ErrTypeMismatch
	}
	if len(f.Payload) < 8 {
		return ErrFrameTooShort
	}
	p := f.Payload
	*b = Battery{
		Voltage:      float32(binary.BigEndian.Uint16(p[0:2])) / 10.0,
		Current:      float32(binary.BigEndian.Uint16(p[2:4])) / 10.0,
		CapacityUsed: uint32(p[4])<<16 | uint32(p[5])<<8 | uint32(p[6]),
		Remaining:    p[7],
	}
	return nil
}

// EncodeBattery builds a battery sensor frame (type 0x08, 8 payload bytes) from b. Voltage and current are truncated to
// 0.1 V and 0.1 A units and CapacityUsed to its low 24 bits.
func EncodeBattery(b *Battery) *Frame {
	p := make([]byte, 8)
	binary.BigEndian.PutUint16(p[0:2], uint16(b.Voltage*10))
	binary.BigEndian.PutUint16(p[2:4], uint16(b.Current*10))
	p[4] = byte(b.CapacityUsed >> 16)
	p[5] = byte(b.CapacityUsed >> 8)
	p[6] = byte(b.CapacityUsed)
	p[7] = b.Remaining
	return &Frame{Type: TypeBattery, Payload: p}
}

// GPS represents GPS position telemetry (Type 0x02).
type GPS struct {
	Latitude   float64 // degrees
	Longitude  float64 // degrees
	Speed      float32 // km/h
	Heading    float32 // degrees
	Altitude   float32 // meters (MSL)
	Satellites uint8
}

// DecodeGPS parses a GPS frame (type 0x02, at least 15 payload bytes) into a new GPS: latitude and longitude in 1e-7
// degrees, speed in 0.1 km/h, heading in 0.01 degrees, altitude with a 1000 m offset, then the satellite count. It
// returns ErrTypeMismatch or ErrFrameTooShort.
func DecodeGPS(f *Frame) (*GPS, error) {
	g := &GPS{}
	if err := DecodeGPSInto(f, g); err != nil {
		return nil, err
	}
	return g, nil
}

// DecodeGPSInto is DecodeGPS into a caller-owned value, without allocating.
func DecodeGPSInto(f *Frame, g *GPS) error {
	if f.Type != TypeGPS {
		return ErrTypeMismatch
	}
	if len(f.Payload) < 15 {
		return ErrFrameTooShort
	}
	p := f.Payload
	*g = GPS{
		Latitude:   float64(int32(binary.BigEndian.Uint32(p[0:4]))) / 1e7,
		Longitude:  float64(int32(binary.BigEndian.Uint32(p[4:8]))) / 1e7,
		Speed:      float32(binary.BigEndian.Uint16(p[8:10])) / 10.0, // groundspeed: km/h / 10
		Heading:    float32(binary.BigEndian.Uint16(p[10:12])) / 100.0,
		Altitude:   float32(binary.BigEndian.Uint16(p[12:14])) - 1000.0,
		Satellites: p[14],
	}
	return nil
}

// speedToWire encodes km/h as the 0.1 km/h unit of crsf_sensor_gps_t.groundspeed,
// rounded and clamped to the uint16 range.
func speedToWire(kmh float32) uint16 {
	v := kmh*10 + 0.5
	switch {
	case v < 0:
		return 0
	case v > 65535:
		return 65535
	}
	return uint16(v)
}

// EncodeGPS builds a GPS frame (type 0x02, 15 payload bytes) from g. Speed is rounded to 0.1 km/h and clamped to the
// 16-bit range; latitude, longitude, heading and altitude are truncated to their wire units.
func EncodeGPS(g *GPS) *Frame {
	p := make([]byte, 15)
	binary.BigEndian.PutUint32(p[0:4], uint32(int32(g.Latitude*1e7)))
	binary.BigEndian.PutUint32(p[4:8], uint32(int32(g.Longitude*1e7)))
	binary.BigEndian.PutUint16(p[8:10], speedToWire(g.Speed))
	binary.BigEndian.PutUint16(p[10:12], uint16(g.Heading*100))
	binary.BigEndian.PutUint16(p[12:14], uint16(g.Altitude+1000))
	p[14] = g.Satellites
	return &Frame{Type: TypeGPS, Payload: p}
}

// Attitude represents craft orientation (Type 0x1E).
type Attitude struct {
	Pitch float32 // radians
	Roll  float32 // radians
	Yaw   float32 // radians
}

// DecodeAttitude parses an attitude frame (type 0x1E, at least 6 payload bytes) into a new Attitude; each angle is a
// big-endian int16 in units of 100 µrad. It returns ErrTypeMismatch or ErrFrameTooShort.
func DecodeAttitude(f *Frame) (*Attitude, error) {
	a := &Attitude{}
	if err := DecodeAttitudeInto(f, a); err != nil {
		return nil, err
	}
	return a, nil
}

// DecodeAttitudeInto is DecodeAttitude into a caller-owned value, without
// allocating.
func DecodeAttitudeInto(f *Frame, a *Attitude) error {
	if f.Type != TypeAttitude {
		return ErrTypeMismatch
	}
	if len(f.Payload) < 6 {
		return ErrFrameTooShort
	}
	p := f.Payload
	const lsb = 1e-4 // 100 µrad
	*a = Attitude{
		Pitch: float32(int16(binary.BigEndian.Uint16(p[0:2]))) * lsb,
		Roll:  float32(int16(binary.BigEndian.Uint16(p[2:4]))) * lsb,
		Yaw:   float32(int16(binary.BigEndian.Uint16(p[4:6]))) * lsb,
	}
	return nil
}

// EncodeAttitude builds an attitude frame (type 0x1E, 6 payload bytes) from a; each angle in radians is truncated to an
// int16 in units of 100 µrad, so values beyond about ±3.2767 rad are not clamped.
func EncodeAttitude(a *Attitude) *Frame {
	p := make([]byte, 6)
	const scale = 1e4
	binary.BigEndian.PutUint16(p[0:2], uint16(int16(a.Pitch*scale)))
	binary.BigEndian.PutUint16(p[2:4], uint16(int16(a.Roll*scale)))
	binary.BigEndian.PutUint16(p[4:6], uint16(int16(a.Yaw*scale)))
	return &Frame{Type: TypeAttitude, Payload: p}
}

// BaroAltitude represents barometric altitude + vario (Type 0x09).
type BaroAltitude struct {
	Altitude      float32 // meters relative to start
	VerticalSpeed float32 // m/s
}

// DecodeBaroAltitude parses a barometric altitude frame (type 0x09, at least 3 payload bytes) into a new BaroAltitude.
// Altitude is packed in decimetres with a 10000 dm offset, or in metres when the top bit is set; the vertical speed
// byte is a logarithmic scale and 0 is 0 m/s. It returns ErrTypeMismatch or ErrFrameTooShort.
func DecodeBaroAltitude(f *Frame) (*BaroAltitude, error) {
	if f.Type != TypeBaroAltitude {
		return nil, ErrTypeMismatch
	}
	if len(f.Payload) < 3 {
		return nil, ErrFrameTooShort
	}
	p := f.Payload
	packed := binary.BigEndian.Uint16(p[0:2])
	vPacked := int8(p[2])

	var altDm int32
	if packed&0x8000 != 0 {
		altDm = int32(packed&0x7FFF) * 10
	} else {
		altDm = int32(packed) - 10000
	}

	const kl = 100.0
	const kr = 0.026

	var vSpeed float32
	if vPacked != 0 {
		sign := float32(1)
		abs := float32(vPacked)
		if vPacked < 0 {
			sign = -1
			abs = -abs
		}
		vSpeed = sign * float32(math.Exp(float64(abs*kr))-1) * kl / 100.0
	}

	return &BaroAltitude{
		Altitude:      float32(altDm) / 10.0,
		VerticalSpeed: vSpeed,
	}, nil
}

// EncodeBaroAltitude builds a barometric altitude frame (type 0x09, 3 payload bytes) from ba: altitude below -1000 m
// encodes as the lowest value (0), and altitude from 2276.8 m up is encoded in whole metres with the top bit set; the
// vertical speed is encoded on the logarithmic scale of DecodeBaroAltitude.
func EncodeBaroAltitude(ba *BaroAltitude) *Frame {
	p := make([]byte, 3)

	altDm := int32(ba.Altitude * 10)
	var packed uint16
	switch {
	case altDm < -10000:
		packed = 0
	case altDm < 0x8000-10000:
		packed = uint16(altDm + 10000)
	default:
		packed = uint16((altDm+5)/10) | 0x8000
	}
	binary.BigEndian.PutUint16(p[0:2], packed)

	const kl = 100.0
	const kr = 0.026
	vCmS := ba.VerticalSpeed * 100
	var vPacked int8
	if vCmS != 0 {
		sign := float64(1)
		abs := float64(vCmS)
		if vCmS < 0 {
			sign = -1
			abs = -abs
		}
		vPacked = int8(sign * math.Log(abs/kl+1) / kr)
	}
	p[2] = byte(vPacked)

	return &Frame{Type: TypeBaroAltitude, Payload: p}
}

// FlightMode represents the current flight mode string (Type 0x21).
type FlightMode struct {
	Mode string
}

// DecodeFlightMode parses a flight mode frame (type 0x21): the payload is the mode text, with one trailing NUL removed.
// It returns ErrTypeMismatch for another frame type.
func DecodeFlightMode(f *Frame) (*FlightMode, error) {
	if f.Type != TypeFlightMode {
		return nil, ErrTypeMismatch
	}
	s := string(f.Payload)
	if n := len(s); n > 0 && s[n-1] == 0 {
		s = s[:n-1]
	}
	return &FlightMode{Mode: s}, nil
}

// EncodeFlightMode builds a flight mode frame (type 0x21) whose payload is fm.Mode followed by a NUL byte.
func EncodeFlightMode(fm *FlightMode) *Frame {
	p := make([]byte, len(fm.Mode)+1)
	copy(p, fm.Mode)
	return &Frame{Type: TypeFlightMode, Payload: p}
}

// Heartbeat represents a heartbeat frame (Type 0x0B).
type Heartbeat struct {
	Origin Address
}

// DecodeHeartbeat parses a heartbeat frame (type 0x0B, at least 2 payload bytes) into a new Heartbeat. The origin is a
// big-endian 16-bit value on the wire, converted to the 8-bit Address, so only its low byte is kept. It returns
// ErrTypeMismatch or ErrFrameTooShort.
func DecodeHeartbeat(f *Frame) (*Heartbeat, error) {
	if f.Type != TypeHeartbeat {
		return nil, ErrTypeMismatch
	}
	if len(f.Payload) < 2 {
		return nil, ErrFrameTooShort
	}
	return &Heartbeat{Origin: Address(binary.BigEndian.Uint16(f.Payload[0:2]))}, nil
}

// EncodeHeartbeat builds a heartbeat frame (type 0x0B, 2 payload bytes) from hb; the origin is written as a big-endian
// 16-bit value whose high byte is always 0, since Address is one byte.
func EncodeHeartbeat(hb *Heartbeat) *Frame {
	p := make([]byte, 2)
	binary.BigEndian.PutUint16(p, uint16(hb.Origin))
	return &Frame{Type: TypeHeartbeat, Payload: p}
}
