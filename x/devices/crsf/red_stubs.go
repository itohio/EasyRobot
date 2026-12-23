package crsf

// Red-commit stubs: signatures only, replaced by the implementations that
// follow. Nothing here is correct yet.

func UnmarshalChannelsInto(payload []byte, ch *Channels) error { return ErrTypeMismatch }
func DecodeChannelsInto(f *Frame, ch *Channels) error          { return ErrTypeMismatch }
func DecodeLinkStatsInto(f *Frame, ls *LinkStatistics) error   { return ErrTypeMismatch }
func DecodeLinkStatsRXInto(f *Frame, ls *LinkStatsRX) error    { return ErrTypeMismatch }
