// Package crsf encodes and decodes Crossfire (CRSF) frames, the serial
// protocol of TBS Crossfire and ExpressLRS radio links.
//
// Frames are [sync][length][type][payload][CRC-8]. The sync byte is a device
// address: 0xC8 on a receiver link, 0xEE from a handset to a TX module, 0xEA
// from a TX module to a handset. Frame.Marshal and the Encode functions that
// return a *Frame always write 0xC8, which is what an RC channels frame on a
// receiver link carries. A frame sent under another sync byte, such as a
// parameter or command frame to a TX module, is written with the *To encoders
// (EncodeFrameTo for any type, or the typed ones such as EncodeBindTo and
// EncodeParamChunkTo), which take the sync byte as an argument and a
// caller-owned buffer.
package crsf
