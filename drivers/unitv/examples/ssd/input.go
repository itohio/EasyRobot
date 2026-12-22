package main

import "errors"

// Stub: the camera input is written after its tests (red first).

var errNotImplemented = errors.New("ssd: camera input not implemented")

const (
	inputSide     = 256
	inputChannels = 3
	padPixel      = 128
)

var errFrame = errors.New("ssd: the camera frame does not fit the detector input")

func prepPlanar(dst []int8, src []byte, rows int) error { return errNotImplemented }
