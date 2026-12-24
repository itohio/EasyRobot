package types

import "github.com/itohio/EasyRobot/x/types/internal"

// NumberComplex is the complex element constraint (~complex64).
type NumberComplex = internal.NumberComplex

// NumberReal is the constraint for real elements: floats and signed integers.
type NumberReal = internal.NumberReal

// Number types that can be used with generic operations
type Number = internal.Number

// Integer is the constraint for all signed and unsigned integer types.
type Integer = internal.Integer

// Float is the constraint for ~float32 and ~float64.
type Float = internal.Float

// Signed is the constraint for ~int, ~int8, ~int16, ~int32 and ~int64.
type Signed = internal.Signed

// Unsigned is the constraint for ~uint, ~uint8, ~uint16, ~uint32, ~uint64 and ~uintptr.
type Unsigned = internal.Unsigned

// ClampableToInt8 is the set of types that need clamping when converting to int8 (sorted by type size).
type ClampableToInt8 = internal.ClampableToInt8

// ClampableToInt16 is the set of types that need clamping when converting to int16 (sorted by type size).
type ClampableToInt16 = internal.ClampableToInt16

// ClampableToInt32 is the set of types that need clamping when converting to int32 (sorted by type size).
type ClampableToInt32 = internal.ClampableToInt32

// ClampableToInt64 is the set of types that need clamping when converting to int64 (sorted by type size).
type ClampableToInt64 = internal.ClampableToInt64

// ClampableToInt is the set of types that need clamping when converting to int. It is platform dependent: float types
// on 64-bit platforms, plus int64 on 32-bit platforms.
type ClampableToInt = internal.ClampableToInt
