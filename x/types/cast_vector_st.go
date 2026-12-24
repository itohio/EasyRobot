package types

import (
	st "github.com/itohio/EasyRobot/x/types/st"
)

// CastVecClampedStrided re-exports the single-threaded implementation of the clamped
// vector/matrix conversion.
func CastVecClampedStrided[T, U Number](dst []T, src []U, n int, strideDst, strideSrc int) {
	st.CastVecClampedStrided(dst, src, n, strideDst, strideSrc)
}

func CastMatClampedStrided[T, U Number](dst []T, src []U, rows, cols int, ldDst, ldSrc int) {
	st.CastMatClampedStrided(dst, src, rows, cols, ldDst, ldSrc)
}
