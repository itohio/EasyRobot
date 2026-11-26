package demo

// Scene 3, Picture (ux/PANEL-DEMO.md): one 400×300 1-bit photograph, bled to
// every edge, with no title band and no footer. The left half is Floyd–
// Steinberg dithered and the right half Atkinson, with a hairline at x 200 and
// 5 px labels in the bottom corners; all of it is baked into pictureBits by
// internal/genpicture, so the scene computes nothing.
//
// The photograph is Apollo 8's Earthrise (NASA AS08-14-2383, Bill Anders,
// 24 December 1968), public domain as a work of NASA; see the README.
//
// The source photograph is not in the tree (311 KB): it lives in the evidence
// folder, SHA-256 24fd2a4f833534ca6741ed96d03b028ac1d8fda2cd129ded4d208535f541d4da.
//go:generate go run ./internal/genpicture -src $EARTHRISE_JPG -out picture_data.go

// pictureRow copies row y of the bitmap into dst.
func pictureRow(y int, dst []byte) { copy(dst, pictureBits[y*RowBytes:(y+1)*RowBytes]) }
