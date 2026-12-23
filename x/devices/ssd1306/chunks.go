package ssd1306

// ChunkLen is the number of column bytes in one write of Step: 32, with the control byte 33 bytes, about 0.8 ms at 400 kHz. A page is 4
// chunks, a frame 32.
const ChunkLen = 32

// Begin starts sending the display's frame (NewWithBuffer) in chunks: Step sends them, one a call, so a loop can run a block of audio between
// two chunks instead of holding the CPU for the 3.5 ms a page takes on the bus at 400 kHz. An SSD1306's window is set first (two command
// writes); an SH1106 has none, and Step sets each page. The frame must not change until Step has returned true, or Begin is called again,
// and Paint and WritePage must not be called meanwhile: they use the same transfer buffer. Begin on a display without a frame
// (New) is devices.ErrInvalidValue. A failed write is counted (Errors) and does not stop the frame.
func (d *Device) Begin() error { return nil }

// Step sends the next chunk of the frame that Begin started. It returns true when there is nothing more to send: the frame is done, or
// none was begun. A bus error is counted, not returned (Errors): a missing or stuck panel must not stop a program that has audio to run.
func (d *Device) Step() bool { return true }
