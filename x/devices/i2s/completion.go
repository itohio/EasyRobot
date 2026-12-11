package i2s

import "github.com/itohio/EasyRobot/x/devices/dma"

// DMA channels the audio path is built for: TX ping-pong on 0 and 1, RX on 2 and 3. They are constants on the audio path (no field, no load),
// so New takes the two pairs the program claimed from the DMA device and refuses any others.
const (
	i2sTXChan = 0
	i2sRXChan = 2

	i2sRXMask  = 3 << i2sRXChan              // the receive channels' bits of the controller's per-channel words (dma.Pending)
	i2sDMAMask = 3<<i2sTXChan | 3<<i2sRXChan // all four
)

// completionHandler is the handler the port registers with the DMA device for each of its receive channels, in interrupt mode (SetPolled
// false): the device calls it with the channel whose block is complete, after acknowledging it, and it passes that channel's bit to serve,
// which is the re-arm of the block's channels (service, on the active port). A channel that is not one of the port's receive channels
// is ignored: the device calls a handler only for the channel it was registered on, so this is a guard, not a path.
func completionHandler(serve func(bits uint32)) dma.Handler {
	return func(c dma.Channel) {
		if bits := uint32(1) << c.Num() & i2sRXMask; c.Valid() && bits != 0 {
			serve(bits)
		}
	}
}
