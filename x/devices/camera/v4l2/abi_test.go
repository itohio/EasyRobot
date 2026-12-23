//go:build linux

package v4l2

import (
	"runtime"
	"testing"
	"unsafe"
)

// The kernel ABI on 64-bit Linux (arm64 and amd64): struct sizes, the offsets this
// package reads and writes, and the ioctl numbers they produce. The literals are
// the layout of linux/videodev2.h; a mismatch means the Go struct is wrong, not
// the test.
func TestABI(t *testing.T) {
	if unsafe.Sizeof(uintptr(0)) != 8 {
		t.Skipf("the V4L2 reader supports 64-bit only (GOARCH=%s)", runtime.GOARCH)
	}
	sizes := []struct {
		name string
		got  uintptr
		want uintptr
	}{
		{"v4l2_capability", unsafe.Sizeof(capability{}), 104},
		{"v4l2_fmtdesc", unsafe.Sizeof(fmtDesc{}), 64},
		{"v4l2_pix_format", unsafe.Sizeof(pixFormat{}), 48},
		{"v4l2_format", unsafe.Sizeof(format{}), 208},
		{"v4l2_requestbuffers", unsafe.Sizeof(requestBuffers{}), 20},
		{"v4l2_buffer", unsafe.Sizeof(buffer{}), 88},
		{"v4l2_captureparm", unsafe.Sizeof(captureParm{}), 40},
		{"v4l2_streamparm", unsafe.Sizeof(streamParm{}), 204},
		{"v4l2_frmsizeenum", unsafe.Sizeof(frmSizeEnum{}), 44},
		{"v4l2_frmivalenum", unsafe.Sizeof(frmIvalEnum{}), 52},
		{"timeval", unsafe.Sizeof(timeval{}), 16},
		{"v4l2_timecode", unsafe.Sizeof(timecode{}), 16},
	}
	for _, c := range sizes {
		if c.got != c.want {
			t.Errorf("sizeof %s = %d, want %d", c.name, c.got, c.want)
		}
	}
	var f format
	var b buffer
	var sp streamParm
	offsets := []struct {
		name string
		got  uintptr
		want uintptr
	}{
		{"v4l2_format.fmt", unsafe.Offsetof(f.Pix), 8},
		{"v4l2_buffer.timestamp", unsafe.Offsetof(b.Timestamp), 24},
		{"v4l2_buffer.timecode", unsafe.Offsetof(b.Timecode), 40},
		{"v4l2_buffer.sequence", unsafe.Offsetof(b.Sequence), 56},
		{"v4l2_buffer.memory", unsafe.Offsetof(b.Memory), 60},
		{"v4l2_buffer.m", unsafe.Offsetof(b.M), 64},
		{"v4l2_buffer.length", unsafe.Offsetof(b.Length), 72},
		{"v4l2_buffer.reserved2", unsafe.Offsetof(b.Reserved2), 76},
		{"v4l2_buffer.request_fd", unsafe.Offsetof(b.RequestFD), 80},
		{"v4l2_streamparm.parm", unsafe.Offsetof(sp.Capture), 4},
	}
	for _, c := range offsets {
		if c.got != c.want {
			t.Errorf("offsetof %s = %d, want %d", c.name, c.got, c.want)
		}
	}
	ioctls := []struct {
		name string
		got  uintptr
		want uintptr
	}{
		{"VIDIOC_QUERYCAP", vidiocQuerycap, 0x80685600},
		{"VIDIOC_ENUM_FMT", vidiocEnumFmt, 0xC0405602},
		{"VIDIOC_S_FMT", vidiocSFmt, 0xC0D05605},
		{"VIDIOC_REQBUFS", vidiocReqbufs, 0xC0145608},
		{"VIDIOC_QUERYBUF", vidiocQuerybuf, 0xC0585609},
		{"VIDIOC_QBUF", vidiocQbuf, 0xC058560F},
		{"VIDIOC_DQBUF", vidiocDqbuf, 0xC0585611},
		{"VIDIOC_STREAMON", vidiocStreamon, 0x40045612},
		{"VIDIOC_STREAMOFF", vidiocStreamoff, 0x40045613},
		{"VIDIOC_S_PARM", vidiocSParm, 0xC0CC5616},
		{"VIDIOC_ENUM_FRAMESIZES", vidiocEnumFramesizes, 0xC02C564A},
		{"VIDIOC_ENUM_FRAMEINTERVALS", vidiocEnumFrameintervs, 0xC034564B},
	}
	for _, c := range ioctls {
		if c.got != c.want {
			t.Errorf("%s = %#x, want %#x", c.name, c.got, c.want)
		}
	}
	if pixMJPEG != 0x47504A4D || pixJPEG != 0x4745504A {
		t.Errorf("fourcc MJPG %#x JPEG %#x", pixMJPEG, pixJPEG)
	}
}
