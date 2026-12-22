// Package stream is the device side of a camera detection stream: what
// produces detections (Detector) and what sends them (Writer), so a UnitV
// example can swap its model without touching the camera loop, the wire
// format or the page.
//
// A Writer sends each camera frame as a frame v1 image
// (x/devices/camera/frame), then the frame's detection record, then log
// lines that state what the record holds, so a person reading the serial
// port sees what the page draws. SendRecord sends a frame's detection
// record alone, for a program that streams detections and no image. The bytes on the wire are fixed by
// frame's specification; only the log lines' prefix, set by the caller,
// differs between programs.
package stream
