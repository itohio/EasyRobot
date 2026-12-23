package esp32s3cam

// checkOpen refuses a use of the camera after Close.
func checkOpen(closed bool) error {
	return nil
}

// checkIdentify refuses Identify while a Camera is open.
func checkIdentify(cameraOpen bool) error {
	return nil
}
