//go:build ((sam && xiao) || xiao_rp2040) && !planar && !dh

package main

import (
	"github.com/itohio/EasyRobot/drivers/manipulator/arm"
	types "github.com/itohio/EasyRobot/types/control"
)

// Raw mode - no kinematics, direct joint angle control

func handleKinematicsConfig(a *arm.Arm, config *types.ManipulatorConfig) {
	// Raw mode: ignore joints config, only use motors
	// No kinematics initialization needed
	a.Kinematics = nil
}

func getIntentPathImpl() string {
	return "easyrobot.manipulator.raw"
}
