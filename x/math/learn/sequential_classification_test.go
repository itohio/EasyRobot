package learn

import (
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/nn"
	"github.com/itohio/EasyRobot/x/math/nn/layers"
	"github.com/itohio/EasyRobot/x/math/nn/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/stretchr/testify/assert"
)

// Weights start from a fixed seed, so every run trains the same network and the tests are deterministic (they used to
// draw the initial weights from an unseeded source and failed in about 1% of the runs). The seeds were picked from 1000
// seeds measured per test (arm64 and amd64 agree on the outcome of every one of them) as ones that learn with a wide
// margin over what the tests assert. Pass rate over seeds 0..999 with the earlier, looser thresholds (the loss falls, ReLU at
// the end at most 10% up, accuracy of at least 50%); the bounds the tests have now are further down:
//
//	activation at the end:    Sigmoid 1000/1000, ReLU 989/1000, Tanh 994/1000
//	activation in the middle: Sigmoid 1000/1000, ReLU 1000/1000, Tanh 1000/1000
//
// The seeds that fail are not a training defect: a Tanh network that starts within noise of the best loss this model can
// reach (0.087) cannot get lower, and a ReLU output that goes dead has zero gradient from then on (the loss stays 0.25).
// The backward pass is checked against finite differences in TestSequential_TanhGradientMatchesFiniteDifference.
//
// seed chosen / loss: initial -> final / accuracy:
//
//	at the end:    Sigmoid 0  0.208 -> 0.022 4/4;  ReLU 4  1.275 -> 0.0045 4/4;  Tanh 1  1.458 -> 0.094 4/4
//	in the middle: Sigmoid 0  3.029 -> 0.056 4/4;  ReLU 0  3.026 -> 0.0053 4/4;  Tanh 0  1.221 -> 0.0061 4/4

// TestSequential_Classification_ActivationAtEnd tests classification with activation at the end
// Uses different activation functions: Sigmoid, ReLU, Tanh
func TestSequential_Classification_ActivationAtEnd_Sigmoid(t *testing.T) {
	testActivationAtEnd(t, layers.NewSigmoid("sigmoid"), "Sigmoid", 0)
}

func TestSequential_Classification_ActivationAtEnd_ReLU(t *testing.T) {
	testActivationAtEnd(t, layers.NewReLU("relu"), "ReLU", 4)
}

func TestSequential_Classification_ActivationAtEnd_Tanh(t *testing.T) {
	testActivationAtEnd(t, layers.NewTanh("tanh"), "Tanh", 1)
}

// testActivationAtEnd is a helper function that tests classification with activation at the end
func testActivationAtEnd(t *testing.T, activationLayer types.Layer, activationName string, seed int64) {
	defer deadline(t)()
	rng := rand.New(rand.NewSource(seed))

	// Create a simple binary classification problem: learn y = x > 0.5
	// Input: [0.0, 0.5, 1.0, -0.5]
	// Target: [0.0, 0.0, 1.0, 0.0] (1 if x > 0.5, else 0)

	// Create two dense layers: 1 -> 2 -> 1
	dense1, err := layers.NewDense(1, 2, layers.WithCanLearn(true), layers.WithRNG(rng))
	if err != nil {
		t.Fatalf("Failed to create first dense layer: %v", err)
	}

	dense2, err := layers.NewDense(2, 1, layers.WithCanLearn(true), layers.WithRNG(rng))
	if err != nil {
		t.Fatalf("Failed to create second dense layer: %v", err)
	}

	// Build model: Dense1 -> Dense2 -> Activation
	model, err := nn.NewSequentialModelBuilder(tensor.NewShape(1)).
		AddLayer(dense1).
		AddLayer(dense2).
		AddLayer(activationLayer).
		Build()
	if err != nil {
		t.Fatalf("Failed to build model: %v", err)
	}

	// Initialize the model
	if err := model.Init(tensor.NewShape(1)); err != nil {
		t.Fatalf("Failed to initialize model: %v", err)
	}

	// Create training data: simple threshold classification
	inputs := []tensor.Tensor{
		tensor.FromFloat32(tensor.NewShape(1), []float32{0.0}),
		tensor.FromFloat32(tensor.NewShape(1), []float32{0.5}),
		tensor.FromFloat32(tensor.NewShape(1), []float32{1.0}),
		tensor.FromFloat32(tensor.NewShape(1), []float32{-0.5}),
	}
	targets := []tensor.Tensor{
		tensor.FromFloat32(tensor.NewShape(1), []float32{0.0}), // 0.0 <= 0.5
		tensor.FromFloat32(tensor.NewShape(1), []float32{0.0}), // 0.5 <= 0.5
		tensor.FromFloat32(tensor.NewShape(1), []float32{1.0}), // 1.0 > 0.5
		tensor.FromFloat32(tensor.NewShape(1), []float32{0.0}), // -0.5 <= 0.5
	}

	// Create loss and optimizer
	lossFn := nn.NewMSE()
	optimizer := NewSGD(0.1)

	// Track initial loss
	initialLoss := 0.0
	for i := range inputs {
		output, err := model.Forward(inputs[i])
		if err != nil {
			t.Fatalf("Forward pass failed: %v", err)
		}
		loss, err := lossFn.Compute(output, targets[i])
		if err != nil {
			t.Fatalf("Loss computation failed: %v", err)
		}
		initialLoss += float64(loss)
	}
	initialLoss /= float64(len(inputs))
	t.Logf("[%s] Initial average loss: %.6f", activationName, initialLoss)

	// Train for multiple epochs
	epochs := 200
	for epoch := 0; epoch < epochs; epoch++ {
		totalLoss := 0.0
		for i := range inputs {
			loss, err := TrainStep(model, optimizer, lossFn, inputs[i], targets[i])
			if err != nil {
				t.Fatalf("TrainStep failed at epoch %d, sample %d: %v", epoch, i, err)
			}
			totalLoss += loss
		}

		avgLoss := totalLoss / float64(len(inputs))
		if (epoch+1)%50 == 0 {
			t.Logf("[%s] Epoch %d: Average loss = %.6f", activationName, epoch+1, avgLoss)
		}

		// Check if converged
		if avgLoss < 0.01 {
			t.Logf("[%s] Converged at epoch %d with loss %.6f", activationName, epoch+1, avgLoss)
			break
		}
	}

	// Check final loss
	finalLoss := 0.0
	for i := range inputs {
		output, err := model.Forward(inputs[i])
		if err != nil {
			t.Fatalf("Forward pass failed: %v", err)
		}
		loss, err := lossFn.Compute(output, targets[i])
		if err != nil {
			t.Fatalf("Loss computation failed: %v", err)
		}
		finalLoss += float64(loss)
	}
	finalLoss /= float64(len(inputs))
	t.Logf("[%s] Final average loss: %.6f", activationName, finalLoss)

	assertLossFell(t, activationName, initialLoss, finalLoss)

	// Test predictions
	correct := 0
	for i := range inputs {
		output, err := model.Forward(inputs[i])
		if err != nil {
			t.Fatalf("Forward pass failed: %v", err)
		}
		predicted := output.At(0)
		expected := targets[i].At(0)

		// For classification, we consider prediction correct if it's on the right side of 0.5
		predictedClass := 0.0
		if predicted > 0.5 {
			predictedClass = 1.0
		}
		expectedClass := expected

		if predictedClass == expectedClass {
			correct++
		}
		t.Logf("[%s] Input: %.1f -> Predicted: %.6f (class: %.0f), Expected: %.0f",
			activationName, inputs[i].At(0), predicted, predictedClass, expectedClass)
	}

	accuracy := float64(correct) / float64(len(inputs))
	t.Logf("[%s] Accuracy: %d/%d = %.2f%%", activationName, correct, len(inputs), accuracy*100)

	assertBeatsMajorityClass(t, activationName, accuracy)
}

// TestSequential_Classification_ActivationBetween tests classification with activation between layers
func TestSequential_Classification_ActivationBetween_Sigmoid(t *testing.T) {
	testActivationBetween(t, layers.NewSigmoid("sigmoid"), "Sigmoid", 0)
}

func TestSequential_Classification_ActivationBetween_ReLU(t *testing.T) {
	testActivationBetween(t, layers.NewReLU("relu"), "ReLU", 0)
}

func TestSequential_Classification_ActivationBetween_Tanh(t *testing.T) {
	testActivationBetween(t, layers.NewTanh("tanh"), "Tanh", 0)
}

// testActivationBetween is a helper function that tests classification with activation between layers
func testActivationBetween(t *testing.T, activationLayer types.Layer, activationName string, seed int64) {
	defer deadline(t)()
	rng := rand.New(rand.NewSource(seed))

	// Create a simple binary classification problem: learn y = x > 0.5
	// Input: [0.0, 0.5, 1.0, -0.5]
	// Target: [0.0, 0.0, 1.0, 0.0] (1 if x > 0.5, else 0)

	// Create two dense layers: 1 -> 2 -> 1
	dense1, err := layers.NewDense(1, 2, layers.WithCanLearn(true), layers.WithRNG(rng))
	if err != nil {
		t.Fatalf("Failed to create first dense layer: %v", err)
	}

	dense2, err := layers.NewDense(2, 1, layers.WithCanLearn(true), layers.WithRNG(rng))
	if err != nil {
		t.Fatalf("Failed to create second dense layer: %v", err)
	}

	// Build model: Dense1 -> Activation -> Dense2
	model, err := nn.NewSequentialModelBuilder(tensor.NewShape(1)).
		AddLayer(dense1).
		AddLayer(activationLayer).
		AddLayer(dense2).
		Build()
	if err != nil {
		t.Fatalf("Failed to build model: %v", err)
	}

	// Initialize the model
	if err := model.Init(tensor.NewShape(1)); err != nil {
		t.Fatalf("Failed to initialize model: %v", err)
	}

	// Create training data: simple threshold classification
	inputs := []tensor.Tensor{
		tensor.FromFloat32(tensor.NewShape(1), []float32{0.0}),
		tensor.FromFloat32(tensor.NewShape(1), []float32{0.5}),
		tensor.FromFloat32(tensor.NewShape(1), []float32{1.0}),
		tensor.FromFloat32(tensor.NewShape(1), []float32{-0.5}),
	}
	targets := []tensor.Tensor{
		tensor.FromFloat32(tensor.NewShape(1), []float32{0.0}), // 0.0 <= 0.5
		tensor.FromFloat32(tensor.NewShape(1), []float32{0.0}), // 0.5 <= 0.5
		tensor.FromFloat32(tensor.NewShape(1), []float32{1.0}), // 1.0 > 0.5
		tensor.FromFloat32(tensor.NewShape(1), []float32{0.0}), // -0.5 <= 0.5
	}

	// Create loss and optimizer
	lossFn := nn.NewMSE()
	optimizer := NewSGD(0.1)

	// Track initial loss
	initialLoss := 0.0
	for i := range inputs {
		output, err := model.Forward(inputs[i])
		if err != nil {
			t.Fatalf("Forward pass failed: %v", err)
		}
		loss, err := lossFn.Compute(output, targets[i])
		if err != nil {
			t.Fatalf("Loss computation failed: %v", err)
		}
		initialLoss += float64(loss)
	}
	initialLoss /= float64(len(inputs))
	t.Logf("[%s] Initial average loss: %.6f", activationName, initialLoss)

	// Train for multiple epochs
	epochs := 200
	for epoch := 0; epoch < epochs; epoch++ {
		totalLoss := 0.0
		for i := range inputs {
			loss, err := TrainStep(model, optimizer, lossFn, inputs[i], targets[i])
			if err != nil {
				t.Fatalf("TrainStep failed at epoch %d, sample %d: %v", epoch, i, err)
			}
			totalLoss += loss
		}

		avgLoss := totalLoss / float64(len(inputs))
		if (epoch+1)%50 == 0 {
			t.Logf("[%s] Epoch %d: Average loss = %.6f", activationName, epoch+1, avgLoss)
		}

		// Check if converged
		if avgLoss < 0.01 {
			t.Logf("[%s] Converged at epoch %d with loss %.6f", activationName, epoch+1, avgLoss)
			break
		}
	}

	// Check final loss
	finalLoss := 0.0
	for i := range inputs {
		output, err := model.Forward(inputs[i])
		if err != nil {
			t.Fatalf("Forward pass failed: %v", err)
		}
		loss, err := lossFn.Compute(output, targets[i])
		if err != nil {
			t.Fatalf("Loss computation failed: %v", err)
		}
		finalLoss += float64(loss)
	}
	finalLoss /= float64(len(inputs))
	t.Logf("[%s] Final average loss: %.6f", activationName, finalLoss)

	assertLossFell(t, activationName, initialLoss, finalLoss)

	// Test predictions
	correct := 0
	for i := range inputs {
		output, err := model.Forward(inputs[i])
		if err != nil {
			t.Fatalf("Forward pass failed: %v", err)
		}
		predicted := output.At(0)
		expected := targets[i].At(0)

		// For classification, we consider prediction correct if it's on the right side of 0.5
		predictedClass := 0.0
		if predicted > 0.5 {
			predictedClass = 1.0
		}
		expectedClass := expected

		if predictedClass == expectedClass {
			correct++
		}
		t.Logf("[%s] Input: %.1f -> Predicted: %.6f (class: %.0f), Expected: %.0f",
			activationName, inputs[i].At(0), predicted, predictedClass, expectedClass)
	}

	accuracy := float64(correct) / float64(len(inputs))
	t.Logf("[%s] Accuracy: %d/%d = %.2f%%", activationName, correct, len(inputs), accuracy*100)

	assertBeatsMajorityClass(t, activationName, accuracy)
}

// The tests train on four points of which three have target 0, so a network that outputs 0 for every input (an output
// ReLU that has died, or any constant) is right on 3 of 4 and a threshold of 50% accuracy cannot tell it from a network
// that learned. What the tests require instead is that the network learns:
//   - the accuracy beats that constant predictor (majorityAccuracy), which with four points means all four right;
//   - the average loss falls to at most half of its initial value (maxLossRatio). A network that does not train, or is
//     dead, ends where it started (ratio 1.00).
//
// The bounds are from the 1000 seeds measured for the seeds above, counting the seeds that reach an accuracy above 0.75 and a
// loss ratio of at most 0.5 (the ratio of those seeds, min / median / 90th percentile / max, and the chosen seed's own):
//
//	at the end:    Sigmoid 996  0.013 / 0.043 / 0.077 / 0.22  (0.107);  ReLU 352  0.0003 / 0.007 / 0.069 / 0.50  (0.0035);
//	               Tanh 854  0.053 / 0.129 / 0.31 / 0.50  (0.065)
//	in the middle: Sigmoid 934  0.003 / 0.052 / 0.23 / 0.50  (0.018);  ReLU 580  0.0002 / 0.005 / 0.035 / 0.40  (0.0017);
//	               Tanh 997  0.0005 / 0.006 / 0.030 / 0.34  (0.005)
//
// The chosen seeds sit between 4.7 and 290 times below the loss bound, and at 4/4 against the accuracy bound. ReLU at the end
// learns from only 352 of the 1000 initial weights, which is why these tests cannot draw their weights at random.
const (
	majorityAccuracy = 0.75
	maxLossRatio     = 0.5
)

func assertLossFell(t *testing.T, name string, initial, final float64) {
	t.Helper()
	assert.True(t, final <= maxLossRatio*initial, "[%s] Loss should fall to at most %.0f%% of its initial value: initial=%.6f, final=%.6f", name, 100*maxLossRatio, initial, final)
}

func assertBeatsMajorityClass(t *testing.T, name string, accuracy float64) {
	t.Helper()
	assert.True(t, accuracy > majorityAccuracy, "[%s] Accuracy should beat the %.0f%% of always answering 0, got %.2f%%", name, 100*majorityAccuracy, accuracy*100)
}
