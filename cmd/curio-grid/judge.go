package main

import "math"

// Judge is the noise-controlled stand-in judge of H4. Given the true class it names the true class as its top choice with probability Accuracy and
// otherwise one of the other classes uniformly; the distribution it returns puts Accuracy on its top class (its stated confidence equals its accuracy)
// and shares the rest equally, then raises every mass to the power Kappa (above 1 over-confident, below 1 under-confident) and renormalises.
type Judge struct {
	Accuracy, Kappa float64
	rng             *Rng
}

// NewJudge returns a judge with its own random stream.
func NewJudge(accuracy, kappa float64, rng *Rng) *Judge {
	return &Judge{Accuracy: accuracy, Kappa: kappa, rng: rng}
}

// Judge returns the distribution over the classes for the true class.
func (j *Judge) Judge(truth Class) [numClasses]float64 {
	top := truth
	if j.rng.Float() >= j.Accuracy {
		top = Class(j.rng.Intn(int(numClasses) - 1))
		if top >= truth {
			top++
		}
	}
	var p [numClasses]float64
	rest := (1 - j.Accuracy) / float64(numClasses-1)
	sum := 0.0
	for c := range p {
		m := rest
		if Class(c) == top {
			m = j.Accuracy
		}
		p[c] = math.Pow(m, j.Kappa)
		sum += p[c]
	}
	for c := range p {
		p[c] /= sum
	}
	return p
}

// Argmax returns the class of the largest mass (the lowest class on a tie).
func Argmax(p [numClasses]float64) Class {
	best := Class(0)
	for c := range p {
		if p[c] > p[best] {
			best = Class(c)
		}
	}
	return best
}

// Belief tracks a distribution over the classes: stay of the old mass is kept, the rest spread evenly, then the judge's masses multiply in.
type Belief struct {
	Stay float64
	b    [numClasses]float64
}

// NewBelief returns a uniform belief.
func NewBelief(stay float64) *Belief {
	b := &Belief{Stay: stay}
	for c := range b.b {
		b.b[c] = 1 / float64(numClasses)
	}
	return b
}

// Update folds one judgement in and returns the committed class, the argmax of the belief.
func (b *Belief) Update(p [numClasses]float64) Class {
	sum := 0.0
	for c := range b.b {
		b.b[c] = (b.Stay*b.b[c] + (1-b.Stay)/float64(numClasses)) * p[c]
		sum += b.b[c]
	}
	for c := range b.b {
		b.b[c] /= sum
	}
	return Argmax(b.b)
}
