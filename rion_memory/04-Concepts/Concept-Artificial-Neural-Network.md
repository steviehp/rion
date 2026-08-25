---
type: knowledge
description: A computational model inspired by the structure and function of biological neural networks, consisting of interconnected artificial neurons.
domain: artificial_intelligence, machine_learning
confidence: 100
---

# Concept: Artificial Neural Network (ANN)

## Definition

An Artificial Neural Network (ANN) is a computational model consisting of interconnected processing elements called artificial neurons (nodes) that process information using a connectionist approach, adjusting connection weights to learn from data.

## Context

ANNs are the foundation of deep learning. By stacking layers of neurons and using non-linear activation functions, ANNs can approximate any continuous function (Universal Approximation Theorem), allowing them to learn complex patterns.

## How It Works

1. **Neuron Model**: A node receives inputs $x_i$, multiplies them by weights $w_i$, adds a bias $b$, and passes the sum through an activation function $f$:
   $$y = f\left(\sum w_i x_i + b\right)$$
2. **Forward Propagation**: Input data flows forward through layers (input, hidden, output) to generate a prediction.
3. **Loss Function**: Measures the error between the network's prediction and the actual target.
4. **Backpropagation**: Calculates the gradient of the loss function with respect to the weights using the chain rule.
5. **Optimization**: Updates weights using gradient descent to minimize loss.

## Examples

- Multi-Layer Perceptron (MLP) / Feed-Forward Network: Fully connected layers.
- Convolutional Neural Network (CNN): Designed for spatial data (images).
- Recurrent Neural Network (RNN): Designed for sequential data.
- Transformer: Attention-based network.

## Related Concepts

- [[Concept-Transformer]]
- [[Concept-Large-Language-Model]]

## Contradictions

- Black Box Nature: ANNs are highly complex and their decisions are difficult for humans to interpret or explain (explainability problem).

## References

- Rumelhart, Hinton, & Williams (1986) "Learning representations by back-propagating errors"
