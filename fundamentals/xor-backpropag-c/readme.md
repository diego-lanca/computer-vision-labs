# XOR Backpropagation in C

This project contains a simple neural network implemented **from scratch in C** to learn the XOR logical function using **backpropagation**.

The purpose of this implementation is educational: to better understand how neural networks work internally, including forward propagation, error calculation, gradient-based updates, and momentum.

---

## Objective

The main objective of this experiment was to implement the core mechanics of a neural network without relying on high-level machine learning libraries.

By doing this, I was able to study the learning process step by step.

---

## Problem: XOR

The XOR problem is a classic example in neural network studies because it is **not linearly separable**, which means it cannot be solved by a single-layer perceptron.

### XOR Truth Table

| Input 1 | Input 2 | Output |
|--------|--------|--------|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

This makes XOR a good problem for demonstrating why a hidden layer is necessary.

---

## Network Architecture

This implementation uses a small feedforward neural network with:

- 2 input neurons
- 2 hidden neurons
- 1 output neuron
- bias units
- sigmoid activation function

### Architecture Overview

```text
Input Layer (2 + bias)
        ↓
Hidden Layer (2 + bias)
        ↓
Output Layer (1)
```

---

## Concepts Implemented

The code includes the following concepts:

- Random weight initialization
- Forward propagation
- Sigmoid activation
- Output error calculation
- Hidden layer error propagation
- Weight updates using backpropagation
- Momentum-based optimization
- Training over multiple epochs

---

## Training Details

The network is trained using the four XOR cases.

### Parameters Used

- Learning rate: `0.3`
- Momentum: `0.9`
- Epochs: `1000`
- Random training samples selected during training

---

## File Structure

```text
xor-backprop-c/
├── main.c
└── README.md
```

# How to Compile and Run

Using GCC:

```bash
gcc main.c -o xor -lm
./xor
```

## Expected Output

During training, the program prints the accumulated error for each epoch.

Example:

```text
erro: 123.456789
erro: 98.345678
erro: 65.123451
...
```

As training progresses, the error should decrease, showing that the network is learning the XOR pattern.

## Learning Outcomes

This project helped me better understand:

- Why XOR requires a hidden layer
- How gradients are propagated backward
- How weight updates affect learning
- The role of momentum in training stability
- The internal mechanics behind neural network training

## Notes

This implementation was developed as a study project and focuses on learning neural network fundamentals rather than production-level optimization or modular design.