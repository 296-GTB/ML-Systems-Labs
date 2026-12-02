# Lab 02: A Neural Network from Scratch

## Goal

Implement and validate a two-hidden-layer neural network
using NumPy, compare learning rates and hidden widths,
and measure forward and backward execution costs.

## Method

The scikit-learn Digits dataset was loaded and input
features were divided by 16. Labels were one-hot encoded.

- Total samples: 1797
- Training samples: 1257
- Test samples: 540
- Stratified 70/30 split, random state 42.
- Hidden widths: 16 and 64.
- Learning rates: 0.001, 0.01 and 0.1.
- Mini-batch size: 32.
- Training duration: 50 epochs per configuration.
- Weights initialized from N(0, 0.01), standard deviation 0.01.
- Biases initialized to zero.
- Optimization: mini-batch gradient descent.

## Network Design

Architecture:

64 inputs -> W -> ReLU -> W -> ReLU -> 10 -> softmax

| Parameter | Width 16 | Width 64 |
| --- | --- | --- |
| W1 | 64 x 16 | 64 x 64 |
| b1 | 16 | 64 |
| W2 | 16 x 16 | 64 x 64 |
| b2 | 16 | 64 |
| W3 | 16 x 10 | 64 x 10 |
| b3 | 10 | 10 |
| Total parameters | 1482 | 8970 |

## Forward Propagation

Z1 = X W1 + b1

A1 = ReLU(Z1)

Z2 = A1 W2 + b2

A2 = ReLU(Z2)

Z3 = A2 W3 + b3

P = softmax(Z3)

Softmax converts output scores into probabilities.
Each output row contains ten probabilities summing to one.

## Cross-Entropy Loss

L = -(1/N) sum_i sum_k Y_ik log(P_ik)

For an initially uniform ten-class prediction, the
expected cross-entropy is ln(10), approximately 2.302585.

| width | output_shape | max_probability_sum_error | initial_loss | expected_loss | parameters |
| --- | --- | --- | --- | --- | --- |
| 16 | (32, 10) | 0.000000 | 2.302586 | 2.302585 | 1482 |
| 64 | (32, 10) | 0.000000 | 2.302592 | 2.302585 | 8970 |

## Backpropagation Derivation

For softmax combined with cross-entropy, the derivative
with respect to the output logits is:

dZ3 = (P - Y) / N

Applying the chain rule:

dW3 = transpose(A2) dZ3

db3 = sum_rows(dZ3)

dZ2 = (dZ3 transpose(W3)) * indicator(Z2 > 0)

dW2 = transpose(A1) dZ2

db2 = sum_rows(dZ2)

dZ1 = (dZ2 transpose(W2)) * indicator(Z1 > 0)

dW1 = transpose(X) dZ1

db1 = sum_rows(dZ1)

Each parameter is updated by subtracting its gradient
multiplied by the learning rate.

## Numerical Gradient Verification

Ten random weights were checked for each network width,
sampling from all three weight matrices.

Central difference:

g_num = (L(w+h) - L(w-h)) / (2h)

Step size: h = 0.00001.

The loss difference was evaluated using an algebraically
equivalent stable expression to reduce cancellation.

Relative error was calculated as the absolute difference
between analytical and numerical gradients divided by
the sum of their absolute magnitudes, with a small
denominator floor for numerical stability.

The required threshold is 0.000001, with at least
nine out of ten weights passing.

| width | passed | checked | max_relative_error |
| --- | --- | --- | --- |
| 16 | 10 | 10 | 0.000000 |
| 64 | 10 | 10 | 0.000000 |

## Training Results

| width | learning_rate | epochs | parameters | final_train_loss | test_accuracy | forward_median_ms | backward_median_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 0.001000 | 50 | 1482 | 2.302550 | 0.101852 | 0.018800 | 0.020200 |
| 16 | 0.010000 | 50 | 1482 | 2.302476 | 0.101852 | 0.018700 | 0.020200 |
| 16 | 0.100000 | 50 | 1482 | 1.597017 | 0.325926 | 0.018900 | 0.020000 |
| 64 | 0.001000 | 50 | 8970 | 2.302526 | 0.101852 | 0.031600 | 0.039900 |
| 64 | 0.010000 | 50 | 8970 | 2.302343 | 0.101852 | 0.031800 | 0.040200 |
| 64 | 0.100000 | 50 | 8970 | 0.168405 | 0.938889 | 0.031900 | 0.040000 |

![Training loss curves](results/loss_curves.png)

Per-epoch results are stored in results/training_history.csv.

## Forward and Backward Timing

Timing was performed on CPU with a batch of 32 samples.
One warm-up and 100 measured repetitions were used
for each configuration. Median execution times are
reported in the training results table.

Average of configuration-level forward medians:
0.025283 ms.

Average of configuration-level backward medians:
0.030083 ms.

The backward pass was slower on average.

The forward pass computes matrix products, activations
and softmax. The backward pass computes weight gradients
and propagates errors through transposed weight matrices.
These matrix multiplications account for much of the
computational work. Timing also depends on array sizes,
memory access and NumPy overhead.

## Environment

Library versions are recorded in results/versions.txt.
The environment deviations documented in Lab 01 also
apply to this experiment.

## Conclusions

1. The best observed test accuracy was
   0.9389, obtained with hidden width
   64 and learning rate
   0.1. Learning rate affected the
   progress of training across the fixed 50-epoch budget.

2. The best accuracy for width 16 was 0.3259,
   while width 64 achieved 0.9389. Increasing
   hidden width increases the parameter count and
   computational requirements, but the measured
   accuracy must be considered when selecting a model.

3. The backward pass took longer on average in this
   experiment. The measurements illustrate how network
   width and matrix operations affect execution costs.
