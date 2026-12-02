# Lab 05: Frameworks and Automatic Differentiation

## Goal

Implement scalar reverse-mode automatic differentiation,
verify gradients, train a classifier and measure framework
execution and tensor layout costs.

## Method

The custom Value class stores scalar data, gradients,
parent nodes, operation names and local derivative rules.
Operations construct a dynamic computation graph.
Backward propagation uses reverse topological order
with gradient accumulation.

Implemented operations include addition, multiplication,
powers, ReLU, sigmoid and logarithm.

## Gradient Verification

The expression sum(ReLU((a*b+c)^2)) was evaluated using
the custom engine and PyTorch float64 autograd.

Numerical gradients used central differences with
step size 1e-5.

| Verification | Maximum absolute error |
| --- | ---: |
| PyTorch autograd | 0.000000000000e+00 |
| Numerical differentiation | 7.773315324755e-11 |

Both errors are below the required 1e-6 threshold.
Shared-node gradient accumulation and inactive ReLU
were also verified successfully.

## Classifier Experiment

- Dataset: Two Moons, 1000 samples, noise 0.1, seed 42.
- Stratified 70/30 training/test split.
- Architecture: 2 -> 8 ReLU -> 1 sigmoid.
- Loss: binary cross-entropy.
- Optimization: SGD, learning rate 0.2.
- Mini-batch size: 32.
- Training: 15 epochs.
- CPU execution, float64, one PyTorch thread.
- One warm-up training run per engine.
- Five paired measured runs with seeds 42 to 46.
- Matching initial parameters and shuffled batches.

Training timings include forward propagation, backward
propagation, parameter updates and training-loop overhead.

| engine | median_training_s | median_accuracy | median_final_loss |
| --- | --- | --- | --- |
| PyTorch | 0.1123198 | 0.91333333 | 0.25240324 |
| Scalar | 5.8004357 | 0.91333333 | 0.25240324 |

Scalar-to-PyTorch training time ratio: 51.6421.

![Loss curves](results/loss_curves.png)

Prediction agreement is recorded in engine_agreement.csv.

## Eager and Traced Execution

TorchScript tracing was selected instead of torch.compile
for compatibility with the Windows environment.

The traced computation graph is saved in traced_graph.txt.
The maximum difference between eager and traced
outputs was 0.000000000000e+00.

Each configuration used a warm-up and 100 measured
inference repetitions. Median latency is reported.

| batch_size | eager_ms | traced_ms | eager_over_traced |
| --- | --- | --- | --- |
| 1 | 0.0105 | 0.0098 | 1.0714286 |
| 32 | 0.0114 | 0.0107 | 1.0654206 |
| 128 | 0.01355 | 0.0127 | 1.0669291 |

Tracing records tensor operations and may reduce Python
dispatch overhead. Benefits depend on workload size,
operator cost and runtime optimizations.

## Tensor Layout

Two tensors with identical shape, dtype and numerical
values but different strides were compared.

The benchmark operation was elementwise squaring
followed by summation. The cost of making a contiguous
copy was excluded from the measurement.

| layout | shape | dtype | stride | is_contiguous | median_ms |
| --- | --- | --- | --- | --- | --- |
| contiguous | (512, 512) | torch.float64 | (512, 1) | True | 0.41975 |
| noncontiguous | (512, 512) | torch.float64 | (1, 512) | False | 0.42045 |

Non-contiguous-to-contiguous latency ratio:
1.0017.

Non-contiguous tensors can reduce memory locality or
require copies for some operations. However, PyTorch
can optimize certain strided operations, so contiguous
storage is not guaranteed to be faster in every case.

## Conclusions

1. The custom automatic differentiation engine passed
   both analytical and numerical gradient verification,
   demonstrating correct reverse-mode differentiation
   and shared-node accumulation.

2. The scalar-to-PyTorch median training time ratio was
   51.6421. PyTorch benefits from vectorized tensor
   operations rather than constructing separate Python
   objects for individual scalar operations.

3. The eager/traced benchmarks and tensor layout
   experiments show that runtime overhead, memory access
   and workload size influence execution latency.
   Optimization benefits should be measured rather than
   assumed.

## Environment

See results/versions.txt. The documented Python and
PyArrow version deviations from Lab 01 also apply.
