# Lab 03: Architectures and Their Costs

## Goal

Compare MLP, CNN and attention architectures using
classification accuracy, parameter counts, computational
cost and inference latency.

## Method

Fashion-MNIST was normalized using mean 0.2860 and
standard deviation 0.3530.

- Training samples: 55,000.
- Validation samples: 5,000.
- Official test samples: 10,000.
- Random seed: 42.
- Batch size: 128.
- Optimizer: Adam.
- Learning rate: 0.001.
- Training duration: five epochs per architecture.
- Loss: cross-entropy.
- Training device: cpu.
- Inference measurement device: CPU.
- CPU threads: 4.

The training/validation split was identical for all models.
Test accuracy was measured after the fifth epoch.

## Architectures

MLP: Flatten -> Linear 256 -> ReLU -> Linear 128
-> ReLU -> Linear 10.

CNN: Conv 1 to 16 -> ReLU -> MaxPool2 -> Conv 16
to 32 -> ReLU -> MaxPool2 -> Flatten -> Linear 10.

Attention: 16 patches of 7 by 7 pixels, projection
to 64 dimensions, two Transformer encoder layers,
four attention heads, feedforward dimension 128,
mean pooling and a 10-class linear classifier.

Default Transformer dropout is 0.1 during training.
No positional embeddings were added because they were
not specified in the manual. Consequently, the attention
model with mean pooling is insensitive to patch order.

## Parameter Counts

The explicit architectures in the manual do not meet
its stated 100,000 to 150,000 parameter target.

The original architectures were preserved rather than
altered. Parameter counts were verified with torchinfo.

| model | parameters |
| --- | --- |
| MLP | 235146 |
| CNN | 20490 |
| Attention | 70794 |

Detailed layer summaries are stored in the results folder.

## Hand-Calculated FLOPs

One multiply-add is counted as two FLOPs.
Calculations are for a single image and exclude bias
addition and most elementwise operations.

### MLP: first linear layer

FLOPs = 2 * input features * output features

= 2 * 784 * 256

= 401,408 FLOPs.

### CNN: first convolution

FLOPs = 2 * K * K * Cin * Cout * Hout * Wout

= 2 * 3 * 3 * 1 * 16 * 28 * 28

= 225,792 FLOPs.

### Attention: one self-attention layer

Sequence length = 16, model dimension = 64.

- QKV projection: 2 * 16 * 64 * 192 = 393,216.
- Attention scores: 2 * 16 * 16 * 64 = 32,768.
- Weighted value aggregation: 2 * 16 * 16 * 64 = 32,768.
- Output projection: 2 * 16 * 64 * 64 = 131,072.

Total representative self-attention cost: 589,824 FLOPs.

This excludes softmax, normalization, residual additions
and the Transformer feedforward network.

## THOP Comparison

| model | layer | formula | hand_flops | thop_reported_macs | thop_approx_flops | profiling_error |
| --- | --- | --- | --- | --- | --- | --- |
| MLP | Linear 784 to 256 | 2 * 784 * 256 | 401408 | 200704.000000 | 401408.000000 |  |
| CNN | First convolution | 2 * 3 * 3 * 1 * 16 * 28 * 28 | 225792 | 112896.000000 | 225792.000000 |  |
| Attention | Multi-head self-attention | 2*16*64*192 + 2*16*16*64 + 2*16*16*64 + 2*16*64*64 | 589824 | 0.000000 | 0.000000 |  |

THOP reports operation counts conventionally interpreted
as MACs. Multiplying by two gives an approximate FLOP
comparison for multiply-accumulate operations.

THOP may omit fused attention operations and functional
matrix multiplications. A low or zero attention count
does not mean that attention requires no computation.
Hand calculations provide a reference for these costs.

## Results

| model | parameters | validation_accuracy | test_accuracy | test_loss | thop_reported_macs | thop_approx_flops | batch1_latency_ms | batch128_latency_ms | batch128_samples_per_second | profiling_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP | 235146 | 0.881000 | 0.877900 | 0.341961 | 234752.000000 | 469504.000000 | 0.133650 | 0.596400 | 214621.059691 |  |
| CNN | 20490 | 0.896000 | 0.891700 | 0.298379 | 1031744.000000 | 2063488.000000 | 0.218900 | 6.598250 | 19399.083090 |  |
| Attention | 70794 | 0.849600 | 0.843400 | 0.454977 | 50816.000000 | 101632.000000 | 0.766400 | 5.946650 | 21524.724004 |  |

Whole-model THOP totals are profiler estimates, not
complete hardware instruction counts.

## Inference Timing

Each architecture was warmed up once per batch size.
Batch 1 used 100 measured repetitions and batch 128
used 20 repetitions. The median was reported.

Timing excludes data loading, preprocessing and
device transfers.

## Trade-off Plots

![Accuracy vs parameters](results/accuracy_vs_parameters.png)

![Accuracy vs latency](results/accuracy_vs_latency.png)

![Accuracy vs batch 128 latency](results/accuracy_vs_batch128_latency.png)

![Validation accuracy](results/validation_curves.png)

## Architecture Access Patterns

The MLP uses dense matrix multiplications and has a
large first weight matrix. Batching can improve reuse
of these weights.

The CNN shares filters across spatial locations and
exploits local image structure. Its convolution
operations can benefit from spatial data reuse and
optimized kernels.

The attention model forms relationships between image
patches. Query, key and value projections and attention
score matrices introduce additional computation and
intermediate storage. Attention score computation
scales quadratically with sequence length.

## Conclusions

1. The highest final validation accuracy was achieved
   by CNN, with validation accuracy
   0.8960 and test accuracy
   0.8917. This architecture is
   selected for Lab 06.

2. CNN used the fewest parameters
   (20,490), while
   MLP had the lowest batch-one
   inference latency
   (0.1336 ms).

3. The non-dominated accuracy, parameter count and
   latency choices were MLP, CNN.
   A deployment decision depends on the relative
   importance of accuracy, memory and latency.

## Environment

See results/versions.txt. The documented Lab 01
Python and PyArrow deviations apply here as well.
