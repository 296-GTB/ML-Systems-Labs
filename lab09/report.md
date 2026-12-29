# Lab 09 - Benchmarking and Acceleration Concepts

**Student:** Aayrish Sandhu (78986)

## 1. Benchmark protocol

The Fashion-MNIST CNN from Lab 07 was evaluated on an Intel
Core i5-12500H processor. Benchmarks used 10 warm-up
iterations, 100 timed repetitions and random seed 42.
Four CPU threads were used unless otherwise specified.

## 2. Inference latency

| Metric | Latency (ms) |
|---|---:|
| Cold inference | 40.6747 |
| P50 | 0.7894 |
| P95 | 0.8940 |
| P99 | 1.1022 |

The first inference was considerably slower, likely due to
runtime initialization and cache effects.

![Latency histogram](results/latency_histogram.png)

## 3. Batch throughput

| Batch size | Images/sec |
|---:|---:|
| 1 | 1570.41 |
| 2 | 1953.14 |
| 4 | 3209.01 |
| 8 | 3644.88 |
| 16 | 4822.44 |
| 32 | 5592.17 |
| 64 | 6447.31 |
| 128 | 6556.61 |

Throughput improved with batch size but began to plateau
after batch 64. Increasing to 128 provided only about
1.7% additional throughput.

![Batch throughput](results/batch_throughput.png)

## 4. CPU thread scaling

| Threads | Latency (ms) | Speedup |
|---:|---:|---:|
| 1 | 69.5941 | 1.00x |
| 2 | 35.7803 | 1.95x |
| 4 | 19.2165 | 3.62x |
| 8 | 18.5762 | 3.75x |
| 16 | 11.2363 | 6.19x |

Scaling was sublinear due to thread overhead, memory
contention and differences between performance and
efficiency cores.

![Thread scaling](results/thread_scaling.png)

## 5. Roofline analysis

| Matrix size | Achieved GFLOPS |
|---:|---:|
| 128 | 86.48 |
| 256 | 150.50 |
| 512 | 354.58 |
| 1024 | 322.05 |
| 2048 | 381.13 |

Measured memory bandwidth: 46.33 GB/s.

Empirical compute ceiling: 381.13 GFLOPS.

Estimated ridge point: 8.23 FLOP/byte.

Matrix multiplication has higher arithmetic intensity and
falls in the estimated compute-bound region. Element-wise
addition is memory-bound under the roofline approximation.
The classifications are approximate because actual memory
traffic and cache behaviour were not directly measured.

Intel specifies four P-cores with maximum turbo frequency
of 4.5 GHz. Assuming two 256-bit FP32 FMA units per
P-core, their theoretical combined ceiling is 576 GFLOPS.
This is a derived reference, not a published full-processor
peak or a guaranteed sustained performance figure.
The empirical roofline uses the measured ceiling.

![Roofline analysis](results/roofline.png)

## 6. Energy and carbon estimates

| Workload | Duration (s) | Energy (kWh) | CO2 (kg) |
|---|---:|---:|---:|
| Training (1 epoch) | 28.21 | 0.00037922210995867213 | 0.00024013 |
| Inference (30000 images) | 21.34 | 0.00028678199423107177 | 0.00018160 |

CodeCarbon estimates energy use and emissions using hardware
information, power estimation and Polish carbon intensity.
These estimates are not equivalent to direct measurements
from an external power meter.

## 7. Runtime comparison

| Runtime | Median latency (ms) | SD (ms) |
|---|---:|---:|
| PyTorch | 0.7509 | 0.0514 |
| ONNX Runtime | 0.2054 | 0.0281 |

ONNX Runtime achieved a 3.66x speedup. Its range of
0.1434-0.2088 ms did not overlap with the PyTorch range
of 0.6692-0.7824 ms across five rounds. The difference
exceeded the observed run-to-run variation.

## Conclusion

Batching improves throughput, while increasing CPU thread
count provides diminishing returns. ONNX Runtime performed
better for this CNN on the tested hardware. Deployment
decisions should consider latency, throughput, memory
requirements and energy consumption together.

## References

- Intel Core i5-12500H processor specifications:
  https://www.intel.com/content/www/us/en/products/sku/96141/intel-core-i512500h-processor-18m-cache-up-to-4-50-ghz/specifications.html
- Intel Architecture Optimization Reference Manual, Vol. 1:
  https://cdrdv2-public.intel.com/821612/248966-Optimization-Reference-Manual-V1-050.pdf
- Course Lab 09 manual.
