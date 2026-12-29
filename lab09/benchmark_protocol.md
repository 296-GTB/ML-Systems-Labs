# Lab 09 - Benchmark Protocol

Student: Aayrish Sandhu (78986)

## Configuration

- Dataset: Fashion-MNIST
- Model: Lab 07 baseline CNN
- Device: CPU
- Processor: Intel Core i5-12500H
- Physical cores: 12
- Logical processors: 16
- Random seed: 42
- Warm-up iterations: 10
- Timed repetitions: 100
- Default CPU threads: 4

## Measurements

- Single-sample latency: P50, P95 and P99
- First inference latency before warm-up
- Throughput for batch sizes 1, 2, 4, 8, 16, 32, 64, 128
- Thread scaling for 1, 2, 4, 8 and 16 threads
- Matrix multiplication performance and memory bandwidth
- Estimated energy consumption and carbon emissions
- PyTorch versus ONNX Runtime over five benchmark rounds

## Controlled Conditions

- Keep the laptop connected to power.
- Close unnecessary background applications.
- Use identical inputs for runtime comparisons.
- Exclude model loading from warm inference measurements.
- Report measurement variation and limitations.
