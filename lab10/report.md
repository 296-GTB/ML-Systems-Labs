# Lab 10 - Deployment and MLOps

Student: Aayrish Sandhu (78986)

## Model and deployment

The ONNX Fashion-MNIST CNN from Lab 08 was selected
because it achieved 90.67% test accuracy and demonstrated
lower inference latency in Lab 09.

The model is loaded once during API startup.

The API accepts a normalized 28x28 grayscale image.
It returns ten class probabilities, the predicted class
and prediction confidence. Invalid inputs return HTTP 400.

The prototype runs locally through FastAPI and Uvicorn.

## Automated testing

All nine preprocessing, API and regression tests passed.

The regression experiment used 1000 randomly selected
test images with a fixed seed of 42.

- Required accuracy: 88.67%
- Measured accuracy: 91.30%
- Result: PASS

## Load testing

| Users | Requests/sec | P50 (ms) | P95 (ms) | P99 (ms) | Failed requests |
|---:|---:|---:|---:|---:|---:|
| 1 | 242.79 | 4 | 5 | 5 | 0 |
| 10 | 368.45 | 27 | 30 | 42 | 0 |
| 50 | 369.68 | 130 | 160 | 170 | 0 |
| 100 | 376.91 | 260 | 290 | 310 | 0 |

All 23498 completed requests succeeded.

Throughput begins to saturate around 10 concurrent users.
Additional concurrency mainly increases response time.

Compared with the offline ONNX median of 0.2054 ms in
Lab 09, API latency includes HTTP communication,
JSON processing, request validation, logging and queuing.

The table uses final Locust console statistics; the
periodic CSV snapshot is also retained.

## Monitoring and drift detection

Request logs include timestamps, input hashes, predictions,
confidence, input means and latency.

The Kolmogorov-Smirnov test compares recent image means
with a reference distribution from 1000 training images.

| Scenario | KS statistic | p-value | Alert |
|---|---:|---:|---|
| Before shift | 0.125 | 0.01026 | No |
| After shift | 0.700 | 3.30e-80 | Yes |

The simulated brightness shift successfully triggered an
alert at the 0.01 significance threshold.

Monitoring image means cannot detect every possible
distribution change. Repeated load-test inputs also limit
the independence of the monitored observations.

## Retraining policy

Evaluate drift daily. Trigger a retraining investigation
if drift alerts occur for three consecutive days or if
verified accuracy falls by more than 5% relative to the
reference accuracy.

Review data quality, retrain a candidate model, run
regression tests and compare performance before deployment.
Keep the previous model available for rollback.

## Technical debt

1. Request logging uses synchronous local file writes,
   which may become a bottleneck under heavier workloads.
2. Training, deployment and monitoring depend on shared
   normalization constants. Inconsistent preprocessing
   could reduce prediction accuracy.

Future improvements should include centralized logging
and versioned preprocessing configuration.

## Continuous integration

The GitHub Actions workflow runs the automated tests
on every push. A manual workflow option demonstrates
failure detection using an intentionally failing test.

## Conclusion

The prototype successfully serves model predictions,
validates inputs, handles concurrent requests and detects
simulated data drift. Higher concurrency increases latency,
highlighting the importance of monitoring production
performance.
