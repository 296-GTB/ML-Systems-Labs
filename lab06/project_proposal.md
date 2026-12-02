# Individual Project Proposal

## Resource-Efficient Clothing Image Classification

Student: Aayrish Sandhu
Student ID: 78986

## Problem

Develop a compact image classifier capable of recognizing
ten clothing categories with limited deployment resources.

## Dataset

Fashion-MNIST contains 70,000 grayscale clothing images
of size 28 by 28 pixels. The official training data will
be divided into 55,000 training and 5,000 validation
images, with the separate 10,000-image test set retained.

## Baseline and Success Metrics

The CNN architecture from Lab 03 will be the baseline.
Primary quality metric: classification accuracy.

Target validation accuracy: at least 89%.
Test accuracy will be reported on the held-out test set.

## Deployment Constraints

- CPU-based edge inference.
- Batch-one median inference latency: at most 50 ms.
- Serialized model size: at most 5 MB.

## Planned Optimization

Evaluate post-training quantization and compare the
optimized model with the floating-point baseline.
Record accuracy, model size and median inference latency.

Additional pruning or distillation may be considered
if they provide measurable improvements.

## Evaluation

Use a fixed dataset split and reproducible random seeds.
Report accuracy and system measurements under a
consistent hardware and benchmarking protocol.

## Status

Proposal prepared for instructor review and approval.
