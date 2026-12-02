# Lab 06: Training Pipelines and Project Proposal

## Goal

Build a reproducible YAML-driven CNN training pipeline,
profile training costs, compare system configurations
and demonstrate checkpoint recovery.

## Method

The CNN selected by validation accuracy in Lab 03
was reused as the architecture. Experiments start from
fresh, reproducibly initialized weights for fair comparison.

Fashion-MNIST, with the original 55,000/5,000/10,000
train/validation/test split, was reused.

Images were normalized once and stored in memory.
All experiments used the full training split.

The YAML configuration controls random seed, batch sizes,
learning rates, optimizers, schedulers and epoch budgets.

Training was performed on CPU using four threads.
MLflow records parameters, per-epoch metrics and artifacts.

## Profiling

One complete training epoch was profiled using
torch.profiler and named CPU timing regions.

| phase | cpu_time_ms | share_percent |
| --- | --- | --- |
| data_loading | 524.966 | 7.92903 |
| forward_pass | 2454.24 | 37.0685 |
| backward_pass | 2942.19 | 44.4385 |
| optimizer_step | 699.416 | 10.5639 |

The largest measured phase was backward_pass,
accounting for 44.44%
of the four measured regions.

These percentages exclude unlabelled Python operations
and profiler overhead outside the named regions.

![Profiling](results/profile_breakdown.png)

## DataLoader Worker Study

Worker counts 0, 1, 2, 4 and 8 were evaluated.
One warm-up window and five measured windows of
32 batches were used per worker configuration.
Worker startup was recorded separately.

| num_workers | startup_seconds | median_samples_per_second |
| --- | --- | --- |
| 0 | 0.0023247 | 203012 |
| 1 | 3.42962 | 105623 |
| 2 | 3.58415 | 156571 |
| 4 | 4.20062 | 200857 |
| 8 | 5.932 | 250662 |

The fastest measured worker configuration was
8 workers.

This benchmark measures loading pre-normalized,
in-memory tensors rather than disk decoding or
expensive image augmentation.

![Workers](results/worker_study.png)

## Batch Size Study

Each configuration trained for five epochs.
One forward/backward warm-up preceded training.
Throughput is the median across five epochs.
Peak memory is sampled process RSS during training
and includes the in-memory dataset and Python runtime.

| run | batch_size | effective_batch | optimizer | scheduler | epochs | median_throughput | peak_memory_mb | validation_accuracy | test_accuracy | test_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batch_32 | 32 | 32 | Adam | None | 5 | 5608.64 | 1253.95 | 0.9014 | 0.9016 | 0.276441 |
| batch_64 | 64 | 64 | Adam | None | 5 | 5755.05 | 1255.24 | 0.8988 | 0.8976 | 0.287607 |
| batch_128 | 128 | 128 | Adam | None | 5 | 5829.77 | 1255.02 | 0.8986 | 0.8938 | 0.290403 |
| batch_256 | 256 | 256 | Adam | None | 5 | 6960.36 | 1257.35 | 0.888 | 0.8879 | 0.316896 |
| batch_512 | 512 | 512 | Adam | None | 5 | 8452.78 | 1257.26 | 0.8706 | 0.8678 | 0.363213 |

![Throughput](results/batch_throughput.png)

![Memory](results/batch_memory.png)

![Accuracy](results/batch_accuracy.png)

## Optimizer and Scheduler Study

SGD with momentum and Adam were each compared using
StepLR, CosineAnnealingLR and ReduceLROnPlateau under
equal ten-epoch budgets.

Adam started at 0.001 and SGD at 0.01.
SGD momentum was 0.9. ReduceLROnPlateau monitored
validation loss. Configuration details are in config.yaml.

| run | batch_size | effective_batch | optimizer | scheduler | epochs | median_throughput | peak_memory_mb | validation_accuracy | test_accuracy | test_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adam_StepLR | 128 | 128 | Adam | StepLR | 10 | 6020.78 | 1267.11 | 0.9036 | 0.8996 | 0.277918 |
| Adam_CosineAnnealingLR | 128 | 128 | Adam | CosineAnnealingLR | 10 | 6134.51 | 1258.19 | 0.906 | 0.9003 | 0.271787 |
| Adam_ReduceLROnPlateau | 128 | 128 | Adam | ReduceLROnPlateau | 10 | 6105.07 | 1258.6 | 0.9058 | 0.8974 | 0.287724 |
| SGD_StepLR | 128 | 128 | SGD | StepLR | 10 | 5985.87 | 1258.41 | 0.9012 | 0.9007 | 0.279708 |
| SGD_CosineAnnealingLR | 128 | 128 | SGD | CosineAnnealingLR | 10 | 7712 | 1257.86 | 0.9036 | 0.9035 | 0.272208 |
| SGD_ReduceLROnPlateau | 128 | 128 | SGD | ReduceLROnPlateau | 10 | 7929.31 | 1257.8 | 0.8982 | 0.8982 | 0.290998 |

![Scheduler accuracy](results/scheduler_accuracy.png)

![Learning rates](results/scheduler_learning_rates.png)

## Gradient Accumulation

Four mini-batches of 64 samples were accumulated
to emulate a batch of 256. Gradients were scaled
by the actual number of samples in each accumulation
window, including the final partial window.

| run | batch_size | effective_batch | optimizer | scheduler | epochs | median_throughput | peak_memory_mb | validation_accuracy | test_accuracy | test_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batch_256 | 256 | 256 | Adam | None | 5 | 6960.36 | 1257.35 | 0.888 | 0.8879 | 0.316896 |
| accumulation_64x4 | 64 | 256 | Adam | None | 5 | 5681.98 | 1264.92 | 0.887 | 0.8873 | 0.316483 |

Absolute test accuracy difference:
0.00060000.

![Gradient accumulation](results/accumulation_comparison.png)

## Checkpoint Recovery

Model parameters, optimizer state, epoch, configuration
and training history were saved after epoch 3.
The checkpoint was loaded into a new training session
and training continued from epoch 4.

| interrupted_after_epoch | resumed_from_epoch | final_epoch | max_parameter_abs_error | max_training_loss_difference | uninterrupted_test_accuracy | resumed_test_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 4 | 5 | 0 | 0 | 0.8938 | 0.8938 |

![Checkpoint recovery](results/checkpoint_recovery.png)

## MLflow Tracking

The experiment is stored locally in results/mlruns.
Individual runs include parameter configurations,
metrics, learning rates, histories and checkpoints.

Run from repository root:

    .venv/Scripts/python.exe lab06/src/run_lab06.py

## Conclusions

1. The main profiled training phase was
   backward_pass. The worker study demonstrates
   that additional workers are not automatically faster,
   particularly for an in-memory dataset.

2. Batch size 32 achieved
   the highest validation accuracy in the batch study.
   The best optimizer/scheduler combination by validation
   accuracy was Adam_CosineAnnealingLR. Batch selection
   must also account for throughput and memory.

3. Gradient accumulation produced a test accuracy
   difference of 0.00060000 compared with
   batch 256. Checkpoint recovery produced a maximum
   parameter difference of 0,
   demonstrating the measured reproducibility of
   interrupted training.

## Environment

See results/versions.txt. The documented Python and
PyArrow version deviations from Lab 01 also apply.

Compatibility note: setuptools 80.9.0 was used to retain pkg_resources support required by MLflow 2.14.1.
