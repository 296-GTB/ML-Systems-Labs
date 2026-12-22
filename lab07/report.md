# Lab 07 — Compression: Pruning and Distillation

## Aim

This experiment compares an oversized Fashion-MNIST CNN with unstructured magnitude pruning, structured filter removal, and a compact student trained with and without knowledge distillation. Models were evaluated on the Fashion-MNIST test set. CPU latency is reported as the median batch inference time divided by the batch size; it is a benchmark measurement, not a single-request service guarantee.

## Baseline

The oversized CNN has 985,866 parameters and reached 90.67% test accuracy. Its saved checkpoint is 3,947,582 bytes. Five training epochs took 175.7 seconds on the CPU environment.

## Magnitude pruning

Global and layer-wise pruning removed the lowest-magnitude weights. Each pruned model was fine-tuned for three epochs with its mask reapplied after every optimizer step.

| Method | Target sparsity | Test accuracy | Median CPU latency (ms/image) |
|---|---:|---:|---:|
| Global | 25% | 92.30% | 0.1677 |
| Global | 50% | 92.06% | 0.1687 |
| Global | 75% | 91.86% | 0.1713 |
| Global | 90% | 91.63% | 0.1730 |
| Global | 95% | 90.60% | 0.1767 |
| Layer-wise | 25% | 91.90% | 0.1718 |
| Layer-wise | 50% | 91.75% | 0.1762 |
| Layer-wise | 75% | 90.76% | 0.1753 |
| Layer-wise | 90% | 86.87% | 0.1620 |
| Layer-wise | 95% | 77.62% | 0.1574 |

![Magnitude pruning accuracy curves](results/accuracy_vs_sparsity.png)

Global pruning retained accuracy better at high sparsity in this run. The saved dense-shaped checkpoints remained about the same size as the baseline, and dense CPU latency did not consistently improve. Zero weights alone do not make standard dense kernels skip work.

## Structured filter pruning

Filters with the lowest L2 norm were removed from each convolution layer, then the smaller network was fine-tuned for three epochs.

| Filters removed per conv layer | Remaining channels | Parameters | Test accuracy | Checkpoint size | Median CPU latency |
|---:|---|---:|---:|---:|---:|
| 10% | (29, 58, 115) | 878,969 | 92.15% | 3,520,166 bytes | 0.1536 ms/image |
| 25% | (24, 48, 96) | 724,234 | 92.13% | 2,901,222 bytes | 0.1195 ms/image |
| 50% | (16, 32, 64) | 474,122 | 90.94% | 1,900,838 bytes | 0.0720 ms/image |

![Structured pruning trade-off](results/structured_pruning_tradeoff.png)

Removing 50% of filters reduced parameter count by about 51.9% and checkpoint size by about 51.9%, while accuracy remained close to baseline. The measured CPU latency also decreased in this run.

## Dense versus sparse storage

| Execution | Test accuracy | Checkpoint size | Median CPU latency |
|---|---:|---:|---:|
| Baseline dense | 90.67% | 3,947,582 bytes | 0.1527 ms/image |
| 95% pruned, dense execution | 90.60% | 3,947,582 bytes | 0.1573 ms/image |
| 95% pruned, sparse fully connected layers | 90.60% | 1,273,421 bytes | 0.1844 ms/image |

The sparse checkpoint was smaller, but sparse fully connected execution was slower on this CPU. Sparse operations add index handling and may not use hardware as efficiently as dense operations. The convolution layers still ran with dense CPU kernels.

## Knowledge distillation

The teacher was the oversized baseline. The student had 98,442 parameters. Both students trained for five epochs. Distillation used temperature T = 4 and alpha = 0.5:

L = alpha × CE(student logits, labels) + (1 - alpha) × T² × KL(student soft targets || teacher soft targets)

| Model | Parameters | Test accuracy | Checkpoint size | Median CPU latency |
|---|---:|---:|---:|---:|
| Teacher baseline | 985,866 | 90.67% | 3,947,582 bytes | 0.1538 ms/image |
| Student, cross-entropy only | 98,442 | 89.32% | 397,864 bytes | 0.0687 ms/image |
| Distilled student | 98,442 | 89.31% | 397,956 bytes | 0.0675 ms/image |

Distillation did not improve accuracy over training the same student with labels alone in this run. The student was about one tenth the teacher's parameter count and had lower measured CPU latency.

## Chapter 9 efficiency pillars

| Pillar | What was examined | Finding |
|---|---|---|
| Data | Same Fashion-MNIST train and test splits for each model | Data was held constant; no data reduction method was tested. |
| Model | Magnitude pruning, filter pruning and a smaller distilled student | Structured pruning and the student reduced parameter count and checkpoint size. |
| Compute | CPU inference latency and training time | Structured models were faster in these measurements; sparse fully connected execution was slower than dense execution. |
| Energy | No direct energy meter or power measurement was available | Energy was not measured. Lower latency may reduce work per prediction, but these results do not demonstrate an energy saving. |

## Conclusion

The results show that the effect of compression depends on how the model is represented and executed. Global magnitude pruning preserved accuracy at high sparsity but did not make dense CPU inference faster or reduce dense checkpoint size. Structured filter pruning reduced the network dimensions and produced smaller, faster checkpoints in this experiment. Distillation produced a compact student, but its accuracy was almost identical to the student trained with labels alone. Energy was not directly measured, so no energy improvement is claimed.

Results are specific to this model, dataset split and CPU setup. Latency measurements may vary across machines and repeated runs.
