# When are three table lookups faster than a matrix multiply?

## Problem

The model predicts the next character from the previous three. With a vocabulary of 27 symbols, there are 19,683 possible inputs.

I compared the original model with two ways to speed up inference. I measured the time per batch and the size of the tensors each method needs.

## Approaches

### First layer tables
I split the first weight matrix into three blocks, one for each input position and multiplied the embedding matrix by each block in advance. At inference time replaced the first matrix multiply with three table lookups and two vector additions.

This saved 9,600 multiplications per input, but the model got slower at batch size 1. 
The time per forward pass went from **9.64 to 15.87 microseconds on the CPU** and from **32.78 to 44.75 microseconds on the GPU**.

### Full logits table
I ran all 19,683 inputs through the model in one batch and stored the output scores (logits) in a single table. At batch size 1, reading the logits took **7.91 microseconds on the CPU** and **12.08 microseconds on the GPU**.

![Graphs of execution times per batch, each device separately](mlp_forward_time.png)

Log scale. Each point shows the time to process one batch. Lower is faster.

## Memory usage

The model has 13,291 parameters stored as 32-bit floats. It uses a 32-dimensional embedding for each character, 100 hidden units with `tanh` and 27 output scores.

For example let's have `ann` as input. Both copies of `n` use the same embedding. Each position uses a different block of 32 rows in the first weight matrix, so the two copies give different results. Once the weights are fixed, I can calculate all 27 × 3 combinations in advance.

| Method | What the model needs for inference | Size |
|--------|------------------------------------|------|
| Original | Embeddings, both weight matrices and both biases | 51.92 KiB |
| First-layer tables | Three 27 × 100 tables, output weights and bias | 42.29 KiB |
| Full logits table | One 27 × 27 × 27 × 27 tensor | 2,075.94 KiB |

For the first layer, I read one row per position and add the three rows **before** applying `tanh`. I put the bias in the first table so it gets added only once. The output layer stays the same.

The full table stores 27 logits for every input, even those the model never saw during training. Both methods use the same trained weights. The sizes above count only the tensors each method needs on its own. The benchmark keeps all three versions in memory.

The full table takes 2.03 MiB for three characters. Each extra character makes it 27 times larger. With six characters, it would take **38.97 GiB** at the same precision and vocabulary size.

## Time per forward pass

Times are in microseconds per batch. I took the average time per call in each round. The table shows the median of those 15 averages from the run saved in [results_cpu.json](results_cpu.json) and [results_cuda.json](results_cuda.json).

| Batch | CPU original | CPU first layer | CPU full | GPU original | GPU first layer | GPU full |
|------:|-------------:|----------------:|---------:|-------------:|----------------:|---------:|
| 1 | 9.64 | 15.87 | 7.91 | 32.78 | 44.75 | 12.08 |
| 8 | 50.31 | 19.81 | 8.41 | 33.49 | 45.88 | 12.60 |
| 32 | 72.20 | 101.01 | 9.13 | 37.05 | 47.70 | 12.49 |
| 128 | 40.36 | 53.33 | 13.41 | 37.02 | 47.70 | 12.60 |
| 512 | 73.52 | 89.26 | 15.15 | 35.38 | 47.90 | 12.55 |
| 2048 | 164.41 | 174.15 | 16.74 | 33.80 | 45.92 | 12.54 |

In this run, the first-layer tables beat the original model only on the CPU at batch size 8. This result varied between runs. In an earlier run at the same batch size, the original took 16.92 microseconds and the first-layer tables took 20.32.

The full table was faster than the original at every batch size on both devices. On the GPU it took between 12.08 and 12.60 microseconds per batch.

## When does the table pay for itself?

| Setup time | CPU | GPU |
|------------|----:|----:|
| First-layer tables | 22.37 microseconds | 41.40 microseconds |
| Full logits table | 2,741.28 microseconds | 109.90 microseconds |

Estimation on how many calls it takes for the total time saved to exceed the cost of building the table. 

| Batch | CPU first layer | CPU full | GPU first layer | GPU full |
|---:|---:|---:|---:|---:|
| 1 | — | 1,587 | — | 6 |
| 8 | 1 | 66 | — | 6 |
| 32 | — | 44 | — | 5 |
| 128 | — | 102 | — | 5 |
| 512 | — | 47 | — | 5 |
| 2048 | — | 19 | — | 6 |

At batch size 1, the full table saved about 1.73 microseconds per call on the CPU and 20.70 microseconds on the GPU. The GPU also built the table faster. Using the unrounded times, I estimated **1,587 calls on the CPU and 6 on the GPU**. I did not time those sequences directly.

## Benchmark setup

- CPU: Intel Core i9-14900HX
- GPU: NVIDIA GeForce RTX 4070 Ti SUPER
- Framework: PyTorch
- Precision: FP32
- Warm-up: 100 forward passes
- Measurements: 15 rounds of 1,000 forward passes
- Metric: median of the average execution times per round

## Conclusion

The first-layer tables reduced the size of the tensors needed for inference by 18.5%. They were slower than the original in 11 of the 12 cases in this run.

The full logits table was the fastest option for this model. It takes 2.03 MiB for three input characters. With six characters it would need almost 39 GiB.

## Related work

[Devlin et al. (2014)](https://aclanthology.org/P14-1129.pdf#page=4) describe how to precompute the hidden layer contribution of each word at each position. [Chen and Manning (2014)](https://aclanthology.org/D14-1082.pdf#page=5) used a similar method for common words in a dependency parser.