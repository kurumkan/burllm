# When are three table lookups faster than a matrix multiply?

## Problem
The model predicts the next character from the previous three. 
With a vocabulary of 27 symbols, there are 19,683 possible input combinations.

In the experiment I compared two optimisation approaches:

- splitting the first weight matrix into three blocks and precomputing
  the product of the embedding matrix and each block.
- precomputing logits for all 19,683 possible inputs in a single batch
  and storing them in a lookup table.

Comparison is done by execution time and memory usage.

## Approaches
In the first approach the first matrix multiply in the character-level MLP was replaced with three table lookups. This saved 9,600 multiplications per input, but the model got slower. At batch size 1, the time per forward pass went from **9.57 to 15.75 microseconds on the CPU** and from **33.09 to 45.65 microseconds on the GPU**.

In the second approach all 19,683 inputs were run through the model in one batch and stored the output scores (logits) in a single table.

At batch size 1, reading the logits took **7.86 microseconds on the CPU** and **12.28 microseconds on the GPU**. The CPU was faster at reading the table, but the GPU built it much faster.

![Graphs of execution times per batch, each device separately](mlp_forward_time.png)

Log scale. Each point represents the time to process a batch.

## Memory usage

The model has 13,291 parameters stored as 32-bit floats. It uses a 32-dimensional embedding for each character, 100 hidden units with `tanh` and 27 output scores.

For example, the input is `ann`. Both copies of `n` use the same embedding. Each position uses a different block of 32 rows in the first weight matrix, so the two copies give different results. Once the weights are fixed, we can calculate all 27 × 3 combinations in advance.

| Method | What the model needs for inference | Size |
|--------|------------------------------------|------|
| Original | Embeddings, both weight matrices and both biases | 51.92 KiB |
| First-layer tables | Three 27 × 100 tables, output weights and bias | 42.29 KiB |
| Full logits table | One 27 × 27 × 27 × 27 tensor | 2,075.94 KiB |

For the first layer, we read one row per position and add the three rows **before** applying `tanh`. We put the bias in the first table so it gets added only once. The output layer stays the same.

The full table stores 27 logits for every input, even those the model never saw during training. Both methods use the same trained weights. The sizes above count only the tensors each method needs on its own. The benchmark keeps all three versions in memory.

The full table takes 2.03 MiB for three characters. Each extra character makes it 27 times larger. With six characters, it would take **38.97 GiB** at the same precision and vocabulary size.

## Time per forward pass

Times are in microseconds per batch. I took the average time per call in each round. The table shows the median of those 15 averages from my latest run.

| Batch | CPU original | CPU first layer | CPU full | GPU original | GPU first layer | GPU full |
|------:|-------------:|----------------:|---------:|-------------:|----------------:|---------:|
| 1 | 9.57 | 15.75 | 7.86 | 33.09 | 45.65 | 12.28 |
| 8 | 50.90 | 20.43 | 8.43 | 33.92 | 46.99 | 12.93 |
| 32 | 33.16 | 40.12 | 9.01 | 37.57 | 48.75 | 12.87 |
| 128 | 40.04 | 52.50 | 13.20 | 37.64 | 48.87 | 12.92 |
| 512 | 71.01 | 88.65 | 14.99 | 36.03 | 49.05 | 12.87 |
| 2048 | 162.94 | 172.25 | 16.67 | 34.46 | 47.13 | 12.84 |

In both runs, the first-layer tables were faster than the original only on the CPU at batch size 8. In eager mode, PyTorch reads and adds the rows in separate steps.

The full table was much faster at every batch size on both devices. On the GPU, it took 12.28 to 12.93 microseconds per batch in the second run.

CPU times varied more. At batch size 2,048, the full table took 36.84 microseconds in the first run and 16.67 microseconds in the second. The original model took 197.73 and 162.94 microseconds in the same two runs. 

## When does the table pay for itself?

| Setup time | CPU | GPU |
|------------|----:|----:|
| First-layer tables | 16.08 microseconds | 45.84 microseconds |
| Full logits table | 2,488.68 microseconds | 110.63 microseconds |

For each batch size, I estimated how many forward passes are needed to recover the cost of precomputation.

| Batch | CPU first layer | CPU full | GPU first layer | GPU full |
|---:|---:|---:|---:|---:|
| 1 | — | 1,455 | — | 6 |
| 8 | 1 | 59 | — | 6 |
| 32 | — | 104 | — | 5 |
| 128 | — | 93 | — | 5 |
| 512 | — | 45 | — | 5 |
| 2,048 | — | 18 | — | 6 |

At batch size 1, the full table saved about 1.71 microseconds per call on the CPU and took 2.49 ms to build. On the GPU, it saved about 20.81 microseconds per call and took just 110.63 microseconds to build. That explains the difference between **1,455 CPU calls and 6 GPU calls**.

## Benchmark setup

- CPU: Intel Core i9-14900HX
- GPU: NVIDIA GeForce RTX 4070 Ti SUPER
- Framework: PyTorch
- Precision: FP32
- Warm-up: 100 forward passes
- Measurements: 15 rounds of 1,000 forward passes
- Metric: median of the average execution times per round

All implementations used the same inputs.
CUDA was synchronised before and after each measurement round.

The outputs of both optimised implementations were compared with the original model across all 19,683 possible inputs using torch.allclose with atol=1e-4.

Table construction time was measured separately.

## Conclusion

Precomputing the first layer reduced memory usage by 18.5% but increased execution time in most cases.

Precomputing all logits was faster across all tested batch sizes on both CPU and GPU. However, its memory usage grows exponentially with the context length.

For this particular model, the full lookup table is a practical option. Increasing the context length from three to six characters would increase its size from 2.03 MiB to almost 39 GiB.

## Related work

[Devlin et al. (2014)](https://aclanthology.org/P14-1129.pdf#page=4) describe how to precompute the hidden layer contribution of each word at each position. [Chen and Manning (2014)](https://aclanthology.org/D14-1082.pdf#page=5) used a similar method for common words in a dependency parser. 