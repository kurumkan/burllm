## Experiment 1 — Learning Rate Scheduling

### Research Question

How does the learning rate affect convergence and generalization
in a character-level MLP language model?

### Experimental Setup

| Parameter | Value |
|---|---|
| Dataset | names.txt |
| Vocabulary size | 27 |
| Context length | 3 |
| Embedding dimension | 2 |
| Hidden neurons | 100 |
| Activation function | tanh |
| Optimizer | SGD |
| Batch size | 32 |
| Training steps | 50,000 |
| Loss function | Cross-entropy |
| Train / Validation / Test | 80% / 10% / 10% |

### Results

Validation loss measured at the end of training.

| Learning Rate | Validation Loss |
|---|---:|
| 0.01 | 2.4310 |
| 0.1 | 2.3768 |
| 0.2 | 2.3684 |
| 0.2 → 0.01 after 40,000 steps | **2.2826** |

### Observations

- Higher constant learning rates achieved lower validation loss
  within the fixed training budget.
- Reducing the learning rate from 0.2 to 0.01 after 40,000 steps
  produced the best result among the tested configurations.
- The scheduled learning rate reduced validation loss by
  approximately 3.62% compared with the best constant learning rate.

### Interpretation

A relatively large learning rate may help the optimizer make
rapid progress during the early stages of training.

As training progresses, a smaller learning rate may allow
more precise parameter updates and reduce oscillations around
a local minimum.

The observed results are consistent with this explanation,
although the optimization trajectory was not directly analyzed.

### Limitations

- Only one decay schedule was evaluated.
- The optimal decay point remains unknown.
- Results have not been verified across multiple random seeds.
- A fixed training budget may disadvantage smaller learning rates.


## Experiment 2 — Embedding Dimensionality

### Research Question

How does increasing the embedding dimension affect the
generalization performance of a character-level language model?

### Experimental Setup

The embedding dimension was varied while keeping the context
length, hidden layer width, and training schedule fixed.

| Parameter | Value |
|---|---|
| Dataset | names.txt |
| Vocabulary size | 27 |
| Context length | 3 |
| Hidden neurons | 100 |
| Activation function | tanh |
| Optimizer | SGD |
| Batch size | 32 |
| Training steps | 100,000 |
| Initial learning rate | 0.2 |
| Learning rate after 40,000 steps | 0.01 |
| Validation interval | 100 steps |
| Checkpoint selection | Lowest validation loss |

### Results

Best validation loss observed during training for each
embedding dimension.

| Embedding Dimension | Trainable Parameters | Validation Loss |
|---:|---:|---:|
| 2 | 3,481 | 2.2719 |
| 4 | 4,135 | 2.2426 |
| 8 | 5,443 | 2.2322 |
| 16 | 8,059 | 2.2095 |
| 27 | 11,656 | 2.1861 |
| **32** | **13,291** | **2.1830** |
| 64 | 23,755 | 2.1909 |

### Parameter Count

The total number of trainable parameters can be calculated as:

$$
P = VD + (CD)H + H + HV + V
$$

Where:

- $V$ — vocabulary size
- $D$ — embedding dimension
- $C$ — context length
- $H$ — number of hidden neurons

For this architecture:

$$
P = 327D + 2827
$$

### Observations

- Increasing the embedding dimension from 2 to 32 consistently
  improved the observed validation loss.
- An embedding dimension of 32 achieved the lowest validation loss
  among the tested configurations.
- Increasing the embedding dimension from 32 to 64 increased
  the parameter count by approximately 79%, without improving
  the observed validation loss.
- Increasing model capacity showed diminishing returns overall.

### Interpretation

Larger embeddings provide additional degrees of freedom for
representing relationships between characters.

However, increasing the embedding dimension also increases
the number of parameters in the first linear layer.

The results suggest that additional model capacity beyond
an embedding dimension of 32 may provide limited benefits
under the current training configuration.

Further experiments are required to determine whether the
slightly worse result at dimension 64 is caused by overfitting,
optimization difficulties, or random variation.

### Limitations

- Each configuration was evaluated using a single training run.
- Increasing the embedding dimension also changes the total
  parameter count.
- Hyperparameters were not independently optimized for each
  embedding dimension.
- The results are specific to this dataset and architecture.

### Final Model Evaluation

The checkpoint with the lowest validation loss was restored
and evaluated on the training, validation, and test datasets.

| Metric | Value |
|---|---:|
| Embedding dimension | 32 |
| Trainable parameters | 13,291 |
| Best training step | 99,700 |
| Training loss | 2.131195 |
| Validation loss | 2.183023 |
| Test loss | 2.171075 |
| Generalization gap (validation − training) | 0.051828 |

All losses are reported as average cross-entropy in nats
per character.

### Future Work

- Repeat experiments across multiple random seeds.
- Compare learning rate decay strategies.
- Investigate the interaction between embedding dimension
  and hidden layer width.
- Compare architectures under a fixed parameter budget.
- Measure training and inference costs across configurations.