---
name: architecture.md
version: 1.1
description: Project structure, components and design decisions for the "My First Neural Network" practical
---

# Project architecture

## File structure

```
Part 2/
├── spec.md            # What the system must do
├── architecture.md    # How it is organized (this file)
├── tasks.md           # Task list, by phase
├── aiRules.md         # How the AI assistant is used
└── practical1.ipynb   # The whole implementation, one section per phase
```

There are no other source files: every function lives in the notebook, defined in the phase that introduces it.

---

## Technologies

- Python 3.
- `autograd` (`import autograd.numpy as np`, `from autograd import grad`): array operations in the model and loss, and the only source of gradients.
- NumPy (`import numpy as onp`): random number generator, data preparation, parameter creation and everything that is not differentiated (`accuracy`, check cells, plots). Never used inside the model or the loss.
- scikit-learn: `load_digits` and `train_test_split` only.
- Matplotlib: visualization only.

Install: `pip install numpy autograd scikit-learn matplotlib jupyter`.

---

## Network architecture

```
input (64) ──► Dense 64→32 ──► ReLU ──► Dense 32→10 ──► softmax ──► P (10 probabilities)
```

`LAYER_SIZES = [64, 32, 10]` → 2 dense layers, 1 hidden layer.

| Layer   | Weight `W` | Bias `b` | Output         | Parameters |
| ------- | ---------- | -------- | -------------- | ---------- |
| Hidden  | `(64, 32)` | `(32,)`  | `H1 (n, 32)`   | 2,080      |
| Output  | `(32, 10)` | `(10,)`  | `P  (n, 10)`   | 330        |
| Total |          |          |                | 2,410  |

### Forward pass (batch of `n` samples)

```
Z1 = X  @ W1 + b1        # (n, 64) @ (64, 32) + (32,)  -> (n, 32)
H1 = relu(Z1)            # max(0, Z1)                   -> (n, 32)
Z2 = H1 @ W2 + b2        # (n, 32) @ (32, 10) + (10,)  -> (n, 10)   logits
P  = softmax(Z2)         # row-wise exp / sum           -> (n, 10)   probabilities
```

`forward` is written as a loop over the layers of `params` (ReLU on every layer except the last, softmax on the last). Changing `LAYER_SIZES` (e.g. `[64, 64, 32, 10]`) therefore needs no code changes.

### Loss

```
L(θ) = -(1/n) Σ_i Σ_k Y[i,k] · log(clip(P[i,k], EPS, 1))
```

`θ` = all weights and biases. `X` and `Y` are data, not variables.

### What is differentiated, and with respect to what

```python
loss_grad = grad(cross_entropy, 0)      # argnum 0 = params
grads = loss_grad(params, X_batch, Y_batch)
```

- Function differentiated: `cross_entropy(params, X, Y)`, a scalar (mean loss over the mini-batch).
- With respect to: `params` (argument 0), i.e. every `W` and `b`.
- Held constant: `X_batch`, `Y_batch`.
- Returns: a list with the same structure as `params`: `[(dW1, db1), (dW2, db2)]` with `dW1 (64, 32)`, `db1 (32,)`, `dW2 (32, 10)`, `db2 (10,)`.

We differentiate with respect to the parameters, and not the inputs, because the parameters are what SGD changes to lower the loss.

### Update rule (SGD)

```
for each layer l:  W_l ← W_l − lr · dW_l ,   b_l ← b_l − lr · db_l
```

Implemented as a list comprehension that builds new arrays (no in-place changes).

---

## Data flow

```
load_digits() ─► X (1797, 64) int 0..16 , y (1797,)
      │
      ▼  X / 16
X in [0, 1] ─► train_test_split(test_size=0.2, stratify=y, random_state=SEED)
      ├─► X_train (1437, 64), y_train (1437,) ─► one_hot ─► Y_train (1437, 10)
      └─► X_test  (360, 64),  y_test  (360,)  ─► one_hot ─► Y_test  (360, 10)

init_params(LAYER_SIZES, rng) ─► params
      │
      ▼  train(...)
for epoch in 1..EPOCHS:
    for (X_b, Y_b) in iterate_minibatches(X_train, Y_train, BATCH_SIZE, rng):   # shuffled
        grads  = loss_grad(params, X_b, Y_b)           # ∂L/∂θ on this batch
        params = sgd_update(params, grads, LEARNING_RATE)
    history ◄─ train/test loss and accuracy on the full sets
      │
      ▼
evaluate: test accuracy ─► plot_history(history) ─► plot_predictions(params, X_test, y_test)
```

---

## Notebook layout

One section per phase of `tasks.md`. Each code cell has a Markdown cell before it.

| Section                         | Contents                                                                                     |
| ------------------------------- | -------------------------------------------------------------------------------------------- |
| 0. Setup                        | Title, imports, configuration constants, `rng`                                               |
| 1. Data                         | Load, normalize, split, `one_hot`, print shapes                                              |
| 2. Model                        | `init_params`, `relu`, `softmax`, `forward`, check on random data                            |
| 3. Loss and gradients           | `cross_entropy`, `loss_grad`, gradient checks, finite-difference check                       |
| 4. Training                     | `accuracy`, `sgd_update`, `iterate_minibatches`, `train`, training run                       |
| 5. Evaluation and visualization | Test accuracy, `plot_history`, `plot_predictions`                                            |
| 6. Robustness                   | Error-handling demo (one `try/except` per FR7 case), final checks                            |

---

## Functions

Shapes use `n` = number of samples, `C` = 10 classes, `D` = 64 features. The "Spec" column links each function to the requirements it implements.

| Function                                         | Input → output                                                                 | Spec            | Phase |
| ------------------------------------------------ | ------------------------------------------------------------------------------ | --------------- | ----- |
| (data cells, no function)                        | `load_digits`, `X / 16`, `train_test_split(..., stratify=y)`                    | FR1.1–FR1.3, FR1.5 | 1  |
| `one_hot(y, n_classes)`                          | `(n,)` int → `(n, C)` float                                                     | FR1.4           | 1     |
| `init_params(layer_sizes, rng)`                  | list of ints → `[(W, b), ...]`                                                  | FR2.1           | 2     |
| `relu(Z)`                                        | any shape → same shape                                                          | FR2.2           | 2     |
| `softmax(Z)`                                     | `(n, C)` → `(n, C)`, rows sum to 1                                              | FR2.3, FR2.5    | 2     |
| `forward(params, X)`                             | `(n, D)` → `P (n, C)`                                                           | FR2.2–FR2.4     | 2     |
| `cross_entropy(params, X, Y)`                    | `(n, D)`, `(n, C)` → scalar                                                     | FR3             | 3     |
| `loss_grad = grad(cross_entropy, 0)`             | same args → gradient with the structure of `params`                            | FR4             | 3     |
| `accuracy(params, X, y)`                         | `(n, D)`, `(n,)` int → float in [0, 1]                                          | FR5.3, FR6.1    | 4     |
| `sgd_update(params, grads, lr)`                  | params, grads → new params                                                      | FR5.2           | 4     |
| `iterate_minibatches(X, Y, batch_size, rng)`     | yields `(X_b, Y_b)` with `X_b (≤ batch_size, D)`                                | FR5.1           | 4     |
| `train(params, X_tr, Y_tr, X_te, Y_te, lr, batch_size, epochs, rng)` | → `(params, history)`                                       | FR5             | 4     |
| `plot_history(history)`                          | → loss and accuracy figure                                                      | FR6.2           | 5     |
| `plot_predictions(params, X, y, n_images)`       | → grid of images with `pred` / `true` titles                                   | FR6.3           | 5     |

`history` is a dict of lists, one value per epoch: `{"train_loss": [...], "train_acc": [...], "test_loss": [...], "test_acc": [...]}`. Each value is computed with one forward pass over the full train or test set at the end of the epoch.

### Mini-batching

At the start of every epoch, `iterate_minibatches` draws a new permutation of the sample indices with `rng.permutation(n)` and slices it into consecutive chunks of `batch_size`. The last chunk is kept even if smaller. This gives every sample exactly once per epoch, in a new order each time (FR5.1).

---

## Conventions

### Autograd

- Every function that will be differentiated (`relu`, `softmax`, `forward`, `cross_entropy`) uses `autograd.numpy` (`np`), not plain NumPy (`onp`).
- No in-place array assignment inside differentiated functions (`a[i] = ...`, `a += ...` on arrays). Autograd does not support it.
- Parameters are stored in a structure autograd can differentiate: a list of `(W, b)` tuples, one per layer. `params[l][0]` is `W` and `params[l][1]` is `b` of layer `l + 1`. Gradients come back in the same structure, written `(dW, db)`.

### Array shapes

- Row-major: `(n_samples, n_features)`. One sample per row, so a layer is `X @ W + b`, and `b` broadcasts over the rows.
- Labels exist in two forms: `y` (integers, shape `(n,)`, used for accuracy and plots) and `Y` (one-hot, shape `(n, 10)`, used in the loss).

### Weight initialization

- He initialization (suited to ReLU): `W ~ N(0, 2 / n_in)`, i.e. `rng.normal(0, sqrt(2 / n_in), (n_in, n_out))`.
- Biases start at zero.

### Numerical stability

- Stable softmax: `exp(Z - max(Z, axis=1, keepdims=True))`. Subtracting the row max does not change the result (softmax is shift-invariant) and keeps every exponent ≤ 0, so `exp` cannot overflow (FR2.5).
- Clip probabilities to `[EPS, 1]` before `log`, with `EPS = 1e-12`, so `log(0)` never occurs (FR3.2).

### Reproducibility

- All random operations use a single generator `rng = onp.random.default_rng(SEED)`, created in the setup cell and passed explicitly (initialization and shuffling).
- `train_test_split` uses `random_state=SEED`.

### Error handling

- Input checks live at the start of each public function and raise `ValueError` with a message naming the values involved (table in `spec.md` FR7).
- Divergence (NaN/inf loss) raises `RuntimeError` from `train`.
- Shape checks happen before the matrix product, so the user sees our message and not a NumPy broadcasting error.
- Shape checks inside functions are `if ...: raise ValueError(...)`, never `assert`. `assert`s are used only in the verify cells.

Where each FR7 case is checked:

| FR7 situation                             | Function              |
| ----------------------------------------- | --------------------- |
| Fewer than 3 layer sizes                  | `init_params`         |
| Non-positive layer size                   | `init_params`         |
| Input features ≠ first layer size         | `forward`             |
| Consecutive layers do not match           | `forward`             |
| Label out of range                        | `one_hot`             |
| One-hot labels do not match predictions   | `cross_entropy`       |
| `X` and `Y` have different number of rows | `train`               |
| Invalid hyperparameter                    | `train`               |
| Empty mini-batch / empty dataset          | `iterate_minibatches` |
| Loss becomes NaN or inf during training   | `train`               |

### Code style

- Vectorized code: no Python loops over samples. Loops over epochs, mini-batches and layers are fine.
- Short comments link code to the equations in this document.

---

## Design decisions

All hyperparameters are constants in the setup cell. Changing one requires updating this table.

| Constant         | Value         | Reason                                                                                         |
| ---------------- | ------------- | ---------------------------------------------------------------------------------------------- |
| `LAYER_SIZES`    | `[64, 32, 10]`| 64 inputs (8×8 pixels), 10 classes. One hidden layer of 32 is enough for Digits and trains in seconds. |
| Activation       | ReLU          | Simple, cheap, no saturation for positive inputs. Pairs with He initialization.               |
| `LEARNING_RATE`  | `0.1`         | Inputs are in [0, 1] and the loss is a mean, so 0.1 is stable and converges in a few epochs.  |
| `BATCH_SIZE`     | `32`          | 45 updates per epoch (1437 / 32). Noisy enough to move fast, large enough to be vectorized.   |
| `EPOCHS`         | `30`          | Enough for the loss to flatten; the whole run takes a few seconds.                             |
| `TEST_SIZE`      | `0.2`         | 1437 train / 360 test. Stratified so all 10 classes appear in both sets in the same proportion. |
| `SEED`           | `42`          | Reproducible split, initialization and shuffling.                                              |
| `EPS`            | `1e-12`       | Lower bound inside `log`.                                                                     |
| Normalization    | `X / 16`      | Pixel values are known to be in [0, 16]. Dividing by 16 maps them to [0, 1] without using statistics from the test set. |

Other decisions:

- Plain SGD, no momentum, no learning-rate schedule, no regularization: the minimum the practical asks for. Can be added later if the accuracy target is not met (recorded in the changelog).
- Epoch metrics on the full sets, not the average of batch losses. It costs one extra forward pass per epoch and gives a clean curve for the parameters at the end of the epoch.
- The last, smaller mini-batch is kept (1437 = 44 × 32 + 29), so every sample is used once per epoch.
- No validation set. The test set is monitored during training but not used to tune hyperparameters during the run. Hyperparameters are fixed in this document before training.

---

## Changelog

| Version | Change                                                                                |
| ------- | ------------------------------------------------------------------------------------- |
| 1.0     | Resolved "to be defined" items (shapes, initialization, parameter storage); added network, data flow, notebook layout, functions and hyperparameters. |
| 1.1     | Took over the "how" removed from `spec.md` 1.1: "Spec" column in the functions table, mini-batching method, which function checks each FR7 case, code style. |
