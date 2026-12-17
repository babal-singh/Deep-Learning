---
name: spec.md
version: 1.2
description: Functional requirements and acceptance criteria for the "My First Neural Network" practical
---

# Project specification

This document describes only behaviour that can be observed and tested. How each requirement is achieved (methods, functions, code structure) is described in `architecture.md`.

## Objective

Build, in a Jupyter notebook (`practical1.ipynb`), a multilayer perceptron (MLP) written from scratch that classifies the handwritten digits of the scikit-learn Digits dataset into 10 classes. Training uses mini-batch stochastic gradient descent (SGD). Gradients come from `autograd`.

The notebook must show the full learning process: data preparation → forward pass → loss → gradients → weight update → evaluation. Each block must be explained in Markdown.

---

## Constraints

The developer writes everything by hand. The only "magic" allowed is the `autograd` module, which automatically computes the gradients of any function written with `autograd.numpy`. Backpropagation is not derived by hand, but the developer must understand exactly what is differentiated and with respect to what.

### Written by hand

- Layers, activations and the forward pass.
- The loss function.
- Parameter initialization.
- The parameter update rule.
- The training loop (epochs, batches, logging).
- One-hot encoding of the labels.
- Error checks and their messages.

### Allowed

- `sklearn.datasets.load_digits` to load the data.
- `sklearn.model_selection.train_test_split` for the train/test split.
- `numpy`, `autograd`, `matplotlib`.
- Every function that autograd differentiates is written with `autograd.numpy`.

### Not allowed

- PyTorch, TensorFlow, Keras, JAX, scikit-learn models.
- Any built-in layers, losses or optimizers.
- Any source of gradients other than `autograd` (no hand-derived backpropagation).

---

## Dataset

| Property      | Value                                                     |
| ------------- | --------------------------------------------------------- |
| Source        | `sklearn.datasets.load_digits()` (bundled, no download)   |
| Samples       | 1,797 images                                              |
| Image size    | 8 × 8 pixels, flattened to 64 features                    |
| Pixel values  | Integers in [0, 16] (grayscale)                           |
| Classes       | 10 (digits 0–9), integer labels                           |

---

## Inputs and outputs

### Inputs

- The Digits dataset (no user files).
- Hyperparameters: layer sizes, learning rate, batch size, number of epochs, test fraction, random seed. Each is defined in one place in the notebook; changing it there changes the whole run. Values are in `architecture.md`.

### Outputs (all shown inline in the notebook)

- Printed array shapes after data preparation.
- Printed loss and accuracy for each epoch.
- Final test accuracy.
- A figure with the loss curve and the accuracy curve per epoch.
- A grid of test images, each titled with its predicted and true label.
- Clear error messages for invalid inputs.

---

## Functional requirements

Each requirement has an ID so that `tasks.md` and the notebook can refer to it. Components are named by their role (one-hot encoding, parameter initialization, forward pass, loss, gradient, training). The functions that implement them are listed in `architecture.md`.

### FR1. Data loading and preparation

- FR1.1 The images `X` have shape `(1797, 64)` and the labels `y` have shape `(1797,)`.
- FR1.2 After normalization, every pixel value is in [0, 1], with minimum 0 and maximum 1.
- FR1.3 The data is split into train (80 %) and test (20 %): `X_train (1437, 64)`, `X_test (360, 64)`. For every class, the test set holds 20 % of that class's samples (±1 sample). The split is identical on every run.
- FR1.4 One-hot encoding turns integer labels of shape `(n,)` into an array of shape `(n, 10)`. Row `i` has a single `1`, at column `y[i]`, and `0` elsewhere.
- FR1.5 The notebook prints the shapes of `X_train`, `X_test`, `Y_train`, `Y_test` and the pixel range.

### FR2. MLP model

- FR2.1 Parameter initialization creates, for each layer, a weight matrix connecting every input to every output and one bias per output unit. For layer sizes `[n_0, ..., n_L]`, the total number of parameters is `Σ (n_{l-1} · n_l + n_l)`. Weights are not all equal. Two initializations with the same seed are identical.
- FR2.2 The network has at least one hidden layer with a nonlinear activation (the assignment allows ReLU or tanh).
- FR2.3 The output layer has 10 units followed by softmax.
- FR2.4 The forward pass maps an input of shape `(n, 64)` to probabilities `P` of shape `(n, 10)`. Every entry is in [0, 1] and every row sums to 1 (tolerance 1e-6).
- FR2.5 Softmax is numerically stable: logits of magnitude 1000 give finite probabilities that sum to 1, with no overflow warning.

### FR3. Loss function

- FR3.1 The loss is a scalar: the mean cross-entropy over the samples given

  `L = -(1/n) · Σ_i Σ_k Y[i,k] · log(P[i,k])`, where `P` is the output of the forward pass on `X`.

- FR3.2 The loss is finite even when a predicted probability is exactly 0.
- FR3.3 With freshly initialized parameters, the loss on the training set is finite and close to `ln(10) ≈ 2.30` (a random network is close to uniform over 10 classes). A value above 5 points to a scale problem.

### FR4. Gradients

- FR4.1 Autograd computes the gradient of the loss with respect to every network parameter (all weights and biases). The inputs `X` and labels `Y` are constants, not variables.
- FR4.2 The gradient has one entry per parameter, with the same structure and shapes as the parameters.
- FR4.3 All gradient entries are finite (no NaN/inf) and not all zero.
- FR4.4 For at least one weight, the autograd gradient matches a central finite-difference estimate with relative error < 1e-4. This is a check only, not a way of computing gradients.

### FR5. Training with mini-batch SGD

- FR5.1 Each epoch uses every training sample exactly once, in mini-batches of at most `batch_size` samples, in a different random order each epoch.
- FR5.2 After each mini-batch, every parameter `θ` is updated as `θ ← θ − lr · ∂L/∂θ`, where `L` is the loss on that mini-batch.
- FR5.3 After each epoch, the training loss, training accuracy, test loss and test accuracy are recorded. The test values are for monitoring only; they are not used to tune hyperparameters during training.
- FR5.4 The notebook prints one line per epoch: epoch number, train loss, train accuracy, test accuracy.
- FR5.5 The training loss goes down overall: the last-epoch value is lower than the first-epoch value, and the curve has no sustained increase.
- FR5.6 Training is reproducible: running the notebook twice gives the same numbers.

### FR6. Evaluation and visualization

- FR6.1 The notebook prints the final test accuracy as a percentage.
- FR6.2 A figure shows the loss per epoch (train and test) and the accuracy per epoch (train and test), with titles, axis labels and legends.
- FR6.3 A grid shows at least 10 test images (8×8, grayscale). Each title shows the predicted and the true label. Wrong predictions have a red title.

### FR7. Error handling

Invalid inputs raise an exception with a clear message that names the problem and the values involved. Wrong shapes never fail later with a cryptic NumPy broadcasting error. A demo cell triggers each case inside `try/except` and prints the message, except the NaN/inf case, which is a safeguard during training and is not triggered in the demo.

| Situation                                   | Detected in                | Exception      | Message (example)                                                        |
| ------------------------------------------- | -------------------------- | -------------- | ------------------------------------------------------------------------ |
| Fewer than 3 layer sizes                    | Parameter initialization   | `ValueError`   | "layer_sizes needs at least 3 entries (input, hidden, output), got [64, 10]." |
| Non-positive layer size                     | Parameter initialization   | `ValueError`   | "All layer sizes must be positive integers, got [64, 0, 10]."           |
| Input features ≠ first layer size           | Forward pass               | `ValueError`   | "Input has 63 features but layer 1 expects 64."                         |
| Consecutive layers do not match             | Forward pass               | `ValueError`   | "Layer 2 expects 32 inputs but layer 1 outputs 16."                     |
| Label out of range                          | One-hot encoding           | `ValueError`   | "Labels must be integers in [0, 9]; found 12."                          |
| One-hot labels do not match predictions     | Loss                       | `ValueError`   | "Y has shape (32, 9) but predictions have shape (32, 10)."              |
| `X` and `Y` have different number of rows   | Training                   | `ValueError`   | "X has 100 rows but Y has 90."                                           |
| Invalid hyperparameter                      | Training                   | `ValueError`   | "batch_size must be a positive integer, got 0."                         |
| Empty mini-batch / empty dataset            | Training                   | `ValueError`   | "Mini-batch is empty: the dataset has 0 samples."                       |
| Loss becomes NaN or inf during training     | Training                   | `RuntimeError` | "Training stopped at epoch 3: loss is nan. Try a smaller learning rate." |

---

## Non-functional requirements

- Runs on a CPU with pure Python. The full notebook runs in under ~1 minute.
- "Restart Kernel and Run All" runs top to bottom with no errors.
- The notebook has one section per phase (see `tasks.md`). Each code block has a Markdown cell before it explaining what it does and the math behind it.

---

## Acceptance criteria

The project is complete when:

| #   | Check                                                                                         | Requirement |
| --- | --------------------------------------------------------------------------------------------- | ----------- |
| A1  | Printed shapes: `X_train (1437, 64)`, `X_test (360, 64)`, `Y_train (1437, 10)`, `Y_test (360, 10)`; pixel range [0, 1]; class proportions preserved in the split | FR1 |
| A2  | The forward pass on random input returns shape `(n, 10)`, values in [0, 1], rows summing to 1; softmax on logits of ±1000 stays finite | FR2 |
| A3  | Initial training loss is finite and close to 2.30; the loss on a `P` containing a 0 is finite | FR3         |
| A4  | Gradient shapes match the parameters, all finite, not all zero; finite-difference check passes | FR4         |
| A5  | Training loss of the last epoch < training loss of the first epoch; the loss curve goes down  | FR5         |
| A6  | Test accuracy ≥ 90 %                                                                          | FR6         |
| A7  | Loss/accuracy curves and the prediction grid are shown inline                                 | FR6         |
| A8  | Every row of the FR7 table except the NaN/inf safeguard produces its clear message in the demo cell | FR7    |
| A9  | Re-running the notebook reproduces the same numbers                                           | FR5.6       |
| A10 | `spec.md`, `architecture.md` and `tasks.md` describe the code that was actually written       | —           |

---

## AI implementation process

This project is implemented following the procedure defined in `aiRules.md`.
Before generating code, the AI assistant must read `spec.md`, `architecture.md` and `tasks.md`.

The implementation is done task by task. After each task:
mark it as done in `tasks.md`, inform the user and wait for confirmation before continuing.

Any change to requirements or design during development is recorded in the changelog of the affected document.

---

## Changelog

| Version | Change                                         |
| ------- | ---------------------------------------------- |
| 1.0     | Full specification written before coding.      |
| 1.1     | Spec limited to observable, testable behaviour. Methods moved to `architecture.md`: normalization by 16, stratified split, clipping, max subtraction, function names and signatures, the `grad` call, shuffling, how metrics are computed, code style. The `autograd.numpy` rule moved to Constraints. FR3 renumbered (old FR3.2 removed). Old FR5.1 split into FR5.1 (epoch coverage) and FR5.2 (update rule); later FR5 items renumbered. Added tests for softmax stability, zero probabilities and class proportions. |
| 1.2     | FR7 and A8: the NaN/inf case stays as a safeguard in training but is not triggered in the demo cell. With clipping and the configured hyperparameters it is not expected to happen, and forcing it would need artificial inputs or produce NumPy warnings. |
