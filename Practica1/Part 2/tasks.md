---
name: tasks.md
version: 1.2
description: Task list, by phase, for the "My First Neural Network" practical
---

# Project tasks

One task at a time, in order. Each phase ends with a **verify** task that must pass before moving on. Requirement IDs (FRx) refer to `spec.md`.

## Phase 0. Setup

- [x] Create an empty `practical1.ipynb` in `Part 2/` and open the folder in VSCode with the Jupyter extension
- [x] Add a title Markdown cell: goal of the practical and summary of the network (`64 → 32 ReLU → 10 softmax`)
- [x] Imports cell: `numpy as onp`, `autograd.numpy as np`, `from autograd import grad`, `load_digits`, `train_test_split`, `matplotlib.pyplot as plt`
- [x] Configuration cell with the constants from `architecture.md` (`SEED`, `LAYER_SIZES`, `LEARNING_RATE`, `BATCH_SIZE`, `EPOCHS`, `TEST_SIZE`, `EPS`) and `rng = onp.random.default_rng(SEED)`
- [x] **Verify:** the cells run without import errors

## Phase 1. Data

- [x] Load Digits; print `X.shape`, `y.shape` and the pixel range (FR1.1)
- [x] Normalize `X / 16` and print the new range (FR1.2)
- [x] Stratified train/test split with `TEST_SIZE` and `SEED` (FR1.3)
- [x] Implement `one_hot(y, n_classes)`, including the out-of-range label check (FR1.4, FR7)
- [x] Build `Y_train` and `Y_test`; print all shapes (FR1.5)
- [x] **Verify:** shapes match acceptance criterion A1; every one-hot row sums to 1 and `argmax(Y) == y`; per-class test counts are 20 % of each class (±1)

## Phase 2. Model

- [x] Implement `init_params(layer_sizes, rng)` with He initialization and zero biases, including the layer-size checks (FR2.1, FR7)
- [x] Print the shape of every `W` and `b` and the total number of parameters (expected 2,410); check that two initializations with the same seed are identical (FR2.1)
- [x] Implement `relu(Z)` and the stable `softmax(Z)` (FR2.2, FR2.3, FR2.5)
- [x] Implement `forward(params, X)` as a loop over layers, including the input-size and layer-chain checks (FR2.4, FR7)
- [x] **Verify:** on a random input of shape `(5, 64)`, `P` has shape `(5, 10)`, values in [0, 1] and rows summing to 1; `softmax` on logits of ±1000 is finite with no warning (A2)

## Phase 3. Loss and gradients

- [x] Implement `cross_entropy(params, X, Y)` with `autograd.numpy` and clipping, including the `Y`/`P` shape check (FR3.1, FR3.2, FR7)
- [x] Check that the loss is finite when a predicted probability is exactly 0 (FR3.2)
- [x] Compute the initial loss on the training set and compare it with `ln(10) ≈ 2.30` (FR3.3, A3)
- [x] Define `loss_grad = grad(cross_entropy, 0)`; explain in Markdown what is differentiated, with respect to what, and what stays constant (FR4.1)
- [x] Compute the gradient on a mini-batch; print the shape of each `dW`, `db`; check finite and not all zero (FR4.2, FR4.3)
- [x] Finite-difference check on one weight entry: relative error < 1e-4 (FR4.4)
- [x] **Verify:** acceptance criteria A3 and A4

## Phase 4. Training

- [x] Implement `accuracy(params, X, y)`
- [x] Implement `sgd_update(params, grads, lr)` without in-place changes (FR5.2)
- [x] Implement `iterate_minibatches(X, Y, batch_size, rng)`: shuffle, keep the last smaller batch, raise on empty data (FR5.1, FR7)
- [x] Check that one epoch of mini-batches covers every sample exactly once, and that two epochs give different orders (FR5.1)
- [x] Sanity check: 20 SGD steps on a single mini-batch make its loss go down
- [x] Implement `train(...)` with hyperparameter checks, `X`/`Y` row check, per-epoch `history`, one printed line per epoch and the NaN/inf stop (FR5.1–FR5.4, FR7)
- [x] Run training with the configured hyperparameters from freshly initialized parameters
- [x] **Verify:** the training loss goes down (A5, FR5.5); re-running the notebook gives the same numbers (A9, FR5.6). If not, check the loss sign, the learning rate and the normalization before changing anything else

## Phase 5. Evaluation and visualization

- [x] Print the final test accuracy as a percentage (FR6.1)
- [x] Implement `plot_history(history)`: loss and accuracy subplots, train vs. test, titles, labels, legends (FR6.2)
- [x] Implement `plot_predictions(params, X, y, n_images)`: grid of 8×8 test images titled `pred / true`, wrong ones in red (FR6.3)
- [x] Write a short Markdown cell interpreting the results (final accuracy, shape of the curves, which digits are confused)
- [x] **Verify:** test accuracy ≥ 90 % (A6); plots and grid render inline (A7)

## Phase 6. Robustness and final review

- [x] Error-handling demo cell: one `try/except` per row of the FR7 table (except the NaN/inf safeguard), printing the message
- [x] **Verify:** every FR7 case (except the NaN/inf safeguard) prints its clear message, with no traceback (A8)
- [x] "Restart Kernel and Run All": the notebook runs top to bottom with no errors or warnings
- [x] Review comments, Markdown cells and naming; remove dead code
- [x] Check that `spec.md`, `architecture.md` and `tasks.md` match the final code; record any change in the changelogs (A10)
- [x] Go through the acceptance criteria in `spec.md` one by one
- [x] Inform the user that the development process has been completed

---

## Implementation notes

Record here any decision, problem or change of plan found while implementing (with the task it relates to). Changes to requirements or design must also be updated in `spec.md` / `architecture.md`.

| Task | Note |
| ---- | ---- |
| Phase 1, `one_hot` | Also rejects non-integer labels (same "must be integers" message, showing the dtype). Without it, a float label like 2.5 silently gives an all-zero row. Not a separate FR7 row and not part of the Phase 6 demo. |
| Phase 6, error-handling demo | The NaN/inf check stays in `train` as a safeguard but is not triggered in the demo (`spec.md` 1.2): clipping keeps the loss ≤ ~27.6, and forcing NaN would need a huge learning rate (NumPy overflow warnings) or artificial NaN weights. |

---

## Changelog

| Version | Change                                                                                  |
| ------- | --------------------------------------------------------------------------------------- |
| 1.0     | Initial task list.                                                                      |
| 1.1     | FR references updated to `spec.md` 1.1; added checks for seeded initialization, softmax stability, zero probabilities, class proportions and epoch coverage. |
| 1.2     | Phase 6 demo and verify tasks exclude the NaN/inf safeguard, following `spec.md` 1.2. |
