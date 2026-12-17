---
name: spec
version: 1.3.0
description: Observable, testable behaviour for Phase B. Covers a baseline LSTM and three conservation-aware LSTMs (soft, hard and residual) for a water-reservoir mass balance, implemented in JAX/Flax.
---

# Specification — Phase B: Conservative LSTM with JAX

## 1. Objective

A conventional neural network that predicts the reservoir mass `m(t+1)` directly has no notion of the mass balance

$$ m(t+1) = m(t) + r(t) - q(t) - c(t), $$

so it can make predictions that imply **negative hidden consumption** `c(t) < 0`. That would mean water is being created, which is physically impossible.

This project measures what building the conservation law into the model buys over learning it from data alone. It compares four recurrent models trained under identical conditions:

| ID | Model | What the network outputs | How `m̂(t+1)` is obtained |
|---|---|---|---|
| **B** | Baseline (Option 1) | `m̂(t+1)` | directly |
| **S** | Soft constraint (Option 2) | `m̂(t+1)`, `ĉ(t)` | directly; a loss penalty encourages the balance |
| **H** | Hard constraint (Option 3) | `ĉ(t) ≥ 0` | `m(t) + r(t) − q(t) − ĉ(t)` |
| **R** | Residual correction (Option 4) | `ĉ(t) ≥ 0`, `δ(t)` | `m(t) + r(t) − q(t) − ĉ(t) + δ(t)` |

Model S is trained once for each λ ∈ {0.1, 1, 10}, giving **six trained configurations** in total: B, S(0.1), S(1), S(10), H and R.

**Deliverable:** the completed notebook `A1_Phase_B_Individual_Exercise.ipynb`. It must run top to bottom and contain the synthetic data generator, all models, the training runs, the test-set metrics, the plots, a low-data ablation and written answers to the five reflection questions in §9.

## 2. Constraints

- **Built by hand:** the data generator, the train/test split, normalization, the mini-batch training loop, the loss functions, the metrics and the ablation loop.
- **Allowed:** `jax`, `jax.numpy`, `flax.linen` (including `nn.LSTMCell`, `nn.RNN` and `nn.Dense`), `optax`, `numpy` and `matplotlib`, plus `time` from the standard library.
- **Forbidden:**
  - other deep-learning frameworks (PyTorch, TensorFlow, Keras);
  - `scikit-learn` or similar for splitting, scaling or metrics;
  - Python's global random state, or `numpy.random`, for any randomness that affects results.
- **Information rule:** the true hidden consumption `C` is **never** used as a model input or as a supervision target. It may only be used for diagnostics: comparison plots and any reported `ĉ` vs. `C` error.
- **Physics in raw units:** wherever the mass balance is evaluated (the reconstruction in H and R, the physics loss in S and the physical-error metric), it uses the **unnormalized** `m`, `r` and `q`.
- **Identical training conditions:** all six configurations share the same hidden size, optimizer, learning rate, number of epochs, batch size and training data.

## 3. Data and inputs

### 3.1 Data produced by the simulator

| Name | Shape | Content | Units / range | Used as |
|---|---|---|---|---|
| `X` | `(N_SEQ, T, 6)` | `[m, r, q, temp, hour_norm, day_year_norm]` in that order | raw physical units; the last two lie in `[0, 1)` | model input (after normalization) |
| `Y` | `(N_SEQ, T)` | `m(t+1)` | raw mass units | training target / evaluation |
| `C` | `(N_SEQ, T)` | true `c(t)` | `≥ 0` | diagnostics only |

Generating rules (one draw per *sequence* or per *step*, as stated):

| Quantity | Rule |
|---|---|
| `hour(t)` | `t mod 24`, where `t = 0 … T−1`; `hour_norm = hour / 24` |
| `day_year(t)` | `(d0 + floor(t / 24)) mod 365`, with an integer start day `d0 ~ U{0, …, 364}` drawn per sequence; `day_year_norm = day_year / 365` |
| `r(t)` | `~ U[R_LOW, R_HIGH]`, i.i.d. per step |
| `q(t)` | `~ U[Q_LOW, Q_HIGH]`, i.i.d. per step |
| `temp(t)` | `20 + 8·sin(2π(hour(t) − 6)/24) + offset_seq + noise_T(t)`, with `offset_seq ~ N(0, TEMP_OFFSET_STD²)` per sequence and `noise_T ~ N(0, TEMP_NOISE_STD²)` per step |
| `hour_profile(t)` | `0.5·(1 + sin(2π(hour(t) − 8)/24))` |
| `c(t)` | `max(0, C0 + ALPHA·(temp(t) − mean(temp)) + BETA·hour_profile(t) + noise_c(t))`, with `noise_c ~ N(0, C_NOISE_STD²)` per step. `mean(temp)` is the mean over the whole generated `temp` array |
| `m(0)` | `100 + U[0, 10]`, per sequence |
| `m(t+1)` | `m(t) + r(t) − q(t) − c(t)` |

### 3.2 Configurable parameters

Each parameter is defined **exactly once**, in a single configuration cell near the top of the notebook. No other cell hard-codes these values.

| Parameter | Value | Source |
|---|---|---|
| `SEED` | 42 | notebook |
| `N_SEQ` | 400 | notebook |
| `T` | 480 | notebook |
| `N_TRAIN` | 300 (the test set is the remaining 100) | notebook |
| `R_LOW`, `R_HIGH` | 2.0, 4.2 | user (the notebook suggests 3.5; raised so that the mass stays positive, see §10) |
| `Q_LOW`, `Q_HIGH` | 1.0, 2.0 | notebook |
| `C0`, `ALPHA`, `BETA` | 1.0, 0.05, 1.2 | notebook |
| `TEMP_OFFSET_STD` | 0.5 | user-approved (lowered from 2.0 so the mass stays positive, see §10.6) |
| `TEMP_NOISE_STD` | 0.5 | user-approved |
| `C_NOISE_STD` | 0.05 | user-approved |
| `HIDDEN_SIZE` | 32 | notebook |
| `LEARNING_RATE` | 1e-2 (Adam) | notebook |
| `EPOCHS` | 300 | notebook |
| `BATCH_SIZE` | 32 | notebook |
| `LAMBDAS` | (0.1, 1.0, 10.0) | user |
| `ABLATION_SIZES` | (25, 50, 100, 200, 300) | user |
| `ABLATION_LAMBDA` | 1.0 (the λ that represents model S in the ablation) | user-approved |

## 4. Outputs

| ID | Output |
|---|---|
| O1 | Printed shapes of `X`, `Y` and `C`, and of the train/test splits |
| O2 | Sanity-check figure for one generated sequence: two stacked panels sharing the time axis, with `m(t+1)` on top and `r`, `q` and `c` below (no second y-axis) |
| O3 | One figure with the per-epoch training-loss curves of all six configurations on a log-scale y axis |
| O4 | Printed metrics table on the test set, with one row per configuration and columns MSE, MAE, physical error and training time (s) |
| O5 | Figure for one test sequence showing the true `m(t+1)` against each configuration's `m̂(t+1)`, plus a second panel with each configuration's error `m̂(t+1) − m(t+1)` |
| O6 | Figure for the same test sequence showing the true `C` against `ĉ(t)` for S (each λ), H and R |
| O7 | Ablation figure: test MSE against training-set size (log-scale x and y axes), one line per model (B, S(λ=1.0), H, R) |
| O8 | Printed ablation table: model × training-set size → test MSE and physical error |
| O9 | Markdown answers to the five reflection questions in §9, each citing O4–O8 |

## 5. Functional requirements

### FR1 — Data generation
- **FR1.1** Given `SEED`, `N_SEQ` and `T`, generation returns `X` of shape `(N_SEQ, T, 6)`, and `Y` and `C` of shape `(N_SEQ, T)`, all as float32.
- **FR1.2** Every element of `C` is `≥ 0`.
- **FR1.3** For every sequence and every `t < T−1`, `X[:, t+1, 0] == Y[:, t]`. In other words, the next input mass is the previous target (absolute tolerance 1e-4).
- **FR1.4** For every element, `|X[...,0] + X[...,1] − X[...,2] − C − Y| ≤ 1e-4`. This is the mass balance, which holds exactly in the generated data.
- **FR1.5** Every element of `X[...,1]` (r) lies in `[R_LOW, R_HIGH]`, every element of `X[...,2]` (q) in `[Q_LOW, Q_HIGH]`, and every element of `X[...,4]` and `X[...,5]` in `[0, 1)`.
- **FR1.6** `X[:, 0, 0]` (the initial mass) lies in `[100, 110]` for every sequence.
- **FR1.7** Generating twice with the same `SEED` gives bit-identical `X`, `Y` and `C`.
- **FR1.8** The reservoir mass is strictly positive everywhere: every element of `X[...,0]` and `Y` is `> 0`.

### FR2 — Split and normalization
- **FR2.1** The first `N_TRAIN` sequences form the training split and the remaining `N_SEQ − N_TRAIN` the test split. The split is by sequence, so no sequence appears in both.
- **FR2.2** The normalization mean and standard deviation are per feature (shape `(6,)`) and come from the training split only.
- **FR2.3** After normalization, each feature of the training input has a mean within 1e-3 of 0 and a standard deviation within 1e-3 of 1.
- **FR2.4** The raw (unnormalized) `m`, `r` and `q` for both splits remain available, unchanged, for physics computations.

### FR3 — Baseline model (B)
- **FR3.1** Given a normalized input of shape `(batch, T, 6)`, B returns `m̂(t+1)` of shape `(batch, T)`.
- **FR3.2** B is trained on MSE between `m̂(t+1)` and `Y`.

### FR4 — Soft-constraint model (S)
- **FR4.1** Given a normalized input of shape `(batch, T, 6)`, S returns `m̂(t+1)` and `ĉ(t)`, each of shape `(batch, T)`.
- **FR4.2** S is trained on `L = mean((m̂ − Y)²) + λ · mean((m̂ − m − r + q + ĉ)²)`, using raw `m`, `r` and `q`.
- **FR4.3** S is trained once for each λ in `LAMBDAS`, each time from the same initial parameters, and every run is reported separately.

### FR5 — Hard-constraint model (H)
- **FR5.1** Given a normalized input of shape `(batch, T, 6)` and raw `m`, `r`, `q` of shape `(batch, T)`, H returns `m̂(t+1)` and `ĉ(t)`, each of shape `(batch, T)`.
- **FR5.2** `ĉ(t) ≥ 0` for every element. This holds by construction, whatever the parameter values. Physically, consumption is strictly positive (there is always some evaporation or leakage), which motivates a strictly positive activation. In float32, though, the guarantee the code gives is `≥ 0`.
- **FR5.3** `|m̂(t+1) − (m + r − q − ĉ)| ≤ 1e-4` for every element (the balance holds exactly).
- **FR5.4** H is trained on MSE between the reconstructed `m̂(t+1)` and `Y`. It is never trained against `C`.

### FR6 — Residual-correction model (R)
- **FR6.1** Given the same inputs as H, R returns `m̂(t+1)`, `ĉ(t)` and `δ(t)`, each of shape `(batch, T)`.
- **FR6.2** `ĉ(t) ≥ 0` for every element (same reasoning as FR5.2), while `δ(t)` is unconstrained.
- **FR6.3** `|m̂(t+1) − (m + r − q − ĉ + δ)| ≤ 1e-4` for every element.
- **FR6.4** R is trained on MSE between the reconstructed `m̂(t+1)` and `Y`.
- **FR6.5** The mean `|δ(t)|` on the test set is reported next to R's metrics.

### FR7 — Training
- **FR7.1** Training uses mini-batches of `BATCH_SIZE` sequences. At the start of every epoch the sequence order is reshuffled with a fresh, split PRNG key.
- **FR7.2** When the number of training sequences is not a multiple of `BATCH_SIZE`, the last, smaller batch is **kept**. Every training sequence is therefore seen exactly once per epoch.
- **FR7.3** The parameter-update step is JIT-compiled.
- **FR7.4** Each run records one loss value per epoch: the mean of that epoch's batch losses (the optimized objective). It returns `EPOCHS` values.
- **FR7.5** Each run's wall-clock training time is measured from the start of the first epoch until the final parameters are computed. The measurement includes JIT compilation and waits for asynchronous computation to finish.
- **FR7.6** The training loss of every configuration at the last epoch is lower than at the first epoch.

### FR8 — Evaluation
- **FR8.1** All metrics are computed on the test split, over all test sequences and timesteps:
  - MSE = `mean((m̂ − Y)²)`
  - MAE = `mean(|m̂ − Y|)`
  - Physical error = `mean(max(0, −(m + r − q − m̂)))`, using raw `m`, `r` and `q`.
- **FR8.2** The physical error of H is exactly `0.0`.
- **FR8.3** The physical error of each configuration is `≥ 0`.
- **FR8.4** The metrics table (O4) has exactly six rows, in this order: B, S(0.1), S(1.0), S(10.0), H, R.
- **FR8.5** Plots O5 and O6 use the same test sequence, which is chosen by a fixed index (not randomly).

### FR9 — Low-data ablation
- **FR9.1** For each size `n` in `ABLATION_SIZES`, models B, S(`ABLATION_LAMBDA`), H and R are each trained on the first `n` training sequences. That gives 20 runs.
- **FR9.2** Every ablation run uses the same `HIDDEN_SIZE`, `LEARNING_RATE`, `EPOCHS` and `BATCH_SIZE` as the main runs, and is evaluated on the full, unchanged test split.
- **FR9.3** The normalization statistics stay those of the full `N_TRAIN` training split for every ablation size, so only the amount of training data changes.
- **FR9.4** The ablation outputs O7 and O8 are produced, and H's physical error is `0.0` at every size.

### FR10 — Reproducibility
- **FR10.1** All randomness (data, initialization, shuffling) comes from a single root `PRNGKey(SEED)`. Keys are split and never reused.
- **FR10.2** Running the notebook from a fresh kernel reproduces the metrics table (O4) and ablation table (O8) of an earlier execution to every printed decimal.

## 6. Error handling

| Situation | Where detected | Exception / response | Example message |
|---|---|---|---|
| `N_SEQ ≤ 0` or `T ≤ 1` | data generation | `ValueError` | `"n_seq must be > 0 and T > 1, got n_seq=0, T=480"` |
| `N_TRAIN` not in `[1, N_SEQ−1]` | split | `ValueError` | `"n_train must be in [1, 399], got 400"` |
| A training feature has standard deviation 0 | normalization | `ValueError` | `"feature 2 has zero std on the training split"` |
| Input array has the wrong rank or feature count | model call | `ValueError` | `"expected xs of shape (batch, T, 6), got (32, 480)"` |
| Raw `m`, `r`, `q` shape differs from `xs[..., 0]` | H / R model call | `ValueError` | `"m_phys shape (32, 479) != (32, 480)"` |
| `λ < 0` | S loss setup | `ValueError` | `"lambda must be >= 0, got -1.0"` |
| Loss becomes NaN or inf during training | training loop (checked once per epoch) | `FloatingPointError`; training stops | `"non-finite loss at epoch 57 (model=S, lambda=10.0)"` |
| Prediction and target shapes differ | metrics | `ValueError` | `"m_pred shape (100, 480) != y shape (100, 479)"` |
| Ablation size `n` not in `[1, N_TRAIN]` | ablation | `ValueError` | `"ablation size 500 exceeds N_TRAIN=300"` |

## 7. Non-functional requirements

- **NFR1 — Environment:** Python 3 with `jax[cpu]`, `flax`, `optax`, `numpy` and `matplotlib`, running on CPU. The first code cell prints the JAX version and the devices.
- **NFR2 — Precision:** all arrays are float32, JAX's default. No 64-bit mode is enabled.
- **NFR3 — Performance:** there is no runtime target. Training times are measured and reported (FR7.5). The full notebook runs 26 trainings (6 main + 20 ablation).
- **NFR4 — Reproducibility:** see FR10. The notebook runs top to bottom from a fresh kernel with no manual steps.
- **NFR5 — Documentation:** each implemented section has a short markdown cell explaining what it does. Each function has a docstring stating its input/output shapes. Comments explain *why*, not *what*.
- **NFR6 — Notebook structure:** the existing section headings and order of `A1_Phase_B_Individual_Exercise.ipynb` are kept. New code goes into the provided cells or directly after them.

## 8. Acceptance criteria

| ID | Pass/fail check | Covers |
|---|---|---|
| A1 | The setup cell runs and prints the JAX version and devices | NFR1 |
| A2 | Generated shapes and dtypes match FR1.1; the checks for FR1.2–FR1.6 and FR1.8 all pass when run as assertions | FR1.1–FR1.6, FR1.8 |
| A3 | Re-generating with `SEED` gives arrays identical to the first generation | FR1.7, FR10.1 |
| A4 | The sanity plot (O2) is shown, and `m` evolves as a smooth sum of flows | FR1, O2 |
| A5 | The split is by sequence, the normalization stats come from the training split only, and the FR2.3 tolerances pass | FR2.1–FR2.4 |
| A6 | Each model returns outputs of the shapes in FR3.1 / FR4.1 / FR5.1 / FR6.1 on a dummy batch | FR3.1, FR4.1, FR5.1, FR6.1 |
| A7 | On a randomly initialized H and R, the positivity and balance checks (FR5.2, FR5.3, FR6.2, FR6.3) pass as assertions | FR5.2, FR5.3, FR6.2, FR6.3 |
| A8 | No cell passes `C` (or any slice of it) to a model's input or loss, which can be checked by searching the notebook | §2 information rule, FR5.4 |
| A9 | All six configurations train with identical hyperparameters. Each returns `EPOCHS` finite losses, and its last loss is below its first | FR3.2, FR4.2, FR4.3, FR5.4, FR6.4, FR7.1–FR7.6 |
| A10 | The loss-curve figure (O3) shows six labelled curves on a log y axis | FR7.4, O3 |
| A11 | The metrics table (O4) has six rows in the order of FR8.4; H's physical error prints as `0.0`; every physical error is ≥ 0; R's mean `|δ|` is shown | FR6.5, FR8.1–FR8.4 |
| A12 | O5 and O6 are shown for the same fixed test sequence | FR8.5, O5, O6 |
| A13 | The ablation runs 20 trainings and produces O7 and O8; H's physical error is `0.0` at every size | FR9.1–FR9.4 |
| A14 | A run from a fresh kernel reproduces the O4 and O8 values of an earlier, separate execution exactly | FR10.2, NFR4 |
| A15 | Each row of the error-handling table (§6) is triggered at least once in a demo cell, and the expected exception type is raised | §6 |
| A16 | All five reflection questions are answered; Q1–Q3 and Q5 reference at least one output from O4–O8. Q4 (other application domains) is conceptual and needs no reference | O9 |
| A17 | `spec.md`, `architecture.md` and `tasks.md` match the final notebook: names, values, shapes and section mapping are all consistent | all |

## 9. Implementation process

Implementation follows `aiRules.md`: **one task from `tasks.md` at a time**, each task explained, implemented, verified and confirmed before moving on.

## 10. Resolved decisions

1. **Inflow range.** With the notebook's suggested `R_HIGH = 3.5`, the mean of `r − q` is 1.25 while the mean of `c` is about `C0 + BETA·0.5 = 1.6`. That is a net drift of −0.35 per step, which takes `m` from about 105 to about −60 over 480 steps. A reservoir mass can't be negative, so `R_HIGH` is set to 4.2. This makes the mean of `r − q` about 1.6 and the drift about 0. FR1.8 checks that the mass stays positive.
2. **Noise standard deviations.** `TEMP_OFFSET_STD = 0.5` (originally 2.0, see §10.6), `TEMP_NOISE_STD = 0.5` and `C_NOISE_STD = 0.05`, approved by the user.
3. **Ablation λ.** `ABLATION_LAMBDA = 1.0`, approved by the user.
4. **Positivity of `ĉ`.** FR5.2 and FR6.2 require `ĉ ≥ 0` rather than `> 0`. In float32, `softplus` rounds to exactly 0 for inputs below about −104, so `≥ 0` is the guarantee the code actually provides, and it matches FR1.2. The physical expectation `c > 0` remains the reason for using a strictly positive activation. Approved by the user.
5. **Partial batches.** The last partial batch is kept (FR7.2), and the ablation normalizes with the full training split's statistics (FR9.3). Both were approved by the user.
6. **Per-sequence drift.** §10.1 balances inflow and consumption only on average. The per-sequence temperature offset shifts `c` by `ALPHA · offset_seq` at every step, so it acts as a drift for that sequence. With `TEMP_OFFSET_STD = 2.0`, 7 of the 400 sequences drained below zero (minimum `m` = −36.4; the correlation between a sequence's mean temperature and its drift was −0.945), which broke FR1.8. With `TEMP_OFFSET_STD = 0.5`, the worst-case drift over 400 sequences is about 3σ · 0.5 · 0.05 · 480 ≈ 36, plus about 45 from the random walk, which stays below the starting mass of about 105. Approved by the user.

## Changelog

| Version | Date | Change |
|---|---|---|
| 0.1.0 | 2026-11-28 | Initial draft: four models (B, S×3 λ, H, R), low-data ablation over 4 models × 5 sizes, open points listed in §10 |
| 1.0.0 | 2026-11-28 | `R_HIGH` 3.5 → 4.2 so the mass stays positive; added FR1.8 (mass > 0) and added it to A2; noise stds, `ABLATION_LAMBDA` and the batching decisions confirmed; §10 rewritten as resolved decisions |
| 1.1.0 | 2026-11-28 | FR5.2 and FR6.2 changed from `ĉ > 0` to `ĉ ≥ 0` (float32 `softplus` underflow), with the physical rationale kept; added §10.4 |
| 1.1.1 | 2026-11-28 | §3.1: the start day `d0` is an integer, `U{0, …, 364}` (was the ambiguous `U[0, 365)`), approved by the user |
| 1.2.0 | 2026-11-28 | `TEMP_OFFSET_STD` 2.0 → 0.5: with 2.0, 7 of 400 sequences drained below zero and broke FR1.8; §10.2 updated, §10.6 added |
| 1.2.1 | 2026-11-28 | O2: two stacked panels sharing the time axis instead of a second y-axis, approved by the user |
| 1.2.2 | 2026-11-28 | O5: added an error panel `m̂ − m` below the main panel, approved by the user |
| 1.2.3 | 2026-11-28 | O7: log-scale y axis as well (MSEs span more than 200×), approved by the user |
| 1.3.0 | 2026-11-28 | Acceptance criteria revised by the user: FR10.2 and A14 need one fresh run reproducing an earlier, separate execution (not two fresh runs); A16 exempts Q4, which is conceptual |
