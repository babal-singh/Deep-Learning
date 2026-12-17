# Project specification

## Objective

Build a static web page that loads a neural-network **training log** (CSV, one row per epoch), plots the learning curves, summarises the run and automatically flags common training anomalies.

## CSV format

The CSV file must contain these columns:

| Column       | Description                         | Accepted values                                  |
| ------------ | ----------------------------------- | ------------------------------------------------ |
| `epoch`      | Epoch number                        | Integer ≥ 0, strictly increasing row by row      |
| `train_loss` | Training loss at the end of epoch   | Number ≥ 0, or `NaN` / `Infinity` (see below)   |
| `val_loss`   | Validation loss at the end of epoch | Number ≥ 0, or `NaN` / `Infinity` (see below)    |
| `train_acc`  | Training accuracy                   | Number in [0, 1] (fraction) or [0, 100] (percent) |
| `val_acc`    | Validation accuracy                 | Number in [0, 1] (fraction) or [0, 100] (percent) |

Example of valid content:

```csv
epoch,train_loss,val_loss,train_acc,val_acc
1,2.302,2.298,0.112,0.108
2,1.845,1.902,0.341,0.322
3,1.412,1.533,0.502,0.471
4,1.103,1.274,0.618,0.570
5,0.902,1.121,0.689,0.624
```

### Parsing rules

- Separator: comma. Decimal mark: dot. The first non-empty line is the header.
- Header names are trimmed and **case-sensitive**. Column order is free. Extra columns (e.g. `lr`) are ignored.
- Blank lines are ignored. Windows line endings (`\r\n`) and a UTF-8 BOM are supported.
- Quoted fields are **not** supported (training logs do not need them).
- Non-finite tokens `NaN`, `nan`, `Inf`, `inf`, `Infinity` are accepted **only in the loss columns**. They are stored as `NaN` / `Infinity` and trigger the divergence rule. Any other non-numeric value is a format error.
- An empty cell is a format error in any column. Logs exported with pandas must use `to_csv(..., na_rep="NaN")`.
- Accuracy scale: if every value in both accuracy columns is ≤ 1, values are fractions. If any value is > 1 and all are ≤ 100, values are percentages and are divided by 100. 
- At least **2 data rows** are required.

## Main features

1. **Data loading.** On page load, the bundled sample log (`data.js`) is displayed. The user can select a CSV file from their computer. Loading a new file replaces the whole view (table, charts, summary, anomalies).
2. **Data table.** All epochs are shown in an HTML table with headers. Losses are rounded to 4 decimals; accuracies are shown as percentages with 1 decimal.
3. **Charts.** Two line charts built with Chart.js:
   - Loss chart: `train_loss` vs. `val_loss`.
   - Accuracy chart: `train_acc` vs. `val_acc`.
   - The x-axis shows epochs. Each chart has a title, axis labels and a legend. Non-finite values are drawn as gaps.
4. **Summary panel** (definitions below).
5. **Anomaly detection** with short text messages (rules below).
6. **Error handling.** An invalid file shows a clear message and never crashes the page.

## Summary panel

| Value                    | Definition                                                                 |
| ------------------------ | -------------------------------------------------------------------------- |
| Total epochs             | Number of data rows                                                        |
| Best validation loss     | Minimum finite `val_loss`, plus the epoch where it occurs (earliest if tied) |
| Best validation accuracy | Maximum `val_acc`, plus the epoch where it occurs (earliest if tied)       |
| Final loss gap           | `val_loss − train_loss` at the last epoch                                  |
| Final accuracy gap       | `train_acc − val_acc` at the last epoch, in percentage points              |

The final accuracy gap is highlighted when it exceeds `GAP_WARN` (a large gap suggests overfitting). If the last epoch has a non-finite loss, the final loss gap is shown as "n/a".

## Anomaly detection

All thresholds are named constants at the top of `app.js`. Changing a value requires updating this table.

| Constant              | Default | Meaning                                                  |
| --------------------- | ------- | -------------------------------------------------------- |
| `GAP_WARN`            | 0.10    | Accuracy gap (fraction) above which the gap is highlighted |
| `DIVERGE_FACTOR`      | 10      | Loss above this multiple of its first-row value = divergence |
| `OVERFIT_WINDOW`      | 5       | Number of final epochs used for trend detection          |
| `OVERFIT_MARGIN`      | 1.05    | Final `val_loss` must exceed best `val_loss` by this factor |
| `UNDERFIT_ACC`        | 0.70    | Final `train_acc` below this = underfitting              |
| `UNDERFIT_LOSS_RATIO` | 0.80    | Final loss ≥ this fraction of its epoch-1 value = "stayed high" |
| `PLATEAU_WINDOW`      | 10      | Number of final epochs checked for a plateau             |
| `PLATEAU_TOL`         | 0.01    | Relative range of `val_loss` below this = plateau        |

**Slope** = least-squares slope of the values against the epoch number.

| Anomaly      | Severity | Rule                                                                                                                                                       |
| ------------ | -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Divergence   | error    | Any loss value is non-finite, **or** any loss exceeds `DIVERGE_FACTOR` × its epoch-1 value. When detected, the other rules are skipped.                     |
| Overfitting  | warning  | Over the last `OVERFIT_WINDOW` epochs, slope(`val_loss`) > 0 **and** slope(`train_loss`) < 0, **and** final `val_loss` > `OVERFIT_MARGIN` × best `val_loss`. |
| Underfitting | warning  | Final `train_acc` < `UNDERFIT_ACC`, **or** both final losses ≥ `UNDERFIT_LOSS_RATIO` × their epoch-1 values.                                                |
| Plateau      | info     | Over the last `PLATEAU_WINDOW` epochs, (max − min) / mean of `val_loss` < `PLATEAU_TOL`.                                                                    |
| None         | ok       | No rule triggered: "No anomalies detected."                                                                                                                 |

- Several anomalies can be shown at the same time (except after divergence).
- If the log has fewer epochs than a rule's window, show an info note instead, e.g. *"Not enough epochs to evaluate a plateau (needs ≥ 10)."*
- Each message is one or two sentences: the anomaly, the evidence (epochs and values) and a hint. Example:
  > **Overfitting:** validation loss rose from 0.41 to 0.52 over epochs 16–20 while training loss kept falling. Consider early stopping (best epoch: 14).

## Error handling

Validation stops at the **first** error and reports it. Expected messages:

| Situation                       | Message (example)                                                   |
| ------------------------------- | ------------------------------------------------------------------- |
| Not a `.csv` file               | "Please select a .csv file."                                        |
| Empty file                      | "The file is empty."                                                |
| Header but no data              | "The file has a header but no data rows."                           |
| Fewer than 2 data rows          | "At least 2 epochs are needed to plot curves."                      |
| Missing columns                 | "Missing required column(s): train_acc, val_acc."                   |
| Wrong number of fields          | "Row 7 has 4 values, expected 5."                                   |
| Non-numeric value               | "Row 12, column val_acc: 'abc' is not a number."                    |
| Non-finite token outside a loss | "Row 3, column train_acc: NaN is only allowed in loss columns."     |
| Bad epoch                       | "Row 5: epoch must be an integer greater than the previous one (got 3 after 4)." |
| Negative loss                   | "Row 9, column train_loss: loss cannot be negative (-0.2)."         |
| Accuracy out of range           | "Row 9, column val_acc: 140 is outside the accepted range."         |
| File cannot be read             | "The file could not be read."                                       |
| Empty value                     | "Row 4, column val_loss: value is empty."                           |

On error, the table, charts, summary and anomalies are cleared. Nothing is partially rendered, and no uncaught exception reaches the console.

## Requirements

- Works in a modern web browser by opening `html/index.html` directly (no local server).
- No backend.
- HTML, CSS and vanilla JavaScript only.
- Chart.js 4.x loaded from a CDN.
- Simple, readable and commented code.

## Acceptance criteria

The project is complete when:

- The sample log is displayed on page load with no anomalies reported.
- A valid CSV can be loaded and replaces the previous view.
- The table, both charts and the summary values are correct (summary checked by hand against `test-data/good.csv`).
- Each file in `test-data/` produces its expected result:

| File                  | Expected result                                |
| --------------------- | ---------------------------------------------- |
| `good.csv`            | Rendered, "No anomalies detected."             |
| `overfitting.csv`     | Rendered, overfitting warning                  |
| `underfitting.csv`    | Rendered, underfitting warning                 |
| `divergence.csv`      | Rendered, divergence error (contains `NaN`)    |
| `plateau.csv`         | Rendered, plateau info                         |
| `percent_acc.csv`     | Rendered, accuracies shown correctly as %      |
| `extra_columns.csv`   | Rendered, extra columns ignored                |
| `missing_column.csv`  | Error: missing column                          |
| `non_numeric.csv`     | Error: non-numeric value with row and column   |
| `bad_epoch.csv`       | Error: epoch not increasing                    |
| `empty.csv`           | Error: empty file                              |

- The code is organised as described in `architecture.md` and commented.

## AI implementation process

This project is implemented following the procedure defined in `reglesIA.md`.
Before generating code, the AI assistant must read `spec.md`, `architecture.md` and `tasks.md`.

The implementation must be done task by task. After each task:
mark it as done in `tasks.md`, inform the user and wait for confirmation before continuing.