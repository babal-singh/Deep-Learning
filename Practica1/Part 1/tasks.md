# Project tasks

## Phase 1. Data and layout

- [x] Create `html/index.html` with all sections from `architecture.md` (file selector can stay as a placeholder)
- [x] Create `html/styles.css` with basic layout and readable typography
- [x] Create `html/data.js` with `SAMPLE_LOGS.default` (~15 epochs, healthy run) and `ACTIVE_SAMPLE`
- [x] Create `html/app.js` with the section skeleton and the entry point that renders the active sample on load
- [x] Implement `renderTable(data)`: headers, one row per epoch, losses to 4 decimals, accuracies as %
- [x] Show "No data to display" when the array is empty

## Phase 2. Charts

- [x] Load Chart.js 4.x from the CDN before `data.js` and `app.js`
- [x] Draw the loss chart: `train_loss` vs. `val_loss`, epochs on the x-axis
- [x] Draw the accuracy chart: `train_acc` vs. `val_acc`, epochs on the x-axis
- [x] Add titles, axis labels and legends
- [x] Destroy previous chart instances before redrawing
- [x] Convert non-finite values to `null` so they appear as gaps

## Phase 3. Summary panel

- [x] Implement `computeSummary(data)` as a pure function (total epochs, best val loss + epoch, best val acc + epoch, final loss gap, final accuracy gap)
- [x] Implement `renderSummary(summary)`
- [x] Highlight the accuracy gap when it exceeds `GAP_WARN`
- [x] Verify the values by hand against `SAMPLE_LOGS.default`

## Phase 4. Anomaly detection

- [x] Add the threshold constants from `spec.md` to the configuration section of `app.js`
- [x] Implement `slope(xs, ys)` (least squares)
- [x] Implement `detectDivergence(data)`
- [x] Implement `detectOverfitting(data)`
- [x] Implement `detectUnderfitting(data)`
- [x] Implement `detectPlateau(data)`
- [x] Implement `detectAnomalies(data)`: divergence skips the other rules, "not enough epochs" notes, "No anomalies detected" fallback
- [x] Implement `renderAnomalies(list)` with severity styles
- [x] Add `overfitting`, `underfitting`, `divergence` and `plateau` samples to `data.js`
- [x] Verify, by switching `ACTIVE_SAMPLE`, that each sample triggers its anomaly and `default` triggers none

## Phase 5. Robustness: manual CSV loading

- [x] Enable the file selector (`accept=".csv"`) and the current-source label
- [x] Read the file with `FileReader`; show a loading message; handle read errors
- [x] Implement `parseCSV(text)` (BOM, `\r\n`, blank lines)
- [x] Implement `validateLog(parsed)` with every check and message listed in `spec.md`
- [x] Implement accuracy scale detection (fraction vs. percent)
- [x] On success call `renderAll(data)`; on failure call `clearView()` and `showError(message)`
- [x] Wrap the file handler in a `try/catch` safety net with a generic message
- [x] Create the test files in `test-data/` listed in `architecture.md`
- [x] Load every test file and check the expected result table in `spec.md`

## Phase 6. Final review

- [x] Review comments and naming; remove dead code
- [x] Check the responsive layout on a narrow window
- [x] Go through the acceptance criteria in `spec.md` one by one
- [x] Inform the user that the development process has been completed