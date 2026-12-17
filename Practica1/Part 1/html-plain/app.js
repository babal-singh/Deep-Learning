// Training Log Viewer: application logic (plain version).
//
// This is a copy of html/app.js for the plain page. Only the look differs:
// the charts are black and grey, with a serif font and no animation, and the
// gap warning in the summary has no symbol. Sections 1 to 5 are identical.
//
// The file is organised in sections, in this order:
//   1. Configuration   thresholds used by the summary and the anomaly rules
//   2. Parsing         CSV text -> header and rows
//   3. Validation      header and rows -> validated data, or an error message
//   4. Statistics      summary values, trends and small helpers
//   5. Anomalies       detection rules
//   6. Rendering       everything that touches the page
//   7. Entry point     what runs when the page loads
//
// Sections 2 to 5 are pure functions: they never touch the page, so they can be
// tried from the browser console.

"use strict";

// =====================================================================
// 1. Configuration
// =====================================================================

// Thresholds of the summary and of the anomaly rules. They are documented in
// spec.md: changing a value here means updating the table there too.

const GAP_WARN = 0.10;            // accuracy gap (fraction) above which the gap is highlighted
const DIVERGE_FACTOR = 10;        // loss above this multiple of its first-row value = divergence
const OVERFIT_WINDOW = 5;         // number of final epochs used for trend detection
const OVERFIT_MARGIN = 1.05;      // final val_loss must exceed best val_loss by this factor
const UNDERFIT_ACC = 0.70;        // final train_acc below this = underfitting
const UNDERFIT_LOSS_RATIO = 0.80; // final loss >= this fraction of its first-row value = "stayed high"
const PLATEAU_WINDOW = 10;        // number of final epochs checked for a plateau
const PLATEAU_TOL = 0.01;         // relative range of val_loss below this = plateau

// =====================================================================
// 2. Parsing
// =====================================================================

// Split the text of a CSV file into a header and data rows. Every cell is a
// trimmed string: turning cells into numbers is the job of validateLog().
// A UTF-8 BOM, Windows line endings and blank lines are handled. Quoted fields
// are not supported. An empty file gives { header: [], rows: [] }.
function parseCSV(text) {
  // Some editors start a file with an invisible mark, the BOM (character code 0xFEFF).
  const content = text.charCodeAt(0) === 0xFEFF ? text.slice(1) : text;

  const lines = content
    .split(/\r\n|\n|\r/)                   // Windows, Unix and old Mac line endings
    .filter((line) => line.trim() !== ""); // blank lines are ignored

  const table = lines.map((line) => line.split(",").map((cell) => cell.trim()));
  return { header: table[0] || [], rows: table.slice(1) };
}

// =====================================================================
// 3. Validation
// =====================================================================

// Column names of the CSV format (see "CSV format" in spec.md).
const REQUIRED_COLUMNS = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc"];
const LOSS_COLUMNS = ["train_loss", "val_loss"];
const ACC_COLUMNS = ["train_acc", "val_acc"];

// Texts accepted in the loss columns for values that are not finite numbers.
const NAN_TOKENS = ["NaN", "nan"];
const INFINITY_TOKENS = ["Inf", "inf", "Infinity"];

// Result of a failed validation.
function invalid(error) {
  return { ok: false, error };
}

// Convert one cell to a number and check it against the rules of its column.
// previousEpoch is the epoch of the row above (null for the first row).
// Returns { value }, or { error } with the message to show.
function readCell(text, column, rowNumber, previousEpoch) {
  const where = `Row ${rowNumber}, column ${column}`;
  const isLoss = LOSS_COLUMNS.includes(column);

  if (text === "") return { error: `${where}: value is empty.` };

  // NaN and Infinity are accepted for a loss only: a diverged run logs them.
  if (NAN_TOKENS.includes(text) || INFINITY_TOKENS.includes(text)) {
    if (!isLoss) return { error: `${where}: ${text} is only allowed in loss columns.` };
    return { value: NAN_TOKENS.includes(text) ? NaN : Infinity };
  }

  const value = Number(text);
  if (!Number.isFinite(value)) return { error: `${where}: '${text}' is not a number.` };

  if (column === "epoch") {
    const smallestAllowed = previousEpoch === null ? 0 : previousEpoch + 1;
    if (!Number.isInteger(value) || value < smallestAllowed) {
      return {
        error: previousEpoch === null
          ? `Row ${rowNumber}: epoch must be an integer greater than or equal to 0 (got ${text}).`
          : `Row ${rowNumber}: epoch must be an integer greater than the previous one (got ${text} after ${previousEpoch}).`,
      };
    }
  }
  if (isLoss && value < 0) return { error: `${where}: loss cannot be negative (${text}).` };
  if (ACC_COLUMNS.includes(column) && (value < 0 || value > 100)) {
    return { error: `${where}: ${text} is outside the accepted range.` };
  }

  return { value };
}

// Check a parsed CSV against the format in spec.md and convert it to the data
// model. Returns { ok: true, data }, or { ok: false, error } with the message
// of the first problem found. It never throws.
function validateLog(parsed) {
  const { header, rows } = parsed;

  if (header.length === 0) return invalid("The file is empty.");
  if (rows.length === 0) return invalid("The file has a header but no data rows.");
  if (rows.length < 2) return invalid("At least 2 epochs are needed to plot curves.");

  const missing = REQUIRED_COLUMNS.filter((column) => !header.includes(column));
  if (missing.length > 0) return invalid(`Missing required column(s): ${missing.join(", ")}.`);

  const data = [];
  for (let i = 0; i < rows.length; i++) {
    const rowNumber = i + 1; // data rows are counted from 1; the header is not a row
    const cells = rows[i];

    if (cells.length !== header.length) {
      return invalid(`Row ${rowNumber} has ${cells.length} values, expected ${header.length}.`);
    }

    // Read the five required columns, wherever they are. Extra columns are ignored.
    const previousEpoch = i === 0 ? null : data[i - 1].epoch;
    const entry = {};
    for (const column of REQUIRED_COLUMNS) {
      const cell = readCell(cells[header.indexOf(column)], column, rowNumber, previousEpoch);
      if (cell.error) return invalid(cell.error);
      entry[column] = cell.value;
    }
    data.push(entry);
  }

  return { ok: true, data: toFractions(data) };
}

// Accuracy scale: when every accuracy is at most 1 the log already uses
// fractions. When any accuracy is above 1 the log is written in percent, so
// all of them are divided by 100.
function toFractions(data) {
  const isPercent = data.some((row) => ACC_COLUMNS.some((column) => row[column] > 1));
  if (!isPercent) return data;

  return data.map((row) => ({
    ...row,
    train_acc: removeFloatNoise(row.train_acc / 100),
    val_acc: removeFloatNoise(row.val_acc / 100),
  }));
}

// =====================================================================
// 4. Statistics
// =====================================================================

// ----- Small helpers -----

// Remove the floating-point noise left by arithmetic on decimals,
// e.g. 0.8 - 0.7 gives 0.10000000000000009 instead of 0.1.
function removeFloatNoise(value) {
  return Number(value.toFixed(10));
}

// Loss with 4 decimals, e.g. 0.529 -> "0.5290". NaN and Infinity keep their names.
function formatLoss(value) {
  return value.toFixed(4);
}

// Fraction shown as a percentage with 1 decimal, e.g. 0.839 -> "83.9%".
function formatPercent(fraction) {
  return (fraction * 100).toFixed(1) + "%";
}

// Difference between two fractions in percentage points, e.g. 0.05 -> "5.0 pp".
function formatPoints(fraction) {
  return (fraction * 100).toFixed(1) + " pp";
}

// Number for a message: at most 4 decimals and no trailing zeros, e.g. 0.4100 -> "0.41".
function formatNumber(value) {
  return String(Number(value.toFixed(4)));
}

// ----- Summary -----

// Summary of a run, as defined in the "Summary panel" table of spec.md.
// Returns { totalEpochs, bestValLoss, bestValAcc, finalLossGap, finalAccGap }.
// The two "best" fields are { value, epoch }. A value that cannot be computed is null.
function computeSummary(data) {
  // Strict comparisons (< and >) keep the earliest epoch when values are tied.
  let bestValLoss = null;
  let bestValAcc = null;
  for (const row of data) {
    // A non-finite loss (NaN, Infinity) can never be the best one.
    if (Number.isFinite(row.val_loss) && (bestValLoss === null || row.val_loss < bestValLoss.value)) {
      bestValLoss = { value: row.val_loss, epoch: row.epoch };
    }
    if (bestValAcc === null || row.val_acc > bestValAcc.value) {
      bestValAcc = { value: row.val_acc, epoch: row.epoch };
    }
  }

  const last = data[data.length - 1];
  const lastLossesAreFinite = Number.isFinite(last.train_loss) && Number.isFinite(last.val_loss);

  return {
    totalEpochs: data.length,
    bestValLoss,
    bestValAcc,
    finalLossGap: lastLossesAreFinite ? removeFloatNoise(last.val_loss - last.train_loss) : null,
    finalAccGap: removeFloatNoise(last.train_acc - last.val_acc),
  };
}

// ----- Trends -----

// Arithmetic mean of a list of numbers.
function mean(values) {
  let sum = 0;
  for (const value of values) sum += value;
  return sum / values.length;
}

// Least-squares slope of ys against xs: how much y changes, on average, when x
// grows by 1. Positive means rising, negative means falling.
function slope(xs, ys) {
  const meanX = mean(xs);
  const meanY = mean(ys);
  let numerator = 0;
  let denominator = 0;
  for (let i = 0; i < xs.length; i++) {
    numerator += (xs[i] - meanX) * (ys[i] - meanY);
    denominator += (xs[i] - meanX) ** 2;
  }
  // With a single point (or identical xs) there is no trend to measure.
  return denominator === 0 ? 0 : numerator / denominator;
}

// =====================================================================
// 5. Anomalies
// =====================================================================

// Each detector checks one rule of spec.md. It returns a finding
// { type, severity, message }, or null when the rule is not met.
// A message names the anomaly, gives the evidence (epochs and values) and a hint.

// How the two loss columns are called in the messages.
const LOSS_NAMES = { train_loss: "training loss", val_loss: "validation loss" };

// Divergence: a loss is NaN or Infinity, or it grew past DIVERGE_FACTOR times
// its first-row value. The first epoch where this happens is reported.
function detectDivergence(data) {
  const first = data[0];

  for (const row of data) {
    for (const column of LOSS_COLUMNS) {
      const value = row[column];
      let evidence = null;

      if (!Number.isFinite(value)) {
        evidence = `${LOSS_NAMES[column]} became ${value} at epoch ${row.epoch}`;
      } else if (value > DIVERGE_FACTOR * first[column]) {
        evidence = `${LOSS_NAMES[column]} reached ${formatNumber(value)} at epoch ${row.epoch}, ` +
          `more than ${DIVERGE_FACTOR}× its first value (${formatNumber(first[column])})`;
      }

      if (evidence) {
        return {
          type: "divergence",
          severity: "error",
          message: `Divergence: ${evidence}. Try a lower learning rate or gradient clipping.`,
        };
      }
    }
  }
  return null;
}

// Overfitting: over the last OVERFIT_WINDOW epochs validation loss trends up
// while training loss trends down, and the final validation loss is more than
// OVERFIT_MARGIN times its best value.
function detectOverfitting(data) {
  const recent = data.slice(-OVERFIT_WINDOW);
  const epochs = recent.map((row) => row.epoch);
  const valSlope = slope(epochs, recent.map((row) => row.val_loss));
  const trainSlope = slope(epochs, recent.map((row) => row.train_loss));

  const best = computeSummary(data).bestValLoss;
  const last = data[data.length - 1];

  if (valSlope > 0 && trainSlope < 0 && last.val_loss > OVERFIT_MARGIN * best.value) {
    return {
      type: "overfitting",
      severity: "warning",
      message: `Overfitting: validation loss rose from ${formatNumber(best.value)} to ${formatNumber(last.val_loss)} ` +
        `between epochs ${best.epoch} and ${last.epoch} while training loss kept falling. ` +
        `Consider early stopping (best epoch: ${best.epoch}).`,
    };
  }
  return null;
}

// Underfitting: the final training accuracy is below UNDERFIT_ACC, or both
// final losses are still at UNDERFIT_LOSS_RATIO or more of their first-row values.
function detectUnderfitting(data) {
  const first = data[0];
  const last = data[data.length - 1];

  const lowAccuracy = last.train_acc < UNDERFIT_ACC;
  const lossesStayedHigh =
    last.train_loss >= UNDERFIT_LOSS_RATIO * first.train_loss &&
    last.val_loss >= UNDERFIT_LOSS_RATIO * first.val_loss;
  if (!lowAccuracy && !lossesStayedHigh) return null;

  // The message lists whichever conditions were met.
  const evidence = [];
  if (lowAccuracy) {
    evidence.push(`training accuracy is only ${formatPercent(last.train_acc)} (below ${formatPercent(UNDERFIT_ACC)})`);
  }
  if (lossesStayedHigh) {
    evidence.push(
      `both losses are still at least ${formatPercent(UNDERFIT_LOSS_RATIO)} of their first values ` +
      `(training ${formatNumber(first.train_loss)} → ${formatNumber(last.train_loss)}, ` +
      `validation ${formatNumber(first.val_loss)} → ${formatNumber(last.val_loss)})`);
  }

  return {
    type: "underfitting",
    severity: "warning",
    message: `Underfitting: at epoch ${last.epoch}, ${evidence.join(" and ")}. ` +
      `Try a larger model, a higher learning rate or more epochs.`,
  };
}

// Plateau: over the last PLATEAU_WINDOW epochs validation loss barely moves.
// Its range (max - min), divided by its mean, is below PLATEAU_TOL.
function detectPlateau(data) {
  const recent = data.slice(-PLATEAU_WINDOW);
  const losses = recent.map((row) => row.val_loss);
  const lowest = Math.min(...losses);
  const highest = Math.max(...losses);

  if ((highest - lowest) / mean(losses) < PLATEAU_TOL) {
    // A very flat loss rounds to one number, so it is written only once.
    const range = formatNumber(lowest) === formatNumber(highest)
      ? `at ${formatNumber(lowest)}`
      : `between ${formatNumber(lowest)} and ${formatNumber(highest)}`;
    return {
      type: "plateau",
      severity: "info",
      message: `Plateau: validation loss stayed ${range} ` +
        `over epochs ${recent[0].epoch}–${recent[recent.length - 1].epoch}. ` +
        `More epochs are unlikely to help: try a lower learning rate or stop here.`,
    };
  }
  return null;
}

// Info note for a rule that needs more epochs than the log has.
function notEnoughEpochs(anomalyName, needed) {
  return {
    type: "note",
    severity: "info",
    message: `Not enough epochs to evaluate ${anomalyName} (needs ≥ ${needed}).`,
  };
}

// Run every rule on a log and return the list of findings: the rules that
// fired (or "No anomalies detected."), then a note for each rule that could not
// run because the log is too short.
function detectAnomalies(data) {
  // After a divergence the losses mean nothing, so the other rules are skipped.
  const divergence = detectDivergence(data);
  if (divergence) return [divergence];

  const results = []; // what each rule returned: a finding or null
  const notes = [];   // rules that could not run because the log is too short

  if (data.length >= OVERFIT_WINDOW) {
    results.push(detectOverfitting(data));
  } else {
    notes.push(notEnoughEpochs("overfitting", OVERFIT_WINDOW));
  }

  results.push(detectUnderfitting(data));

  if (data.length >= PLATEAU_WINDOW) {
    results.push(detectPlateau(data));
  } else {
    notes.push(notEnoughEpochs("a plateau", PLATEAU_WINDOW));
  }

  const findings = results.filter((result) => result !== null);
  if (findings.length === 0) {
    findings.push({ type: "none", severity: "ok", message: "No anomalies detected." });
  }
  return findings.concat(notes);
}

// =====================================================================
// 6. Rendering
// =====================================================================

// Create an element with optional text and CSS class.
// The text is set with textContent, so it is never interpreted as HTML.
function makeElement(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

// ----- Table -----

// Column titles of the data table, in display order.
const TABLE_HEADERS = ["Epoch", "Train loss", "Val loss", "Train acc", "Val acc"];

// Build the data table: a header row, then one row per epoch.
// An empty log shows a short message instead.
function renderTable(data) {
  const container = document.getElementById("table-container");
  container.replaceChildren(); // remove the previous table

  if (data.length === 0) {
    container.append(makeElement("p", "No data to display", "placeholder"));
    return;
  }

  const table = document.createElement("table");

  const headerRow = table.createTHead().insertRow();
  for (const title of TABLE_HEADERS) {
    headerRow.append(makeElement("th", title));
  }

  const body = table.createTBody();
  for (const row of data) {
    body.insertRow().append(
      makeElement("td", row.epoch),
      makeElement("td", formatLoss(row.train_loss)),
      makeElement("td", formatLoss(row.val_loss)),
      makeElement("td", formatPercent(row.train_acc)),
      makeElement("td", formatPercent(row.val_acc)),
    );
  }

  container.append(table);
}

// ----- Charts -----

// Line styles, the same pair in both charts. The plain page is drawn in black
// and grey, so the two lines are also told apart by their dash pattern and by
// the shape of their markers.
const TRAIN_LINE = { color: "#000000", dash: [], marker: "circle", markerFill: "#000000" };
const VAL_LINE = { color: "#666666", dash: [6, 4], marker: "rect", markerFill: "#ffffff" };

// Logs longer than this are drawn as plain lines: one marker per epoch would
// merge into a thick band.
const MAX_EPOCHS_WITH_MARKERS = 50;

// Draw one line chart: epochs on the x-axis, one line per series.
// series is a list of { label, line, values }. Returns the Chart.js chart.
function drawLineChart(canvasId, title, yLabel, epochs, series) {
  return new Chart(document.getElementById(canvasId), {
    type: "line",
    data: {
      labels: epochs,
      datasets: series.map((item) => ({
        label: item.label,
        // null is drawn as a gap, so NaN and Infinity cannot break the axis scale.
        data: item.values.map((value) => (Number.isFinite(value) ? value : null)),
        borderColor: item.line.color,
        borderDash: item.line.dash,
        borderWidth: 2,
        pointStyle: item.line.marker,
        pointRadius: epochs.length <= MAX_EPOCHS_WITH_MARKERS ? 4 : 0,
        pointBackgroundColor: item.line.markerFill,
        pointBorderColor: item.line.color,
      })),
    },
    options: {
      maintainAspectRatio: false, // fill the .chart-box instead of keeping a fixed shape
      animation: false, // the chart appears at once, like a picture
      locale: "en-US", // numbers with a decimal point, like in the table
      // Hovering anywhere over an epoch shows the values of both lines.
      interaction: { mode: "index", intersect: false },
      // Chart title, legend and tooltip heading. The legend shows the marker of
      // each line, since the two lines are not told apart by colour.
      plugins: {
        title: { display: true, text: title, font: { size: 15 } },
        legend: { labels: { usePointStyle: true, boxHeight: 8 } },
        tooltip: { callbacks: { title: (items) => "Epoch " + items[0].label } },
      },
      scales: {
        x: { title: { display: true, text: "Epoch" } },
        y: { title: { display: true, text: yLabel } },
      },
    },
  });
}

// The two charts currently on the page (null when there are none). They are
// kept so they can be destroyed before drawing again: otherwise Chart.js fails
// with "Canvas is already in use".
let lossChart = null;
let accuracyChart = null;

// Remove the current charts, leaving both canvases blank.
function destroyCharts() {
  if (lossChart) lossChart.destroy();
  if (accuracyChart) accuracyChart.destroy();
  lossChart = null;
  accuracyChart = null;
}

// Draw the learning curves.
function renderCharts(data) {
  destroyCharts();

  // Chart.js comes from a CDN. Without it (for example offline) the charts are
  // skipped and a note is shown, while the rest of the page keeps working.
  const chartsAvailable = typeof Chart !== "undefined";
  document.getElementById("chart-note").hidden = chartsAvailable;
  if (!chartsAvailable) return;

  // Same font and text colour as the page.
  Chart.defaults.font.family = '"Times New Roman", Times, serif';
  Chart.defaults.color = "#000000";

  const epochs = data.map((row) => row.epoch);

  lossChart = drawLineChart("loss-chart", "Loss per epoch", "Loss", epochs, [
    { label: "Train loss", line: TRAIN_LINE, values: data.map((row) => row.train_loss) },
    { label: "Validation loss", line: VAL_LINE, values: data.map((row) => row.val_loss) },
  ]);

  // Accuracies are stored as fractions and plotted as percentages, like in the table.
  accuracyChart = drawLineChart("acc-chart", "Accuracy per epoch", "Accuracy (%)", epochs, [
    { label: "Train accuracy", line: TRAIN_LINE, values: data.map((row) => row.train_acc * 100) },
    { label: "Validation accuracy", line: VAL_LINE, values: data.map((row) => row.val_acc * 100) },
  ]);
}

// ----- Summary panel -----

// One entry of the summary panel: a label, a value and an optional detail.
function makeSummaryItem(label, value, detail) {
  const item = makeElement("div", undefined, "summary-item");
  item.append(makeElement("dt", label), makeElement("dd", value));
  if (detail) item.append(makeElement("dd", detail, "summary-detail"));
  return item;
}

// Fill the summary panel from the object returned by computeSummary().
function renderSummary(summary) {
  const { bestValLoss, bestValAcc, finalLossGap, finalAccGap } = summary;

  const accuracyGapItem = makeSummaryItem(
    "Final accuracy gap", formatPoints(finalAccGap), "percentage points, training − validation");
  // A large gap between training and validation accuracy suggests overfitting.
  // The line is highlighted and says so in words.
  if (finalAccGap > GAP_WARN) {
    accuracyGapItem.classList.add("warn");
    accuracyGapItem.append(makeElement("dd", `Warning: above ${formatPoints(GAP_WARN)}, possible overfitting`, "summary-warning"));
  }

  document.getElementById("summary").replaceChildren(
    makeSummaryItem("Total epochs", summary.totalEpochs),
    // There is no best loss when every validation loss is NaN or Infinity.
    bestValLoss
      ? makeSummaryItem("Best validation loss", formatLoss(bestValLoss.value), "epoch " + bestValLoss.epoch)
      : makeSummaryItem("Best validation loss", "n/a"),
    makeSummaryItem("Best validation accuracy", formatPercent(bestValAcc.value), "epoch " + bestValAcc.epoch),
    makeSummaryItem("Final loss gap", finalLossGap === null ? "n/a" : formatLoss(finalLossGap), "validation − training"),
    accuracyGapItem,
  );
}

// ----- Anomaly panel -----

// Fill the anomaly panel with the list returned by detectAnomalies(): one
// message per finding. The severity ("error", "warning", "info" or "ok") becomes
// a CSS class, which gives the message its colour and its label.
function renderAnomalies(list) {
  const items = list.map((anomaly) => makeElement("li", anomaly.message, "anomaly " + anomaly.severity));
  document.getElementById("anomalies").replaceChildren(...items);
}

// ----- Status area -----

// Show a message in the status area. kind is "loading" or "error" and selects
// its style. An empty message hides the area.
function showStatus(message, kind) {
  const status = document.getElementById("status");
  status.textContent = message;
  status.className = kind;
}

function showLoading(message) {
  showStatus(message, "loading");
}

function showError(message) {
  showStatus(message, "error");
}

function clearStatus() {
  showStatus("", "");
}

// ----- Whole view -----

// Empty the whole view: table, charts, summary and anomalies.
function clearView() {
  renderTable([]); // leaves the "No data to display" message
  destroyCharts();
  document.getElementById("summary").replaceChildren();
  document.getElementById("anomalies").replaceChildren();
}

// Draw the whole view for one training log (an array of epoch objects).
function renderAll(data) {
  if (data.length === 0) {
    clearView(); // an empty log has nothing to show
    return;
  }

  renderTable(data);
  renderCharts(data);
  renderSummary(computeSummary(data));
  renderAnomalies(detectAnomalies(data));
}

// =====================================================================
// 7. Entry point
// =====================================================================

// ----- Loading a file -----

// Read a file as text. FileReader reports its result through events, so it is
// wrapped in a Promise: it resolves with the text, or with null when the file
// cannot be read.
function readFileAsText(file) {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => resolve(null);
    reader.readAsText(file);
  });
}

// A file could not be shown: empty the view, so that nothing of the previous
// log stays on screen, and explain why.
function showLoadFailure(message) {
  clearView();
  showError(message);
}

// Runs when the user chooses a file in the file selector: read it, validate it
// and show it.
async function handleFileSelected(event) {
  const file = event.target.files[0];
  if (!file) return; // the dialog was closed without choosing a file

  try {
    document.getElementById("source-label").textContent = file.name;

    if (!file.name.toLowerCase().endsWith(".csv")) {
      showLoadFailure("Please select a .csv file.");
      return;
    }

    showLoading(`Loading ${file.name}...`);
    const text = await readFileAsText(file);
    if (text === null) {
      showLoadFailure("The file could not be read.");
      return;
    }

    const result = validateLog(parseCSV(text));
    if (result.ok) {
      clearStatus();
      renderAll(result.data);
    } else {
      showLoadFailure(result.error);
    }
  } catch (error) {
    // Safety net. A bad file is reported by validateLog() without throwing, so
    // getting here means an unexpected bug. The page shows a generic message
    // and an empty view instead of crashing or staying half drawn.
    console.error(error);
    showLoadFailure("Something went wrong while processing the file.");
  }
}

// ----- Startup -----

document.addEventListener("DOMContentLoaded", () => {
  // An unknown ACTIVE_SAMPLE name falls back to an empty log.
  renderAll(SAMPLE_LOGS[ACTIVE_SAMPLE] || []);

  const fileInput = document.getElementById("file-input");
  fileInput.addEventListener("change", handleFileSelected);
  // Forget the previous choice each time the file dialog opens. Otherwise
  // choosing the same file again (for example after fixing it) would not
  // fire the "change" event.
  fileInput.addEventListener("click", () => {
    fileInput.value = "";
  });
});
