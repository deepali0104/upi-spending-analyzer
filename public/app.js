// UPI Spending Analyzer & Anomaly Alerts - frontend logic (vanilla JS, no build step)

const MAX_UPLOAD_MB = 4.5; // Vercel's request body limit for serverless functions
const CHART_IDS = ["category_spend", "day_hour_heatmap", "app_bank", "recall_by_type"];
const FILTERS = ["user_id", "user_type", "category", "upi_app", "bank"];
const ANOMALY_TYPES = ["high_amount", "odd_hour", "rapid_burst", "duplicate", "new_device_city"];

let uploadedFile = null; // null = use the bundled sample dataset
let currentAlerts = [];  // kept so the search box can filter without a new request

const $ = (id) => document.getElementById(id);
const inr = (n, digits = 0) =>
  "₹" + Number(n).toLocaleString("en-IN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const num = (n) => Number(n).toLocaleString("en-IN");

// ---------- Small DOM helpers (textContent keeps uploaded data safe from HTML injection) ----------
function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function emptyRow(body, colspan, message) {
  const td = el("td", message, "empty");
  td.colSpan = colspan;
  const tr = el("tr");
  tr.append(td);
  body.replaceChildren(tr);
}

// ---------- Filters ----------
function queryString() {
  const params = new URLSearchParams({ alert_sensitivity: $("sensitivity").value });
  FILTERS.forEach((f) => params.set(f, $(`filter-${f}`).value));
  return params.toString();
}

function populateFilters(options) {
  FILTERS.forEach((f) => {
    const select = $(`filter-${f}`);
    const values = options[f] || [];
    const current = select.value;
    select.replaceChildren(new Option("All", "All"), ...values.map((v) => new Option(v, v)));
    select.value = values.includes(current) ? current : "All";
  });
  // user_type is optional in the CSV; hide its dropdown when the data has none
  $("user-type-wrap").classList.toggle("hidden", !(options.user_type || []).length);
}

// ---------- UI state ----------
function showStatus(message, isError = false) {
  const box = $("status");
  box.textContent = message;
  box.classList.toggle("error", isError);
  box.classList.toggle("hidden", !message);
}

function setLoading(isLoading) {
  document.querySelectorAll(".chart-card").forEach((card) => card.classList.toggle("loading", isLoading));
  $("apply-btn").disabled = isLoading;
  $("download-btn").disabled = isLoading;
}

async function errorText(response) {
  try {
    const body = await response.json();
    return typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
  } catch {
    return `Request failed (${response.status})`;
  }
}

// GET for the sample dataset, POST (with the file) for an uploaded CSV
function request(getPath, postPath) {
  if (!uploadedFile) return fetch(`${getPath}?${queryString()}`);
  const form = new FormData();
  form.append("file", uploadedFile);
  return fetch(`${postPath}?${queryString()}`, { method: "POST", body: form });
}

// ---------- Load analysis ----------
async function loadAnalysis() {
  setLoading(true);
  showStatus("");
  try {
    const response = await request("/api/analyze", "/api/upload");
    if (!response.ok) throw new Error(await errorText(response));
    const data = await response.json();

    populateFilters(data.filter_options);
    renderKpis(data.kpis, data.period);
    renderCharts(data.charts);
    renderEvaluation(data.evaluation, data.period);
    currentAlerts = data.alerts;
    renderAlerts();
    if (data.message) showStatus(data.message);
  } catch (err) {
    showStatus(`Could not load analysis: ${err.message}`, true);
  } finally {
    setLoading(false);
  }
}

// ---------- Renderers ----------
function renderKpis(k, period) {
  const set = (id, value) => ($(id).textContent = value);
  if (!k) {
    ["kpi-spent", "kpi-txns", "kpi-avg", "kpi-rate", "kpi-flagged"].forEach((id) => set(id, "-"));
    set("kpi-failed", "");
    return;
  }
  set("kpi-spent", inr(k.total_spent));
  set("kpi-txns", num(k.successful_txns));
  set("kpi-failed", `${num(k.failed_pending)} failed / pending`);
  set("kpi-avg", inr(k.avg_spend, 2));
  set("kpi-rate", `${k.success_rate_pct}%`);
  set("kpi-flagged", num(k.flagged_alerts));
  set("kpi-flagged-period", `from ${period.alerts_from} (after warm-up)`);
}

function renderCharts(charts) {
  CHART_IDS.forEach((id) => {
    const img = $(`chart-${id}`);
    if (charts && charts[id]) {
      img.src = `data:image/png;base64,${charts[id]}`;
      img.classList.remove("hidden");
    } else {
      img.removeAttribute("src");
      img.classList.add("hidden");
    }
  });
}

function renderEvaluation(e, period) {
  const box = $("eval-stats");
  $("eval-note").textContent =
    `Rules are graded against is_anomaly from ${period.alerts_from} onwards ` +
    `(${period.warmup_month} is the warm-up month). The labels are never used to raise an alert.`;
  if (!e) {
    box.replaceChildren(el("p", "No is_anomaly labels available for this data / filter.", "note"));
    return;
  }
  const stats = [
    ["Precision", `${e.precision_pct}%`], ["Recall", `${e.recall_pct}%`], ["F1", e.f1],
    ["TP", num(e.TP)], ["FP", num(e.FP)], ["FN", num(e.FN)], ["TN", num(e.TN)],
  ];
  box.replaceChildren(...stats.map(([label, value]) => {
    const card = el("div", null, "stat");
    card.append(el("span", label), el("strong", value));
    return card;
  }));
}

function renderAlerts() {
  const body = $("alerts-body");
  const term = $("alert-search").value.trim().toLowerCase();
  const rows = currentAlerts.filter((a) => !term || Object.values(a).join(" ").toLowerCase().includes(term));

  if (!rows.length) {
    emptyRow(body, 8, currentAlerts.length ? "No alerts match your search." : "No unusual payments for the current filters.");
    return;
  }
  body.replaceChildren(...rows.map((a) => {
    const tr = el("tr");
    const status = el("td");
    status.append(el("span", a.status, `status-pill status-${a.status}`));
    const severity = el("td");
    severity.append(el("span", a.severity, `badge ${a.severity.toLowerCase()}`));
    tr.append(
      el("td", a.timestamp), el("td", a.user_id), el("td", a.merchant_name), el("td", a.category),
      el("td", inr(a.amount, 2), "num"), status, severity, el("td", a.alert_reason, "reason")
    );
    return tr;
  }));
}

// ---------- Model benchmark (static JSON produced by model_comparison.py) ----------
async function loadModelMetrics() {
  try {
    const response = await fetch("model_metrics.json");
    if (!response.ok) throw new Error("model_metrics.json not found. Run python model_comparison.py first.");
    const m = await response.json();
    const s = m.split;

    // Main comparison table (best F1 highlighted)
    const bestF1 = Math.max(...m.models.map((r) => r["F1-Score"]));
    const modelRows = m.models.map((r) => {
      const tr = el("tr", null, r["F1-Score"] === bestF1 ? "best-row" : "");
      tr.append(el("td", r.Model), ...["Precision", "Recall", "F1-Score", "ROC-AUC"].map((k) => el("td", r[k].toFixed(4), "num")));
      return tr;
    });
    const rule = el("tr", null, "rule-row");
    rule.append(el("td", "Rule Engine (threshold 3.0)"),
      ...["Precision", "Recall", "F1-Score"].map((k) => el("td", m.rule_engine_test[k].toFixed(4), "num")), el("td", "n/a", "num"));
    $("models-body").replaceChildren(...modelRows, rule);

    // Detection rate by anomaly type (rows = models, columns = types)
    const head = el("tr");
    head.append(el("th", "Model"), ...ANOMALY_TYPES.map((t) => el("th", `${t} (n=${s.test_anomalies_by_type[t]})`, "num")));
    $("types-head").replaceChildren(head);
    $("types-body").replaceChildren(...Object.entries(m.detection_rate_by_type).map(([model, rates]) => {
      const tr = el("tr");
      tr.append(el("td", model), ...ANOMALY_TYPES.map((t) => el("td", rates[t] === null ? "-" : `${rates[t]}%`, "num")));
      return tr;
    }));

    // Feature importance as simple CSS bars
    const maxImp = Math.max(...m.feature_importance.map((f) => f.importance));
    $("importance-chart").replaceChildren(...m.feature_importance.map((f) => {
      const row = el("div", null, "bar-row");
      const track = el("div", null, "bar-track");
      const fill = el("div", null, "bar-fill");
      fill.style.width = `${(100 * f.importance) / maxImp}%`;
      track.append(fill);
      const label = el("span", f.feature, "bar-label");
      label.title = f.feature;
      row.append(label, track, el("span", f.importance.toFixed(3), "bar-value"));
      return row;
    }));

    $("metrics-meta").textContent =
      `Chronological split: trained on ${s.train_period} (${num(s.train_rows)} rows, ${s.train_anomalies} anomalies), ` +
      `tested on ${s.test_period} (${num(s.test_rows)} rows, ${s.test_anomalies} anomalies). Generated ${m.generated_at}.`;
    $("method-note").textContent =
      `Method notes: the first month (before ${s.warmup_excluded_before}) is a warm-up period, because each user's ` +
      `"usual" behaviour needs history first, so it is excluded from alerts, training and evaluation. ` +
      `Spending totals, averages and spending charts count only SUCCESS payments. ` +
      `transaction_id, is_anomaly and anomaly_type are never used as model inputs or rule thresholds. ` +
      `Some anomaly types have only a handful of test cases, so their percentages move in large steps.`;
  } catch (err) {
    $("metrics-meta").textContent = err.message;
  }
}

// ---------- Download flagged alerts ----------
async function downloadAlerts() {
  if (!uploadedFile) {
    window.location.href = `/api/export-alerts?${queryString()}`; // browser handles the download
    return;
  }
  $("download-btn").disabled = true;
  try {
    const response = await request("/api/export-alerts", "/api/export-alerts");
    if (!response.ok) throw new Error(await errorText(response));
    const url = URL.createObjectURL(await response.blob());
    Object.assign(document.createElement("a"), { href: url, download: "flagged_upi_alerts.csv" }).click();
    URL.revokeObjectURL(url);
  } catch (err) {
    showStatus(`Download failed: ${err.message}`, true);
  } finally {
    $("download-btn").disabled = false;
  }
}

// ---------- Upload ----------
function handleUpload(event) {
  const file = event.target.files[0];
  event.target.value = ""; // allow picking the same file again later
  if (!file) return;
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
    showStatus(`File is ${(file.size / 1048576).toFixed(1)} MB. Please upload a CSV under ${MAX_UPLOAD_MB} MB.`, true);
    return;
  }
  uploadedFile = file;
  $("data-source").textContent = `Uploaded file (${file.name})`;
  $("reset-btn").classList.remove("hidden");
  FILTERS.forEach((f) => ($(`filter-${f}`).value = "All"));
  loadAnalysis();
}

function resetToSample() {
  uploadedFile = null;
  $("data-source").textContent = "Sample dataset (upi_transactions.csv)";
  $("reset-btn").classList.add("hidden");
  loadAnalysis();
}

// ---------- Wire up ----------
$("sensitivity").addEventListener("input", (e) => ($("sensitivity-value").textContent = Number(e.target.value).toFixed(1)));
$("apply-btn").addEventListener("click", loadAnalysis);
$("download-btn").addEventListener("click", downloadAlerts);
$("file-input").addEventListener("change", handleUpload);
$("reset-btn").addEventListener("click", resetToSample);
$("alert-search").addEventListener("input", renderAlerts);

loadAnalysis();
loadModelMetrics();
