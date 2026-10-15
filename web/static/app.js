"use strict";

const STATE_INFO = {
  0: ["HEALTHY", "Machine nominal; serving from the full profile, admission open."],
  1: ["CPU_CONTENTION", "Host CPU saturated; server pinned to quiet cores, CPU hogs contained to the rest."],
  2: ["VRAM_PRESSURE", "VRAM scarce; serving from the pre-warmed reduced-offload member."],
  3: ["GPU_COMPUTE_CONTENDED", "Another GPU workload is hogging SMs; inference requests serialized (admission 1)."],
  4: ["THERMAL_THROTTLED", "GPU thermally limited; serving from the low-power member until clocks recover."],
};

let statusFailures = 0;
let runPollTimer = null;

const $ = (id) => document.getElementById(id);

function showBanner(msg, sticky) {
  $("banner-text").textContent = msg;
  $("banner").classList.remove("hidden");
  if (!sticky) {
    setTimeout(() => $("banner").classList.add("hidden"), 8000);
  }
}

async function api(path, opts) {
  const resp = await fetch(path, opts);
  let body = null;
  try { body = await resp.json(); } catch (e) { /* non-JSON */ }
  if (!resp.ok) {
    const err = new Error((body && body.error) || ("HTTP " + resp.status));
    err.status = resp.status;
    err.body = body;
    throw err;
  }
  return body;
}

function fmt(v, digits) {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(digits ?? 1);
  return String(v);
}

// Tooltip text for each telemetry metric: what it is, and how the state
// machine / analysis uses it. Keep in sync with docs/STATES_AND_PROFILES.md.
const METRIC_TIPS = {
  "cpu busy":
    "Share of host CPU time spent non-idle, from /proc/stat deltas. " +
    "Used for: the legacy CPU_CONTENTION injury path (needs runqueue >= 12 too). " +
    "System-wide, so it cannot tell whose load it is - the watched metrics below exist for that.",
  "runqueue":
    "Tasks runnable but waiting for a CPU (procs_running from /proc/stat). " +
    "Used for: CPU_CONTENTION injury - runq >= 12 with busy >= 90% means more runnable work than cores (about 1.5 tasks/core here).",
  "server cpu (watched)":
    "CPU% of the pool's own server processes, summed, over a trailing 500 ms window. " +
    "Used for: THE GATE of CPU_CONTENTION - the state only fires when the server sustains >= 150% for 500 ms. " +
    "CPU inference reads 200-400%; GPU-bound decode stays under ~100%, so this is what keeps the state silent during GPU serving.",
  "server llc miss":
    "Per-PID last-level-cache miss rate of the pool processes (perf_event_open per PID; works without extra privileges for same-user processes). " +
    "Used for: CPU_CONTENTION injury - >= 35% means the server's own cache is being evicted by other load.",
  "server runq latency":
    "eBPF: wakeup-to-on-CPU delay of the server's threads (sched_wakeup/sched_switch tracepoints). " +
    "Used for: CPU_CONTENTION injury - >= 5 ms means server threads are genuinely waiting for cores. " +
    "Shows null unless the daemon has CAP_BPF (see scripts/setup.sh).",
  "foreign cpu hogs":
    "Count of processes outside the pool using > 50% of a core (scanned from /proc every 300 ms). " +
    "Used for: CPU_CONTENTION injury that survives our own remediation - a contained hog still runs, " +
    "so the state does not oscillate enter/contain/clear/exit.",
  "gpu temp":
    "GPU temperature from NVML. " +
    "Used for: THERMAL_THROTTLED trigger at >= 80 C, exit below 70 C.",
  "sm clock":
    "Current vs maximum SM clock from NVML. " +
    "Used for: THERMAL evidence - clock below 60% of max while the GPU is busy means the driver is capping clocks (throttling).",
  "gpu util":
    "SM busy percent from NVML. " +
    "Used for: GPU_COMPUTE_CONTENDED needs util >= 90% sustained AND a foreign GPU process - our own inference pegging the GPU is healthy load, not contention.",
  "vram used":
    "Total VRAM allocated on the card (NVML). Informational - see 'vram free' and 'foreign gpu mem' for the actual triggers.",
  "vram free":
    "Unallocated VRAM (NVML). " +
    "Used for: VRAM_PRESSURE trigger - below 900 MB the full profile (~635 MB) could no longer start; the controller pre-positions the reduced profile.",
  "foreign gpu mem":
    "VRAM held by processes outside the pool (the pool's own PIDs are excluded via /dev/shm/ebpf-telem-exclude-pids). " +
    "Used for: VRAM_PRESSURE alternative trigger above 1024 MB - a co-tenant eating the card.",
  "runq ema":
    "Exponentially smoothed runqueue (alpha = 0.3). This smoothed value - not the raw one - is what the state machine thresholds read, so single spikes never cause a transition.",
  "temp ema":
    "Exponentially smoothed GPU temperature (alpha = 0.3), used by the thermal decision path.",
};

function metric(k, v) {
  const tip = METRIC_TIPS[k];
  const tipHtml = tip
    ? ` <span class="tip">i<span class="tiptext">${tip}</span></span>`
    : "";
  return `<div class="metric"><div class="k">${k}${tipHtml}</div><div class="v">${v}</div></div>`;
}

async function pollStatus() {
  let s;
  try {
    s = await api("/api/status");
    statusFailures = 0;
  } catch (e) {
    statusFailures++;
    if (statusFailures >= 3) showBanner("frontend backend unreachable - retrying", true);
    return;
  }
  const badge = $("badge");
  if (s.state === null || s.state === undefined) {
    badge.className = "badge state-unknown";
    $("badge-name").textContent = "no state byte";
    $("meaning").textContent = "The daemon is not publishing a state (or /dev/shm/ebpf-telem-state is missing).";
  } else {
    const info = STATE_INFO[s.state] || ["STATE " + s.state, ""];
    badge.className = "badge state-" + s.state;
    $("badge-name").textContent = s.state + " " + info[0];
    $("meaning").textContent = info[1];
  }
  $("dot-daemon").className = "dot " + (s.daemon_running ? "dot-on" : "dot-off");
  $("dot-controller").className = "dot " + (s.controller_running ? "dot-on" : "dot-off");
  $("dot-proxy").className = "dot " + (s.proxy_up ? "dot-on" : "dot-off");

  const t = s.telemetry;
  const cells = [];
  if (t) {
    const cpu = t.cpu || {}, gpu = t.gpu || {}, filt = t.filtered || {};
    cells.push(metric("cpu busy", fmt(cpu.busy_pct) + (cpu.busy_pct == null ? "" : " %")));
    cells.push(metric("runqueue", fmt(cpu.runq, 0)));
    cells.push(metric("server cpu (watched)", fmt(cpu.watched_cpu_pct) + (cpu.watched_cpu_pct == null ? "" : " %")));
    cells.push(metric("server llc miss", fmt(cpu.watched_llc_miss_pct) + (cpu.watched_llc_miss_pct == null ? "" : " %")));
    cells.push(metric("server runq latency", fmt(cpu.watched_runq_lat_ms) + (cpu.watched_runq_lat_ms == null ? "" : " ms")));
    cells.push(metric("foreign cpu hogs", fmt(cpu.foreign_hog_count, 0)));
    cells.push(metric("gpu temp", fmt(gpu.temp_c, 0) + (gpu.temp_c == null ? "" : " °C")));
    cells.push(metric("sm clock", fmt(gpu.sm_clock_mhz, 0) + " / " + fmt(gpu.sm_clock_max_mhz, 0) + " MHz"));
    cells.push(metric("gpu util", fmt(gpu.util_gpu_pct, 0) + (gpu.util_gpu_pct == null ? "" : " %")));
    cells.push(metric("vram used", fmt(gpu.mem_used_mb, 0) + (gpu.mem_used_mb == null ? "" : " MB")));
    cells.push(metric("vram free", fmt(gpu.mem_free_mb, 0) + (gpu.mem_free_mb == null ? "" : " MB")));
    cells.push(metric("foreign gpu mem", fmt(gpu.other_proc_mem_mb, 0) + (gpu.other_proc_mem_mb == null ? "" : " MB")));
    cells.push(metric("runq ema", fmt(filt.runq_ema)));
    cells.push(metric("temp ema", fmt(filt.temp_ema)));
  } else {
    cells.push('<div class="muted">no telemetry (daemon not running?)</div>');
  }
  $("telemetry").innerHTML = cells.join("");
  const meta = [];
  if (s.telemetry_file) meta.push(s.telemetry_file);
  if (s.telemetry_age_s !== null && s.telemetry_age_s !== undefined) {
    meta.push(s.telemetry_age_s < 5 ? "live" : "stale (" + Math.round(s.telemetry_age_s) + " s old)");
  }
  $("telem-meta").textContent = meta.length ? "(" + meta.join(", ") + ")" : "";

  $("pool").innerHTML = (s.pool || []).map(m =>
    `<span class="member"><span class="dot ${m.healthy ? "dot-on" : "dot-off"}"></span>${m.profile} :${m.port}</span>`
  ).join("") || '<span class="muted">no profiles configured</span>';

  const g = s.gpu || {};
  $("gpu-line").textContent =
    "nvidia-smi: mem used " + fmt(g.mem_used_mb, 0) + " MB, temp " + fmt(g.temp_c, 0) + " °C" +
    (s.static_demo_up ? " · static demo server :8130 up" : "");

  updateRunControls(s.run);
}

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function verdictBadge(text, cls) {
  return `<span class="verdict-badge ${cls}">${escapeHtml(text)}</span>`;
}

function renderVerdict(run) {
  const el = $("verdict");
  const v = run && run.verdict;
  if (!v) { el.innerHTML = ""; return; }
  if (run.returncode !== 0) {
    el.innerHTML = `<div class="verdict-card">${verdictBadge("run failed (exit " + run.returncode + ")", "v-bad")} <span class="muted">see the log below</span></div>`;
    return;
  }
  if (run.kind === "demo") {
    const good = (v.overall || "").includes("ADAPTIVE wins every");
    const some = !good && (v.overall || "").includes("ADAPTIVE");
    const cls = good ? "v-good" : some ? "v-mid" : "v-bad";
    const rows = (v.rows || []).map(r =>
      `<tr><td class="vphase">${escapeHtml(r.phase)}</td><td class="vres">${escapeHtml(r.result)}</td></tr>`).join("");
    el.innerHTML = `<div class="verdict-card">
      <div class="vhead">${verdictBadge("DEMO VERDICT", cls)} <b>${escapeHtml(v.overall || "")}</b></div>
      <table class="vtable">${rows}</table>
    </div>`;
    return;
  }
  // benchmark verdict
  const t = (x, u) => x === null || x === undefined ? "—" : x + (u || "");
  const claim = v.claim_supported === true ? verdictBadge("EFFECT CONFIRMED (CI excludes 0)", "v-good")
    : v.claim_supported === false ? verdictBadge("within noise (CI includes 0)", "v-mid")
    : verdictBadge("no verdict", "v-bad");
  const s = v.static || {}, a = v.adaptive || {}, d = v.delta || {};
  el.innerHTML = `<div class="verdict-card">
    <div class="vhead">${verdictBadge("BENCHMARK VERDICT", "v-info")} <b>${escapeHtml(v.scenario || "")}</b> &nbsp;${claim}</div>
    <table class="vtable">
      <tr><th>arm</th><th>n</th><th>availability</th><th>tok/s</th><th>P50 ms</th><th>P99 ms</th></tr>
      <tr><td>static</td><td>${s.n ?? "—"}</td><td>${t(s.availability)}</td><td>${t(s.tok_s)}</td><td>${t(s.p50_ms)}</td><td>${t(s.p99_ms)}</td></tr>
      <tr><td>adaptive</td><td>${a.n ?? "—"}</td><td>${t(a.availability)}</td><td>${t(a.tok_s)}</td><td>${t(a.p50_ms)}</td><td>${t(a.p99_ms)}</td></tr>
    </table>
    <div class="vdetail">paired delta (${escapeHtml(v.primary_metric || "")}): <b>${d.mean ?? "—"}</b>
      CI95 [${(d.ci95 || ["—", "—"]).join(", ")}] · Wilcoxon p=${v.wilcoxon_p ?? "—"} ·
      transitions=${v.transitions ?? "—"} · dead window=${v.dead_ms ?? "—"} ms ·
      full JSON: ${escapeHtml(v.results_file || "?")} (see Results below)</div>
  </div>`;
}

function updateRunControls(run) {
  const running = run && run.running;
  $("run-demo").disabled = !!running;
  $("run-bench").disabled = !!running;
  $("run-stop").disabled = !running;
  if (running) {
    const label = run.kind === "demo" ? "demo" : "benchmark " + (run.scenario || "");
    $("run-status").textContent = "running: " + label +
      " (started " + Math.round((Date.now() / 1000) - run.started_at) + " s ago, log: " + run.log_file + ")";
    if (!runPollTimer) {
      runPollTimer = setInterval(pollRunLog, 1500);
    }
  } else if (run && run.kind) {
    $("run-status").textContent = "last run: " + run.kind +
      (run.scenario ? " " + run.scenario : "") +
      (run.returncode === null || run.returncode === undefined ? "" : " · exit " + run.returncode);
    renderVerdict(run);
  }
}

async function pollRunLog() {
  let st;
  try {
    const verbose = $("verbosity").value === "verbose" ? "?verbose=1" : "";
    st = await api("/api/run/status" + verbose);
  } catch (e) {
    return;
  }
  const log = $("run-log");
  const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
  log.textContent = (st.log_tail || []).join("\n");
  if (atBottom) log.scrollTop = log.scrollHeight;
  if (!st.running && runPollTimer) {
    clearInterval(runPollTimer);
    runPollTimer = null;
    pollRunLog();
    loadResults();
  }
}

async function startRun(kind) {
  const body = { kind, verbosity: $("verbosity").value };
  if (kind === "benchmark") {
    body.scenario = $("scenario").value;
    body.reps = parseInt($("reps").value, 10);
    body.duration = parseInt($("duration").value, 10);
  }
  try {
    await api("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    $("run-log").textContent = "";
    $("verdict").innerHTML = "";
    pollStatus();
    pollRunLog();
  } catch (e) {
    showBanner(e.status === 409 ? "a run is already in progress" : "start failed: " + e.message);
  }
}

async function stopRun() {
  try {
    await api("/api/run/stop", { method: "POST" });
  } catch (e) {
    showBanner("stop failed: " + e.message);
  }
}

async function recover() {
  if (!confirm("Kill stray llama-server / cpu_hog / gpu_burn / daemon / controller processes and free the shm state byte?")) return;
  try {
    const r = await api("/api/recover", { method: "POST" });
    const ports = Object.entries(r.ports_free || {})
      .map(([p, free]) => p + (free ? " free" : " STILL BUSY")).join(", ");
    showBanner("recover: killed [" + (r.killed || []).join(", ") + "] · removed " +
      (r.removed || []).join(", ") + " · ports: " + ports, true);
    pollStatus();
  } catch (e) {
    showBanner("recover failed: " + e.message);
  }
}

async function loadScenarios() {
  try {
    const s = await api("/api/scenarios");
    const sel = $("scenario");
    sel.innerHTML = (s.scenarios || []).map(sc =>
      `<option value="${sc.name}" title="${sc.description || ""}">${sc.name}</option>`
    ).join("");
  } catch (e) {
    showBanner("could not load scenarios: " + e.message);
  }
}

function fmtDelta(d) {
  if (d === null || d === undefined) return "—";
  return (d > 0 ? "+" : "") + d.toFixed(2);
}

async function loadResults() {
  let r;
  try {
    r = await api("/api/results");
  } catch (e) {
    return;
  }
  const tbody = document.querySelector("#results-table tbody");
  tbody.innerHTML = (r.results || []).map(it => {
    const s = it.summary || {};
    const pm = s.primary_metric || "";
    return `<tr data-file="${it.file}">
      <td>${it.file}</td>
      <td>${it.scenario || "—"}</td>
      <td>${(it.started_at || "").replace("T", " ").slice(0, 19)}</td>
      <td>${fmt(s.static)} ${pm === "availability" ? "" : ""}</td>
      <td>${fmt(s.adaptive)}</td>
      <td>${fmtDelta(s.mean_delta)}</td>
      <td>${s.claim_supported === true ? "supported" : (s.claim_supported === false ? "not supported" : "—")}</td>
    </tr>`;
  }).join("");
  tbody.querySelectorAll("tr").forEach(tr =>
    tr.addEventListener("click", () => showResult(tr.dataset.file)));
}

function armRow(name, a, primary) {
  if (!a) return "";
  return `<tr><td>${name}</td><td>${fmt(a.n, 0)}</td><td>${fmt(a.availability, 2)}</td>
    <td>${fmt(a.mean_tok_s)}</td><td>${fmt(a.p50_latency_ms, 0)}</td>
    <td>${fmt(a.p95_latency_ms, 0)}</td><td>${fmt(a.p99_latency_ms, 0)}</td></tr>`;
}

async function showResult(file) {
  const el = $("result-detail");
  let d;
  try {
    d = await api("/api/results/" + encodeURIComponent(file));
  } catch (e) {
    showBanner("could not load " + file + ": " + e.message);
    return;
  }
  const st = d.stats || {};
  const p = st.paired || {};
  const w = p.wilcoxon || {};
  const ci = p.ci95 || [];
  const primary = st.primary_metric || "mean_tok_s";
  let verdict;
  if (p.claim_supported === true) {
    verdict = '<div class="verdict good">claim SUPPORTED: adaptive beats static on ' + primary + " (p=" + fmt(w.p, 4) + ")</div>";
  } else if (p.claim_supported === false) {
    verdict = '<div class="verdict bad">claim not supported: no significant adaptive advantage on ' + primary + " (p=" + fmt(w.p, 4) + ")</div>";
  } else {
    verdict = "";
  }
  el.innerHTML = `
    <h3>${d.scenario || file} <span class="muted">${(d.started_at || "").replace("T", " ").slice(0, 19)}</span></h3>
    <table>
      <thead><tr><th>arm</th><th>n</th><th>availability</th><th>tok/s</th>
        <th>P50 ms</th><th>P95 ms</th><th>P99 ms</th></tr></thead>
      <tbody>
        ${armRow("static", st.static, primary)}
        ${armRow("adaptive", st.adaptive, primary)}
      </tbody>
    </table>
    <div>paired &Delta; (${primary}, adaptive &minus; static):
      <strong>${fmtDelta(p.mean_delta)}</strong>
      &nbsp;95% CI [${fmtDelta(ci[0])}, ${fmtDelta(ci[1])}]
      &nbsp;Wilcoxon p = ${fmt(w.p, 4)} (n pairs: ${fmt(p.n_pairs, 0)})</div>
    ${verdict}
    <div class="muted">state transitions: ${fmt(st.transitions_total, 0)} ·
      dead time: ${fmt(st.dead_ms_total, 0)} ms total, ${fmt(st.dead_ms_max, 0)} ms max window</div>`;
  el.classList.remove("hidden");
  el.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

$("banner-close").addEventListener("click", () => $("banner").classList.add("hidden"));
$("run-demo").addEventListener("click", () => startRun("demo"));
$("run-bench").addEventListener("click", () => startRun("benchmark"));
$("run-stop").addEventListener("click", stopRun);
$("recover").addEventListener("click", recover);

document.addEventListener("visibilitychange", () => { if (!document.hidden) pollStatus(); });

loadScenarios();
loadResults();
pollStatus();
setInterval(() => { if (!document.hidden) pollStatus(); }, 1000);
