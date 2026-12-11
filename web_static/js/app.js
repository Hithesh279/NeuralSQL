import {
  initSqlEngine,
  getSchemaCatalog,
  getSchemaEntry,
  registerCustomSqliteBytes,
  createCustomDbFromSqlScript,
  createCustomDbFromCsvFiles,
  customizeDbWithSql,
  addCsvToDb,
  resetBuiltinDb,
  deleteCustomDb,
  saveGlossaryNotes,
  runQuery,
  getPreviewData,
  getSchemaGroundingContext,
  getBrain1Input,
  buildAutoChartModel,
  exportRowsToCsv,
} from "./sql_engine.js?v=13";
import {
  getCachedSql,
  setCachedSql,
  clearCacheForDb,
  matchStarterSql,
  matchFastPathSql,
} from "./fast_path.js?v=13";
import {
  initBrain1Worker,
  isBrain1Ready,
  runBrain1Query,
} from "./brain1_client.js?v=13";
import {
  probeWebGpuCapabilities,
  getModeDescriptor,
  isModelReady,
  ensureModelLoaded,
  getSelectedTablesForPrompt,
  generateSqlWithWebLlm,
  repairSqlWithWebLlm,
  refineSqlWithWebLlm,
  probeCloudApiHealth,
  formatCloudSourceBadge,
  generateSqlWithCloudApi,
  repairSqlWithCloudApi,
  refineSqlWithCloudApi,
} from "./llm_client.js?v=13";

const GUIDE_HIDE_STORAGE_KEY = "neuralsql_hide_guide_on_load";

let activeDb = "university";
let previewDb = "university";
let engineMode = "auto";
let shaderF16Enabled = true;
let cloudApiAvailable = false;
let lastQueryState = null;
let lastRawSql = "";
let currentAddTab = "sqlite";
let currentCustTab = "sql";
let activeTimerRaf = null;
let timerStartMs = 0;

function escapeHtml(val) {
  if (val === null || val === undefined) return "";
  return String(val)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatDuration(ms) {
  if (ms < 1000) {
    return `${Math.max(1, Math.round(ms))}ms`;
  }
  return `${(ms / 1000).toFixed(2)}s`;
}

function startLiveQueryTimer() {
  stopLiveQueryTimer(null);
  const timerEl = document.getElementById("live-timer-value");
  const timerPill = document.getElementById("live-timer-pill");
  const dotEl = document.getElementById("live-timer-dot");
  if (!timerEl) return;

  timerStartMs = performance.now();
  if (timerPill) {
    timerPill.classList.remove("border-slate-200", "bg-white");
    timerPill.classList.add("border-blue-400", "bg-blue-50/80");
  }
  if (dotEl) {
    dotEl.classList.remove("bg-emerald-500", "bg-rose-500");
    dotEl.classList.add("bg-[#2B47FC]");
  }

  const tick = () => {
    const elapsed = performance.now() - timerStartMs;
    timerEl.textContent = `${(elapsed / 1000).toFixed(2)}s`;
    activeTimerRaf = requestAnimationFrame(tick);
  };
  activeTimerRaf = requestAnimationFrame(tick);
}

function resetLiveQueryTimerStart() {
  timerStartMs = performance.now();
}

function stopLiveQueryTimer(isSuccess = true) {
  if (activeTimerRaf !== null) {
    cancelAnimationFrame(activeTimerRaf);
    activeTimerRaf = null;
  }
  const elapsed = timerStartMs > 0 ? performance.now() - timerStartMs : 0;
  const timerEl = document.getElementById("live-timer-value");
  const timerPill = document.getElementById("live-timer-pill");
  const dotEl = document.getElementById("live-timer-dot");

  if (timerEl && isSuccess !== null) {
    timerEl.textContent = formatDuration(elapsed);
  }
  if (timerPill) {
    timerPill.classList.remove("border-blue-400", "bg-blue-50/80");
    timerPill.classList.add("border-slate-200", "bg-white");
  }
  if (dotEl) {
    dotEl.classList.remove("bg-[#2B47FC]");
    dotEl.classList.add(isSuccess === false ? "bg-rose-500" : "bg-emerald-500");
  }
  return elapsed;
}

function renderLatencyBreakdown({ source, brain1Ms, ttftMs, genMs, tokensPerSec, execMs, totalMs }) {
  const pill = document.getElementById("latency-breakdown-pill");
  const sourceBadge = document.getElementById("source-badge");
  const metricsEl = document.getElementById("latency-metrics");
  if (!pill || !sourceBadge || !metricsEl) return;

  sourceBadge.textContent = source;
  const parts = [];
  if (brain1Ms !== null && brain1Ms !== undefined) {
    parts.push(`Brain #1 ${formatDuration(brain1Ms)}`);
  }
  if (ttftMs !== null && ttftMs !== undefined) {
    parts.push(`TTFT ${formatDuration(ttftMs)}`);
  }
  if (genMs !== null && genMs !== undefined) {
    const tokPart = tokensPerSec ? ` · ${tokensPerSec} tok/s` : "";
    parts.push(`AI Gen ${formatDuration(genMs)}${tokPart}`);
  }
  parts.push(`SQLite ${execMs.toFixed(1)}ms`);
  parts.push(`Total ${formatDuration(totalMs)}`);

  metricsEl.textContent = parts.join(" • ");
  pill.classList.remove("hidden");
}

function setBrain1HeaderStatus() {}

function getTargetLlmMode(mode = engineMode) {
  if (mode === "brain1" || mode === "cloud") return null;
  return "fast";
}

async function startCloudHealthProbe() {
  const status = await probeCloudApiHealth();
  cloudApiAvailable = Boolean(status.available);
}

function setAiHeaderStatus() {}

function updateWebGpuNoticeVisibility(visible, message = "") {
  const notice = document.getElementById("webgpu-notice");
  const noticeTxt = document.getElementById("webgpu-notice-text");
  if (!notice) return;
  if (!visible || cloudApiAvailable) {
    notice.classList.add("hidden");
    return;
  }
  if (noticeTxt && message) {
    noticeTxt.textContent = message;
  }
  notice.classList.remove("hidden");
}

function openWebGpuHelpModal(reasonText = "") {
  const modal = document.getElementById("modal-webgpu-help");
  const reasonEl = document.getElementById("modal-webgpu-reason");
  const cloudBtn = document.getElementById("btn-webgpu-use-cloud");
  if (reasonEl && reasonText) {
    reasonEl.textContent = reasonText;
  }
  if (cloudBtn) {
    cloudBtn.textContent = cloudApiAvailable ? "Use Auto / Cloud API" : "Switch to Auto (Brain #1)";
  }
  if (modal) {
    modal.classList.remove("hidden");
  }
}

async function startBackgroundAiLoad(
  targetMode,
  { showNoticeOnMissing = !cloudApiAvailable, openHelpModalOnMissing = false } = {}
) {
  const caps = await probeWebGpuCapabilities();
  shaderF16Enabled = caps.shaderF16;
  const desc = getModeDescriptor(targetMode, shaderF16Enabled);

  if (!caps.available) {
    setAiHeaderStatus("", "", false);
    updateWebGpuNoticeVisibility(
      showNoticeOnMissing,
      "WebGPU is unavailable in this browser. Brain #1, Starter Queries, and SQL Console remain active."
    );
    if (openHelpModalOnMissing) {
      openWebGpuHelpModal(
        "Your browser or GPU driver did not expose a WebGPU adapter, so local in-browser Qwen 0.5B weights cannot run yet."
      );
    }
    return;
  }

  updateWebGpuNoticeVisibility(false);
  setAiHeaderStatus(
    `Local ${desc.shortLabel}: 0%`,
    "bg-amber-50 text-amber-900 border-amber-300",
    true
  );

  try {
    await ensureModelLoaded(targetMode, (report) => {
      if (typeof report?.progress === "number") {
        const pct = Math.min(100, Math.round(report.progress * 100));
        setAiHeaderStatus(
          `Local ${desc.shortLabel}: ${pct}%`,
          "bg-amber-50 text-amber-900 border-amber-300",
          true
        );
      }
    });
    const precTag = shaderF16Enabled ? "" : " f32";
    setAiHeaderStatus(
      `Local ${desc.shortLabel}${precTag}: Ready`,
      "bg-[#C7EED8] text-[#0D5A36] border-[#A2DFBB]",
      true
    );
  } catch (err) {
    setAiHeaderStatus("", "", false);
    updateWebGpuNoticeVisibility(
      showNoticeOnMissing,
      err?.message || "WebGPU is not available in this browser."
    );
    if (openHelpModalOnMissing) {
      openWebGpuHelpModal(err?.message || "WebGPU initialization failed in this browser.");
    }
  }
}

function tokenizeSqlForFormat(sqlText) {
  const tokens = [];
  const src = String(sqlText || "").trim();
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    if (/\s/.test(ch)) {
      while (i < src.length && /\s/.test(src[i])) i += 1;
      tokens.push({ type: "ws", value: " " });
      continue;
    }
    if (ch === "'" || ch === '"' || ch === "`") {
      const quote = ch;
      let j = i + 1;
      while (j < src.length) {
        if (src[j] === quote) {
          if (src[j + 1] === quote) {
            j += 2;
            continue;
          }
          j += 1;
          break;
        }
        j += 1;
      }
      tokens.push({ type: "literal", value: src.slice(i, j) });
      i = j;
      continue;
    }
    if (ch === "-" && src[i + 1] === "-") {
      const end = src.indexOf("\n", i);
      const j = end === -1 ? src.length : end;
      tokens.push({ type: "comment", value: src.slice(i, j) });
      i = j;
      continue;
    }
    if (ch === "(" || ch === ")" || ch === "," || ch === ";") {
      tokens.push({ type: "punct", value: ch });
      i += 1;
      continue;
    }
    if (/[A-Za-z_][A-Za-z0-9_$]*/.test(ch)) {
      let j = i + 1;
      while (j < src.length && /[A-Za-z0-9_$]/.test(src[j])) j += 1;
      tokens.push({ type: "word", value: src.slice(i, j) });
      i = j;
      continue;
    }
    tokens.push({ type: "sym", value: ch });
    i += 1;
  }
  return tokens;
}

function matchClauseAt(tokens, idx) {
  const curr = tokens[idx];
  if (!curr || curr.type !== "word") return null;
  const w1 = curr.value.toUpperCase();
  const nextWord = (offset) => {
    const ws = tokens[idx + offset];
    const wd = tokens[idx + offset + 1];
    if (ws?.type === "ws" && wd?.type === "word") return wd.value.toUpperCase();
    return null;
  };
  const thirdWord = (offset) => {
    const ws = tokens[idx + offset];
    const wd = tokens[idx + offset + 1];
    if (ws?.type === "ws" && wd?.type === "word") return wd.value.toUpperCase();
    return null;
  };

  if ((w1 === "LEFT" || w1 === "RIGHT" || w1 === "FULL") && nextWord(1) === "OUTER" && thirdWord(3) === "JOIN") {
    return { count: 5 };
  }
  if ((w1 === "LEFT" || w1 === "RIGHT" || w1 === "INNER" || w1 === "CROSS" || w1 === "NATURAL" || w1 === "OUTER") && nextWord(1) === "JOIN") {
    return { count: 3 };
  }
  if ((w1 === "GROUP" || w1 === "ORDER") && nextWord(1) === "BY") {
    return { count: 3 };
  }
  if (w1 === "UNION" && nextWord(1) === "ALL") {
    return { count: 3 };
  }
  if (["WITH", "SELECT", "FROM", "JOIN", "WHERE", "HAVING", "LIMIT", "OFFSET", "UNION", "INTERSECT", "EXCEPT"].includes(w1)) {
    return { count: 1 };
  }
  return null;
}

function formatReadableSql(rawSql) {
  const src = String(rawSql || "").trim();
  if (!src || src.startsWith("--")) return src;
  const tokens = tokenizeSqlForFormat(src);
  if (tokens.length === 0) return src;

  const out = [];
  const parenStack = [];
  let inWithCteHeader = false;
  let lastWordUpper = "";
  let cteDepth = 0;

  const trimTrailingSpaces = () => {
    while (out.length > 0 && out[out.length - 1] === " ") {
      out.pop();
    }
  };

  const emitNewline = (indentLevel) => {
    while (out.length > 0 && (out[out.length - 1] === " " || /^\n *$/u.test(out[out.length - 1]))) {
      out.pop();
    }
    if (out.length > 0) {
      out.push("\n" + "  ".repeat(indentLevel));
    }
  };

  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i];
    if (tok.type === "ws") {
      if (out.length > 0 && !out[out.length - 1].endsWith(" ") && !out[out.length - 1].endsWith("\n")) {
        out.push(" ");
      }
      continue;
    }

    const activeCteDepth = parenStack.filter((m) => m === "cte").length;
    const atBreakLevel = parenStack.length === cteDepth;

    if (tok.type === "word") {
      const upper = tok.value.toUpperCase();
      if (parenStack.length === 0 && upper === "WITH") {
        inWithCteHeader = true;
      } else if (parenStack.length === 0 && inWithCteHeader && ["SELECT", "INSERT", "UPDATE", "DELETE"].includes(upper)) {
        inWithCteHeader = false;
      }

      const clause = atBreakLevel ? matchClauseAt(tokens, i) : null;
      if (clause) {
        if (out.length > 0) {
          emitNewline(activeCteDepth);
        }
        const phrase = tokens.slice(i, i + clause.count).map((t) => t.value).join("");
        out.push(phrase);
        lastWordUpper = tokens[i + clause.count - 1].value.toUpperCase();
        i += clause.count - 1;
        continue;
      }
      out.push(tok.value);
      lastWordUpper = upper;
      continue;
    }

    if (tok.type === "punct" && tok.value === "(") {
      let nextNonWs = null;
      for (let k = i + 1; k < tokens.length; k += 1) {
        if (tokens[k].type !== "ws") {
          nextNonWs = tokens[k];
          break;
        }
      }
      const startsQuery = nextNonWs?.type === "word" && ["SELECT", "WITH"].includes(nextNonWs.value.toUpperCase());
      const isCteBody = lastWordUpper === "AS" && startsQuery && parenStack.length === cteDepth;
      parenStack.push(isCteBody ? "cte" : "plain");
      if (isCteBody) {
        cteDepth += 1;
        out.push("(");
        emitNewline(cteDepth);
      } else {
        out.push("(");
      }
      lastWordUpper = "";
      continue;
    }

    if (tok.type === "punct" && tok.value === ")") {
      const popped = parenStack.pop();
      if (popped === "cte") {
        cteDepth = Math.max(0, cteDepth - 1);
        emitNewline(cteDepth);
      } else {
        trimTrailingSpaces();
      }
      out.push(")");
      lastWordUpper = "";
      continue;
    }

    if (tok.type === "punct" && tok.value === ",") {
      trimTrailingSpaces();
      out.push(",");
      if (inWithCteHeader && parenStack.length === 0) {
        emitNewline(0);
      } else {
        out.push(" ");
      }
      lastWordUpper = "";
      continue;
    }

    out.push(tok.value);
    if (tok.type !== "sym" || tok.value !== ".") {
      lastWordUpper = "";
    }
  }

  return out.join("").trim();
}

function renderSqlPreview(sqlText, highlight = true) {
  const codeEl = document.getElementById("sql-code");
  if (!codeEl) return;
  lastRawSql = String(sqlText || "");
  const formatted = lastRawSql ? formatReadableSql(lastRawSql) : "-- No SQL generated";
  codeEl.textContent = formatted;
  if (highlight && window.hljs) {
    codeEl.removeAttribute("data-highlighted");
    window.hljs.highlightElement(codeEl);
  }
}

function formatTableCell(val, colName) {
  if (val === null || val === undefined) {
    return '<span class="text-slate-400 italic">NULL</span>';
  }
  const cLow = String(colName || "").toLowerCase();
  if (cLow === "rank") {
    const num = Number(val);
    if (num === 1) return '<span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-black bg-amber-100 text-amber-900 border border-amber-300">🥇 1st</span>';
    if (num === 2) return '<span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-black bg-slate-200 text-slate-800 border border-slate-300">🥈 2nd</span>';
    if (num === 3) return '<span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-black bg-orange-100 text-orange-900 border border-orange-300">🥉 3rd</span>';
    return `<span class="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-bold bg-slate-100 text-slate-700">${num}th</span>`;
  }
  if (cLow.includes("salary") || cLow.includes("budget") || cLow.includes("price") || cLow.includes("balance") || cLow.includes("amount") || cLow.includes("revenue")) {
    const num = Number(val);
    if (!Number.isNaN(num)) {
      return `<span class="font-mono font-bold text-emerald-700 bg-emerald-50 px-2.5 py-1 rounded-md border border-emerald-200/80">$${num.toLocaleString(undefined, { minimumFractionDigits: 0, maximumFractionDigits: 2 })}</span>`;
    }
  }
  if (cLow === "dept_name") {
    return `<span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-bold bg-blue-50 text-blue-800 border border-blue-200">${escapeHtml(val)}</span>`;
  }
  return `<span class="font-bold text-slate-800">${escapeHtml(val)}</span>`;
}

function renderAutoChart(columns, rows) {
  const container = document.getElementById("auto-chart-container");
  const btnChart = document.getElementById("btn-toggle-chart");
  if (!container || !btnChart) return;
  const model = buildAutoChartModel(columns, rows);
  if (!model) {
    container.classList.add("hidden");
    btnChart.classList.add("hidden");
    container.innerHTML = "";
    return;
  }
  const bars = model.items
    .map(
      (item) => `
      <div class="flex items-center space-x-3 text-xs">
        <div class="w-36 truncate font-semibold text-slate-700 text-right" title="${escapeHtml(item.label)}">${escapeHtml(item.label)}</div>
        <div class="flex-1 bg-slate-200/70 rounded-full h-3 overflow-hidden">
          <div class="bg-[#2B47FC] h-3 rounded-full" style="width:${item.pct}%"></div>
        </div>
        <div class="w-24 font-mono font-bold text-slate-800 text-left">${escapeHtml(item.value.toLocaleString(undefined, { maximumFractionDigits: 2 }))}</div>
      </div>`
    )
    .join("");
  container.innerHTML = `
    <div class="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-2">
      Auto Chart: ${escapeHtml(model.valueCol)} by ${escapeHtml(model.labelCol)}
    </div>
    <div class="space-y-1.5">${bars}</div>`;
  btnChart.classList.remove("hidden");
  container.classList.remove("hidden");
  btnChart.textContent = "Hide Chart";
}

function renderExecutionOutput(sql, execRes, timingMeta) {
  const errBanner = document.getElementById("query-error-banner");
  const errText = document.getElementById("query-error-text");
  const tableHead = document.getElementById("table-head");
  const tableBody = document.getElementById("table-body");
  const emptyState = document.getElementById("empty-state");
  const capBadge = document.getElementById("table-cap-badge");
  const refineBar = document.getElementById("refine-bar");
  const footerRowCount = document.getElementById("footer-row-count");
  const footerSandboxBadge = document.getElementById("footer-sandbox-badge");

  renderSqlPreview(sql, true);

  const rowMatchTxt = execRes.truncated
    ? `First ${execRes.rowCount} of ${execRes.totalRowCount}`
    : `${execRes.rowCount} matches`;

  if (capBadge) {
    if (execRes.truncated) {
      capBadge.textContent = `Showing first ${execRes.rowCount} of ${execRes.totalRowCount} rows`;
      capBadge.classList.remove("hidden");
    } else {
      capBadge.classList.add("hidden");
    }
  }
  if (refineBar && sql) {
    refineBar.classList.remove("hidden");
  }

  if (!execRes.success) {
    tableHead.innerHTML = "";
    tableBody.innerHTML = "";
    emptyState.classList.add("hidden");
    renderAutoChart([], []);
    errText.textContent = execRes.error || "Query failed.";
    errBanner.classList.remove("hidden");

    const totalMs = stopLiveQueryTimer(false);
    if (footerRowCount) footerRowCount.textContent = "0 matches";
    if (footerSandboxBadge) {
      footerSandboxBadge.textContent = "● SQLite Error";
      footerSandboxBadge.className = "text-rose-700 bg-rose-50 px-2.5 py-0.5 rounded-full border border-rose-200 font-bold text-[11px]";
    }

    renderLatencyBreakdown({ ...timingMeta, execMs: execRes.execMs, totalMs });
    return;
  }

  errBanner.classList.add("hidden");
  const cols = execRes.columns || [];
  const rows = execRes.rows || [];

  if (cols.length === 0 || rows.length === 0) {
    tableHead.innerHTML = "";
    tableBody.innerHTML = "";
    emptyState.classList.remove("hidden");
  } else {
    emptyState.classList.add("hidden");
    tableHead.innerHTML = `<tr>${cols.map((c) => `<th class="px-6 py-3.5">${escapeHtml(c)}</th>`).join("")}</tr>`;
    tableBody.innerHTML = rows
      .map(
        (r, idx) => `
      <tr class="${idx % 2 === 0 ? "bg-white" : "bg-slate-50/50"} hover:bg-blue-50/30 transition">
        ${r.map((val, cIdx) => `<td class="px-6 py-3">${formatTableCell(val, cols[cIdx])}</td>`).join("")}
      </tr>`
      )
      .join("");
  }

  const totalMs = stopLiveQueryTimer(true);
  if (footerRowCount) footerRowCount.textContent = rowMatchTxt;
  if (footerSandboxBadge) {
    footerSandboxBadge.textContent = "● Verified";
    footerSandboxBadge.className = "text-emerald-700 bg-emerald-50 px-2.5 py-0.5 rounded-full border border-emerald-200 font-bold text-[11px]";
  }

  renderLatencyBreakdown({ ...timingMeta, execMs: execRes.execMs, totalMs });

  if (cols.length >= 2 && rows.length >= 2) {
    requestAnimationFrame(() => renderAutoChart(cols, rows));
  } else {
    renderAutoChart([], []);
  }
}

function buildSchemaOptionsHtml(selectedId) {
  const catalog = getSchemaCatalog();
  const keys = Object.keys(catalog);
  const builtins = keys.filter((k) => !catalog[k].is_custom);
  const customs = keys.filter((k) => catalog[k].is_custom);

  let html = '<optgroup label="Built-in Databases">';
  html += builtins
    .map((k) => {
      const tag = catalog[k].is_customized_builtin ? " (Customized)" : "";
      return `<option value="${escapeHtml(k)}" ${k === selectedId ? "selected" : ""}>${escapeHtml(catalog[k].display_name + tag)}</option>`;
    })
    .join("");
  html += "</optgroup>";

  if (customs.length > 0) {
    html += '<optgroup label="Custom Databases">';
    html += customs
      .map((k) => `<option value="${escapeHtml(k)}" ${k === selectedId ? "selected" : ""}>⭐ ${escapeHtml(catalog[k].display_name)}</option>`)
      .join("");
    html += "</optgroup>";
  }
  return html;
}

function renderSchemaSelect() {
  const select = document.getElementById("db-select");
  const catalog = getSchemaCatalog();
  const keys = Object.keys(catalog);
  if (!catalog[activeDb] && keys.length > 0) {
    activeDb = keys.includes("university") ? "university" : keys[0];
  }
  select.innerHTML = buildSchemaOptionsHtml(activeDb);
  onActiveDbChanged();
}

function onActiveDbChanged() {
  const entry = getSchemaEntry(activeDb);
  if (!entry) return;
  document.getElementById("table-count").textContent = `${Object.keys(entry.tables || {}).length} tables`;
  const delBtn = document.getElementById("btn-delete-custom-db");
  if (delBtn) delBtn.classList.toggle("hidden", !entry.is_custom);

  const startersEl = document.getElementById("starter-prompts-list");
  const starters = entry.starter_questions || [];
  startersEl.innerHTML = starters
    .map(
      (s, idx) => `
      <button type="button" data-starter-idx="${idx}"
        class="starter-chip px-3 py-1.5 bg-[#FBF9F5] hover:bg-blue-50 border border-slate-200 hover:border-blue-300 rounded-full text-xs font-semibold text-slate-700 hover:text-blue-800 transition cursor-pointer">
        ${escapeHtml(s.question)}
      </button>`
    )
    .join("");
  startersEl.querySelectorAll(".starter-chip").forEach((btn, idx) => {
    btn.addEventListener("click", () => {
      document.getElementById("query-input").value = starters[idx].question;
      submitQuestion(starters[idx].question);
    });
  });
}

function commitSuccessfulQuery(dbId, question, sql, execRes, timingMeta, cacheResult = true) {
  if (cacheResult && execRes.success && sql) {
    setCachedSql(dbId, question, sql);
  }
  lastQueryState = { db: dbId, question, sql, columns: execRes.columns, rows: execRes.rows };
  renderExecutionOutput(sql, execRes, timingMeta);
}

async function runCloudEscalation({ entry, question, groundingContext, btnText }) {
  btnText.textContent = "CLOUD AI...";
  const gen = await generateSqlWithCloudApi({ schemaEntry: entry, question, groundingContext });
  let finalSql = gen.sql;
  let execRes = runQuery(activeDb, finalSql, { readOnly: true });
  let sourceLabel = formatCloudSourceBadge(gen.provider);
  let totalGen = gen.genMs;

  if (!execRes.success) {
    btnText.textContent = "REPAIRING...";
    const repair = await repairSqlWithCloudApi({
      schemaEntry: entry,
      question,
      failedSql: finalSql,
      sqliteError: execRes.error || "Unknown SQLite error",
      groundingContext,
    });
    finalSql = repair.sql;
    execRes = runQuery(activeDb, finalSql, { readOnly: true });
    sourceLabel = "Repair";
    totalGen = Number((totalGen + repair.genMs).toFixed(1));
  }

  return {
    finalSql,
    execRes,
    sourceLabel,
    ttftMs: null,
    genMs: totalGen,
    tokensPerSec: null,
  };
}

async function runWebLlmEscalation({ entry, question, groundingContext, btnText }) {
  const llmMode = "fast";
  const caps = await probeWebGpuCapabilities();
  shaderF16Enabled = caps.shaderF16;
  if (!caps.available) {
    return { webgpuUnavailable: true };
  }

  if (!isModelReady(llmMode)) {
    btnText.textContent = "LOADING AI...";
    await ensureModelLoaded(llmMode);
    resetLiveQueryTimerStart();
  }
  btnText.textContent = "STREAMING...";

  const modeDesc = getModeDescriptor(llmMode, shaderF16Enabled);
  const gen = await generateSqlWithWebLlm({
    modeKey: llmMode,
    schemaEntry: entry,
    question,
    groundingContext,
    onToken: (partialSql) => renderSqlPreview(partialSql, false),
  });

  let finalSql = gen.sql;
  let execRes = runQuery(activeDb, finalSql, { readOnly: true });
  let sourceLabel = modeDesc.badge;
  const totalTtft = gen.ttftMs;
  let totalGen = gen.genMs;
  let finalTokSec = gen.tokensPerSec;

  if (!execRes.success) {
    btnText.textContent = "REPAIRING...";
    const repair = await repairSqlWithWebLlm({
      modeKey: llmMode,
      schemaEntry: entry,
      question,
      failedSql: finalSql,
      sqliteError: execRes.error || "Unknown SQLite error",
      groundingContext,
      onToken: (partialSql) => renderSqlPreview(partialSql, false),
    });
    finalSql = repair.sql;
    execRes = runQuery(activeDb, finalSql, { readOnly: true });
    sourceLabel = "Repair";
    totalGen = Number((totalGen + repair.genMs).toFixed(1));
    finalTokSec = repair.tokensPerSec || finalTokSec;
  }

  return {
    webgpuUnavailable: false,
    finalSql,
    execRes,
    sourceLabel,
    ttftMs: totalTtft,
    genMs: totalGen,
    tokensPerSec: finalTokSec,
  };
}

async function submitQuestion(rawQuestion) {
  const question = String(rawQuestion ?? document.getElementById("query-input").value).trim();
  if (!question) return;

  const entry = getSchemaEntry(activeDb);
  if (!entry) return;

  const btnSubmit = document.getElementById("btn-submit");
  const btnText = document.getElementById("btn-submit-text");
  btnSubmit.disabled = true;
  btnText.textContent = "RUNNING...";
  startLiveQueryTimer();

  try {
    const starterSql = matchStarterSql(entry, question);
    if (starterSql) {
      const execRes = runQuery(activeDb, starterSql, { readOnly: true });
      commitSuccessfulQuery(
        activeDb,
        question,
        starterSql,
        execRes,
        { source: "Fast-Path", brain1Ms: null, ttftMs: null, genMs: null, tokensPerSec: null },
        false
      );
      return;
    }

    const cachedSql = getCachedSql(activeDb, question);
    if (cachedSql) {
      const execRes = runQuery(activeDb, cachedSql, { readOnly: true });
      if (execRes.success) {
        commitSuccessfulQuery(
          activeDb,
          question,
          cachedSql,
          execRes,
          { source: "Cache", brain1Ms: null, ttftMs: null, genMs: null, tokensPerSec: null },
          false
        );
        return;
      }
    }

    const fastSql = matchFastPathSql(entry, question);
    if (fastSql) {
      const fastExec = runQuery(activeDb, fastSql, { readOnly: true });
      if (fastExec.success) {
        commitSuccessfulQuery(
          activeDb,
          question,
          fastSql,
          fastExec,
          { source: "Fast-Path", brain1Ms: null, ttftMs: null, genMs: null, tokensPerSec: null }
        );
        return;
      }
    }

    let b1Res = null;
    let b1Exec = null;
    let brain1Ms = null;

    try {
      if (!isBrain1Ready()) {
        btnText.textContent = "LOADING PY...";
        await initBrain1Worker(setBrain1HeaderStatus);
        resetLiveQueryTimerStart();
      }
      btnText.textContent = "BRAIN #1...";
      const b1Input = getBrain1Input(activeDb);
      b1Res = await runBrain1Query(
        {
          db_id: activeDb,
          question,
          schema_dict: b1Input.schema_dict,
          seed_sql: b1Input.seed_sql,
        },
        setBrain1HeaderStatus
      );
      brain1Ms = Number(b1Res.brain1_ms ?? 0);
      b1Exec = runQuery(activeDb, b1Res.sql, { readOnly: true });
    } catch (b1Err) {
      if (engineMode === "brain1") {
        throw b1Err;
      }
    }

    if (engineMode === "brain1" && b1Res && b1Exec) {
      if (b1Exec.success) {
        commitSuccessfulQuery(
          activeDb,
          question,
          b1Res.sql,
          b1Exec,
          { source: "Brain #1 (Pyodide)", brain1Ms, ttftMs: null, genMs: 0, tokensPerSec: null }
        );
      } else {
        renderExecutionOutput(
          b1Res.sql,
          b1Exec,
          { source: "Brain #1 (Pyodide)", brain1Ms, ttftMs: null, genMs: 0, tokensPerSec: null }
        );
      }
      return;
    }

    if (b1Res && b1Exec && b1Exec.success && !b1Res.escalate_to_llm) {
      commitSuccessfulQuery(
        activeDb,
        question,
        b1Res.sql,
        b1Exec,
        { source: "Brain #1 (Pyodide)", brain1Ms, ttftMs: null, genMs: 0, tokensPerSec: null }
      );
      return;
    }

    const selectedTables = getSelectedTablesForPrompt(entry, question);
    const groundingContext = getSchemaGroundingContext(activeDb, selectedTables);
    const preferCloud = engineMode === "cloud" || (engineMode === "auto" && cloudApiAvailable);
    const allowWebLlmFallback = engineMode !== "brain1";
    let escalated = null;
    let cloudError = null;

    if (preferCloud) {
      try {
        const cloudRes = await runCloudEscalation({ entry, question, groundingContext, btnText });
        if (cloudRes.execRes.success) {
          commitSuccessfulQuery(
            activeDb,
            question,
            cloudRes.finalSql,
            cloudRes.execRes,
            {
              source: cloudRes.sourceLabel,
              brain1Ms,
              ttftMs: cloudRes.ttftMs,
              genMs: cloudRes.genMs,
              tokensPerSec: cloudRes.tokensPerSec,
            }
          );
          return;
        }
        escalated = cloudRes;
      } catch (err) {
        cloudError = err;
      }
    }

    if (allowWebLlmFallback) {
      try {
        const webRes = await runWebLlmEscalation({ entry, question, groundingContext, btnText });
        if (!webRes.webgpuUnavailable) {
          if (webRes.execRes.success) {
            commitSuccessfulQuery(
              activeDb,
              question,
              webRes.finalSql,
              webRes.execRes,
              {
                source: webRes.sourceLabel,
                brain1Ms,
                ttftMs: webRes.ttftMs,
                genMs: webRes.genMs,
                tokensPerSec: webRes.tokensPerSec,
              }
            );
            return;
          }
          escalated = webRes;
        }
      } catch (llmErr) {
        if (!escalated && !(b1Res && b1Exec && b1Exec.success)) {
          throw llmErr;
        }
      }
    }

    if (b1Res && b1Exec && b1Exec.success) {
      commitSuccessfulQuery(
        activeDb,
        question,
        b1Res.sql,
        b1Exec,
        {
          source: escalated || cloudError ? "Brain #1 Fallback" : "Brain #1 (Pyodide)",
          brain1Ms,
          ttftMs: escalated?.ttftMs ?? null,
          genMs: escalated?.genMs ?? 0,
          tokensPerSec: escalated?.tokensPerSec ?? null,
        }
      );
      return;
    }

    if (escalated) {
      renderExecutionOutput(
        escalated.finalSql,
        escalated.execRes,
        {
          source: escalated.sourceLabel,
          brain1Ms,
          ttftMs: escalated.ttftMs,
          genMs: escalated.genMs,
          tokensPerSec: escalated.tokensPerSec,
        }
      );
      return;
    }

    if (cloudError) {
      throw cloudError;
    }

    renderExecutionOutput(
      "-- WebGPU and Cloud API unavailable for escalation.",
      {
        success: false,
        columns: [],
        rows: [],
        rowCount: 0,
        totalRowCount: 0,
        truncated: false,
        execMs: 0,
        error: "Neither WebGPU nor Cloud API is available for escalation. Switch to Brain #1 Only (Python WASM), Starter Queries, or SQL Console.",
      },
      { source: "WebGPU Missing", brain1Ms, ttftMs: null, genMs: null, tokensPerSec: null }
    );
  } catch (err) {
    renderExecutionOutput(
      "-- Inference error",
      {
        success: false,
        columns: [],
        rows: [],
        rowCount: 0,
        totalRowCount: 0,
        truncated: false,
        execMs: 0,
        error: err?.message || String(err),
      },
      { source: "Error", brain1Ms: null, ttftMs: null, genMs: null, tokensPerSec: null }
    );
  } finally {
    btnSubmit.disabled = false;
    btnText.textContent = "TRANSLATE & RUN";
  }
}

async function submitRefinement() {
  const input = document.getElementById("refine-input");
  const correction = String(input?.value || "").trim();
  if (!correction || !lastQueryState) return;
  const entry = getSchemaEntry(lastQueryState.db || activeDb);
  if (!entry) return;

  const btn = document.getElementById("btn-refine-sql");
  const txt = document.getElementById("btn-refine-text");
  btn.disabled = true;
  txt.textContent = "REFINING...";
  startLiveQueryTimer();

  try {
    if (engineMode === "brain1") {
      if (!isBrain1Ready()) {
        await initBrain1Worker(setBrain1HeaderStatus);
        resetLiveQueryTimerStart();
      }
      const combinedQ = `${lastQueryState.question}. ${correction}`;
      const b1Input = getBrain1Input(entry.db_id);
      const b1Res = await runBrain1Query(
        {
          db_id: entry.db_id,
          question: combinedQ,
          schema_dict: b1Input.schema_dict,
          seed_sql: b1Input.seed_sql,
        },
        setBrain1HeaderStatus
      );
      const execRes = runQuery(entry.db_id, b1Res.sql, { readOnly: true });
      if (execRes.success) {
        commitSuccessfulQuery(
          entry.db_id,
          combinedQ,
          b1Res.sql,
          execRes,
          { source: "Brain #1 (Pyodide)", brain1Ms: Number(b1Res.brain1_ms ?? 0), ttftMs: null, genMs: 0, tokensPerSec: null },
          false
        );
        input.value = "";
      } else {
        renderExecutionOutput(
          b1Res.sql,
          execRes,
          { source: "Brain #1 (Pyodide)", brain1Ms: Number(b1Res.brain1_ms ?? 0), ttftMs: null, genMs: 0, tokensPerSec: null }
        );
      }
      return;
    }

    const refinedQuestion = `${lastQueryState.question} (${correction})`;
    const selectedTables = getSelectedTablesForPrompt(entry, `${lastQueryState.question} ${correction}`);
    const groundingContext = getSchemaGroundingContext(entry.db_id, selectedTables);
    const preferCloud = engineMode === "cloud" || (engineMode === "auto" && cloudApiAvailable);

    if (preferCloud) {
      try {
        txt.textContent = "CLOUD AI...";
        const ref = await refineSqlWithCloudApi({
          schemaEntry: entry,
          question: lastQueryState.question,
          previousSql: lastQueryState.sql,
          correction,
          groundingContext,
        });
        let finalSql = ref.sql;
        let execRes = runQuery(entry.db_id, finalSql, { readOnly: true });
        let sourceLabel = formatCloudSourceBadge(ref.provider);
        let totalGen = ref.genMs;

        if (!execRes.success) {
          txt.textContent = "REPAIRING...";
          const repair = await repairSqlWithCloudApi({
            schemaEntry: entry,
            question: refinedQuestion,
            failedSql: finalSql,
            sqliteError: execRes.error || "Unknown SQLite error",
            groundingContext,
          });
          finalSql = repair.sql;
          execRes = runQuery(entry.db_id, finalSql, { readOnly: true });
          sourceLabel = "Repair";
          totalGen = Number((totalGen + repair.genMs).toFixed(1));
        }

        if (execRes.success) {
          commitSuccessfulQuery(
            entry.db_id,
            refinedQuestion,
            finalSql,
            execRes,
            { source: sourceLabel, brain1Ms: null, ttftMs: null, genMs: totalGen, tokensPerSec: null },
            false
          );
          input.value = "";
          return;
        }
        if (engineMode === "cloud") {
          const caps = await probeWebGpuCapabilities();
          if (!caps.available) {
            renderExecutionOutput(
              finalSql,
              execRes,
              { source: sourceLabel, brain1Ms: null, ttftMs: null, genMs: totalGen, tokensPerSec: null }
            );
            return;
          }
        }
      } catch (cloudErr) {
        const caps = await probeWebGpuCapabilities();
        if (!caps.available) {
          throw cloudErr;
        }
      }
    }

    const caps = await probeWebGpuCapabilities();
    if (!caps.available) {
      if (!isBrain1Ready()) {
        await initBrain1Worker(setBrain1HeaderStatus);
        resetLiveQueryTimerStart();
      }
      const combinedQ = `${lastQueryState.question}. ${correction}`;
      const b1Input = getBrain1Input(entry.db_id);
      const b1Res = await runBrain1Query(
        {
          db_id: entry.db_id,
          question: combinedQ,
          schema_dict: b1Input.schema_dict,
          seed_sql: b1Input.seed_sql,
        },
        setBrain1HeaderStatus
      );
      const b1Exec = runQuery(entry.db_id, b1Res.sql, { readOnly: true });
      if (b1Exec.success) {
        commitSuccessfulQuery(
          entry.db_id,
          combinedQ,
          b1Res.sql,
          b1Exec,
          { source: "Brain #1 (Pyodide)", brain1Ms: Number(b1Res.brain1_ms ?? 0), ttftMs: null, genMs: 0, tokensPerSec: null },
          false
        );
        input.value = "";
      } else {
        renderExecutionOutput(
          b1Res.sql,
          b1Exec,
          { source: "Brain #1 (Pyodide)", brain1Ms: Number(b1Res.brain1_ms ?? 0), ttftMs: null, genMs: 0, tokensPerSec: null }
        );
      }
      return;
    }

    const llmMode = "fast";
    if (!isModelReady(llmMode)) {
      await ensureModelLoaded(llmMode);
      resetLiveQueryTimerStart();
    }
    const modeDesc = getModeDescriptor(llmMode, shaderF16Enabled);
    const ref = await refineSqlWithWebLlm({
      modeKey: llmMode,
      schemaEntry: entry,
      question: lastQueryState.question,
      previousSql: lastQueryState.sql,
      correction,
      groundingContext,
      onToken: (partialSql) => renderSqlPreview(partialSql, false),
    });

    let finalSql = ref.sql;
    let execRes = runQuery(entry.db_id, finalSql, { readOnly: true });
    let sourceLabel = modeDesc.badge;
    let totalGen = ref.genMs;
    let finalTokSec = ref.tokensPerSec;

    if (!execRes.success) {
      txt.textContent = "REPAIRING...";
      const repair = await repairSqlWithWebLlm({
        modeKey: llmMode,
        schemaEntry: entry,
        question: refinedQuestion,
        failedSql: finalSql,
        sqliteError: execRes.error || "Unknown SQLite error",
        groundingContext,
        onToken: (partialSql) => renderSqlPreview(partialSql, false),
      });
      finalSql = repair.sql;
      execRes = runQuery(entry.db_id, finalSql, { readOnly: true });
      sourceLabel = "Repair";
      totalGen = Number((totalGen + repair.genMs).toFixed(1));
      finalTokSec = repair.tokensPerSec || finalTokSec;
    }

    if (execRes.success) {
      commitSuccessfulQuery(
        entry.db_id,
        refinedQuestion,
        finalSql,
        execRes,
        { source: sourceLabel, brain1Ms: null, ttftMs: ref.ttftMs, genMs: totalGen, tokensPerSec: finalTokSec },
        false
      );
      input.value = "";
    } else {
      renderExecutionOutput(
        finalSql,
        execRes,
        { source: sourceLabel, brain1Ms: null, ttftMs: ref.ttftMs, genMs: totalGen, tokensPerSec: finalTokSec }
      );
    }
  } catch (err) {
    renderExecutionOutput(
      lastQueryState.sql,
      {
        success: false,
        columns: [],
        rows: [],
        rowCount: 0,
        totalRowCount: 0,
        truncated: false,
        execMs: 0,
        error: err?.message || String(err),
      },
      { source: "Error", brain1Ms: null, ttftMs: null, genMs: null, tokensPerSec: null }
    );
  } finally {
    btn.disabled = false;
    txt.textContent = "Refine SQL";
  }
}

function renderPreviewModalBody(dbId) {
  const entry = getSchemaEntry(dbId);
  if (!entry) return;
  previewDb = dbId;
  const title = document.getElementById("modal-title");
  const body = document.getElementById("modal-body");
  const useBtn = document.getElementById("btn-preview-use-db");
  title.textContent = `Database Records: ${entry.display_name}`;
  if (useBtn) {
    useBtn.classList.toggle("hidden", previewDb === activeDb);
  }
  const preview = getPreviewData(dbId, null);
  body.scrollTop = 0;
  body.innerHTML = Object.entries(preview)
    .map(
      ([tName, data]) => {
        const countLabel = data.truncated
          ? `Showing ${data.rows.length} of ${data.totalRowCount} rows`
          : `${data.rows.length} rows`;
        const colSpan = Math.max(1, data.columns.length);
        const rowsHtml = data.rows.length > 0
          ? data.rows.map((r) => `<tr class="hover:bg-slate-50 transition">${r.map((v) => `<td class="px-4 py-2 font-medium">${v !== null ? escapeHtml(v) : '<span class="text-slate-400 italic">NULL</span>'}</td>`).join("")}</tr>`).join("")
          : `<tr><td colspan="${colSpan}" class="px-4 py-4 text-center text-slate-400 italic">0 rows in table</td></tr>`;
        return `
      <div class="border border-slate-200 rounded-2xl overflow-hidden bg-white shadow-xs">
        <div class="px-5 py-3 bg-[#FBF9F5] border-b border-slate-200 font-bold text-xs text-slate-800 uppercase tracking-wider flex items-center justify-between">
          <span class="flex items-center space-x-2">
            <span class="w-2.5 h-2.5 rounded-full bg-[#2B47FC]"></span>
            <span class="font-serif">${escapeHtml(tName)}</span>
          </span>
          <span class="text-[10px] text-slate-500 font-mono font-bold">${countLabel}</span>
        </div>
        <div class="overflow-x-auto max-h-72 overflow-y-auto">
          <table class="w-full text-left text-xs border-collapse">
            <thead class="bg-slate-50 text-slate-600 font-bold border-b border-slate-200 text-[11px] sticky top-0">
              <tr>${data.columns.map((c) => `<th class="px-4 py-2.5">${escapeHtml(c)}</th>`).join("")}</tr>
            </thead>
            <tbody class="divide-y divide-slate-100 font-mono text-xs text-slate-800">
              ${rowsHtml}
            </tbody>
          </table>
        </div>
      </div>`;
      }
    )
    .join("");
}

function openPreviewModal() {
  const entry = getSchemaEntry(activeDb);
  if (!entry) return;
  const modal = document.getElementById("modal-preview");
  const previewSelect = document.getElementById("preview-db-select");
  if (previewSelect) {
    previewSelect.innerHTML = buildSchemaOptionsHtml(activeDb);
  }
  renderPreviewModalBody(activeDb);
  modal.classList.remove("hidden");
}

function switchAddTab(tab) {
  currentAddTab = tab;
  document.getElementById("add-db-error").classList.add("hidden");
  const tabs = [
    { id: "sqlite", btn: "add-tab-btn-sqlite", content: "add-content-sqlite" },
    { id: "sql", btn: "add-tab-btn-sql", content: "add-content-sql" },
    { id: "csv", btn: "add-tab-btn-csv", content: "add-content-csv" },
  ];
  for (const t of tabs) {
    const btnEl = document.getElementById(t.btn);
    const contentEl = document.getElementById(t.content);
    if (t.id === tab) {
      btnEl.className = "px-4 py-2 text-xs font-bold border-b-2 border-[#2B47FC] text-[#2B47FC] transition";
      contentEl.classList.remove("hidden");
    } else {
      btnEl.className = "px-4 py-2 text-xs font-bold border-b-2 border-transparent text-slate-500 hover:text-slate-800 transition";
      contentEl.classList.add("hidden");
    }
  }
}

async function handleCreateCustomDb() {
  const dbId = document.getElementById("new-db-id").value.trim();
  const displayName = document.getElementById("new-db-name").value.trim();
  const rawNotes = document.getElementById("new-db-notes").value.trim();
  const notes = rawNotes ? rawNotes.split("\n").map((s) => s.trim()).filter(Boolean) : [];
  const errEl = document.getElementById("add-db-error");
  errEl.classList.add("hidden");

  try {
    if (!dbId) throw new Error("Please provide a unique Database ID.");
    let entry;
    if (currentAddTab === "sqlite") {
      const file = document.getElementById("sqlite-file-input").files?.[0];
      if (!file) throw new Error("Please select an SQLite database file (.db or .sqlite).");
      const buf = await file.arrayBuffer();
      entry = registerCustomSqliteBytes(dbId, displayName, buf, notes);
    } else if (currentAddTab === "sql") {
      const sqlScript = document.getElementById("sql-script-input").value.trim();
      if (!sqlScript) throw new Error("SQL script cannot be empty.");
      entry = createCustomDbFromSqlScript(dbId, displayName, sqlScript, notes);
    } else {
      const files = document.getElementById("csv-files-input").files;
      if (!files || files.length === 0) throw new Error("Please select at least one CSV file.");
      entry = await createCustomDbFromCsvFiles(dbId, displayName, files, notes);
    }

    document.getElementById("modal-add-db").classList.add("hidden");
    document.getElementById("new-db-id").value = "";
    document.getElementById("new-db-name").value = "";
    document.getElementById("new-db-notes").value = "";
    activeDb = entry.db_id;
    renderSchemaSelect();
  } catch (err) {
    errEl.textContent = err?.message || String(err);
    errEl.classList.remove("hidden");
  }
}

function showCustSuccess(msg) {
  document.getElementById("cust-alert-success-text").textContent = msg;
  document.getElementById("cust-alert-success").classList.remove("hidden");
  document.getElementById("cust-alert-error").classList.add("hidden");
}

function showCustError(msg) {
  document.getElementById("cust-alert-error-text").textContent = msg;
  document.getElementById("cust-alert-error").classList.remove("hidden");
  document.getElementById("cust-alert-success").classList.add("hidden");
}

function insertSqlSnippet(type) {
  const entry = getSchemaEntry(activeDb);
  const firstTbl = Object.keys(entry?.tables || {})[0] || "records";
  let snippet = "";
  if (type === "add_table") {
    snippet = `-- Create a new table in '${activeDb}'\nCREATE TABLE projects (\n  id INTEGER PRIMARY KEY,\n  name TEXT,\n  budget REAL\n);\n\nINSERT INTO projects VALUES (1, 'Neural Search', 50000.0);\nINSERT INTO projects VALUES (2, 'AST Compiler', 85000.0);`;
  } else if (type === "add_col") {
    snippet = `ALTER TABLE ${firstTbl} ADD COLUMN priority_level TEXT DEFAULT 'Normal';`;
  } else if (type === "insert_row") {
    const cols = entry?.tables?.[firstTbl]?.columns || [];
    if (cols.length > 0) {
      const colNames = cols.map(([c]) => c).join(", ");
      const vals = cols
        .map(([, t], idx) => {
          const up = String(t).toUpperCase();
          if (idx === 0 && up.includes("INT")) return "999";
          if (up.includes("INT") || up.includes("BOOL")) return "1";
          if (up.includes("DEC") || up.includes("FLOAT") || up.includes("REAL")) return "1000.0";
          if (up.includes("DATE")) return "'2025-01-15'";
          return "'Sample'";
        })
        .join(", ");
      snippet = `INSERT INTO ${firstTbl} (${colNames})\nVALUES (${vals});`;
    } else {
      snippet = `INSERT INTO ${firstTbl} VALUES (999, 'Example Value');`;
    }
  } else if (type === "update_row") {
    snippet = `UPDATE ${firstTbl}\nSET priority_level = 'High'\nWHERE id = 1;`;
  }
  const input = document.getElementById("cust-sql-input");
  input.value = snippet;
  input.focus();
}

function switchCustTab(tab) {
  currentCustTab = tab;
  document.getElementById("cust-alert-success").classList.add("hidden");
  document.getElementById("cust-alert-error").classList.add("hidden");
  const tabs = [
    { id: "sql", btn: "cust-tab-btn-sql", content: "cust-content-sql" },
    { id: "csv", btn: "cust-tab-btn-csv", content: "cust-content-csv" },
    { id: "ddl", btn: "cust-tab-btn-ddl", content: "cust-content-ddl" },
  ];
  for (const t of tabs) {
    const btnEl = document.getElementById(t.btn);
    const contentEl = document.getElementById(t.content);
    if (t.id === tab) {
      btnEl.className = "px-4 py-2 text-xs font-bold border-b-2 border-[#2B47FC] text-[#2B47FC] transition";
      contentEl.classList.remove("hidden");
    } else {
      btnEl.className = "px-4 py-2 text-xs font-bold border-b-2 border-transparent text-slate-500 hover:text-slate-800 transition";
      contentEl.classList.add("hidden");
    }
  }

  document.getElementById("btn-submit-cust-sql").classList.toggle("hidden", tab !== "sql");
  document.getElementById("btn-submit-cust-csv").classList.toggle("hidden", tab !== "csv");

  if (tab === "ddl") {
    const entry = getSchemaEntry(activeDb);
    const codeEl = document.getElementById("cust-ddl-code");
    codeEl.textContent = entry?.ddl || "-- No tables found";
    if (window.hljs) {
      codeEl.removeAttribute("data-highlighted");
      window.hljs.highlightElement(codeEl);
    }
  }
}

function openCustomizeDbModal() {
  const entry = getSchemaEntry(activeDb);
  if (!entry) return;
  document.getElementById("cust-modal-db-title").textContent = entry.display_name || activeDb.toUpperCase();
  const badge = document.getElementById("cust-modal-status-badge");
  const resetTop = document.getElementById("btn-cust-reset-top");
  const resetBottom = document.getElementById("btn-cust-reset-bottom");

  if (entry.is_customized_builtin) {
    badge.className = "px-2.5 py-0.5 text-[10px] font-bold rounded-full bg-amber-100 text-amber-900 border border-amber-300";
    badge.textContent = "Customized Built-in";
    resetTop.classList.remove("hidden");
    resetBottom.classList.remove("hidden");
  } else if (entry.is_custom) {
    badge.className = "px-2.5 py-0.5 text-[10px] font-bold rounded-full bg-purple-100 text-purple-900 border border-purple-300";
    badge.textContent = "Custom Database";
    resetTop.classList.add("hidden");
    resetBottom.classList.add("hidden");
  } else {
    badge.className = "px-2.5 py-0.5 text-[10px] font-bold rounded-full bg-slate-100 text-slate-700 border border-slate-300";
    badge.textContent = "Built-in (Default)";
    resetTop.classList.add("hidden");
    resetBottom.classList.add("hidden");
  }

  document.getElementById("cust-notes-input").value = (entry.glossary || []).join("\n");
  switchCustTab("sql");
  if (!document.getElementById("cust-sql-input").value.trim()) {
    insertSqlSnippet("add_table");
  }
  document.getElementById("modal-customize-db").classList.remove("hidden");
}

function handleCustSqlExecute() {
  const sql = document.getElementById("cust-sql-input").value.trim();
  if (!sql) {
    showCustError("SQL script cannot be empty.");
    return;
  }
  try {
    customizeDbWithSql(activeDb, sql);
    clearCacheForDb(activeDb);
    renderSchemaSelect();
    openCustomizeDbModal();
    showCustSuccess(`Database '${activeDb}' updated in browser SQLite!`);
  } catch (err) {
    showCustError(err?.message || String(err));
  }
}

async function handleCustCsvUpload() {
  const files = document.getElementById("cust-csv-input").files;
  if (!files || files.length === 0) {
    showCustError("Please select at least one CSV file.");
    return;
  }
  try {
    await addCsvToDb(activeDb, files);
    clearCacheForDb(activeDb);
    document.getElementById("cust-csv-input").value = "";
    renderSchemaSelect();
    openCustomizeDbModal();
    showCustSuccess(`Imported CSV table(s) into '${activeDb}'!`);
  } catch (err) {
    showCustError(err?.message || String(err));
  }
}

function handleCustReset() {
  if (resetBuiltinDb(activeDb)) {
    clearCacheForDb(activeDb);
    renderSchemaSelect();
    openCustomizeDbModal();
    showCustSuccess(`Reset '${activeDb}' back to factory default schema and seed data.`);
  }
}

function handleSaveGlossaryNotes() {
  const raw = document.getElementById("cust-notes-input").value;
  const lines = raw.split("\n").map((l) => l.trim()).filter(Boolean);
  saveGlossaryNotes(activeDb, lines);
  clearCacheForDb(activeDb);
  showCustSuccess(`Saved ${lines.length} column glossary note(s) for '${activeDb}'.`);
}

function handleRunConsoleSql() {
  const sql = document.getElementById("custom-sql-input").value.trim();
  if (!sql) return;
  const res = runQuery(activeDb, sql, { readOnly: false });
  const container = document.getElementById("custom-results-container");
  const meta = document.getElementById("custom-meta");
  const head = document.getElementById("custom-table-head");
  const body = document.getElementById("custom-table-body");
  container.classList.remove("hidden");

  if (!res.success) {
    meta.textContent = `Error (${res.execMs.toFixed(1)}ms)`;
    head.innerHTML = '<tr><th class="p-3 text-rose-600 font-bold">Execution Error</th></tr>';
    body.innerHTML = `<tr><td class="p-3 text-rose-700 font-mono text-xs">${escapeHtml(res.error)}</td></tr>`;
    return;
  }

  meta.textContent = `${res.rowCount} rows (${res.execMs.toFixed(1)}ms)`;
  head.innerHTML = `<tr>${res.columns.map((c) => `<th class="px-4 py-2 font-bold">${escapeHtml(c)}</th>`).join("")}</tr>`;
  body.innerHTML = res.rows
    .map(
      (r, idx) => `
      <tr class="${idx % 2 === 0 ? "bg-white" : "bg-slate-50"}">
        ${r.map((v, cIdx) => `<td class="px-4 py-2">${formatTableCell(v, res.columns[cIdx])}</td>`).join("")}
      </tr>`
    )
    .join("");
  renderSchemaSelect();
}

function bindEvents() {
  document.getElementById("db-select").addEventListener("change", (e) => {
    activeDb = e.target.value;
    onActiveDbChanged();
  });

  document.getElementById("btn-submit").addEventListener("click", () => submitQuestion());
  document.getElementById("query-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") submitQuestion();
  });
  document.getElementById("btn-clear-query").addEventListener("click", () => {
    const inp = document.getElementById("query-input");
    inp.value = "";
    inp.focus();
  });

  document.getElementById("btn-copy-sql").addEventListener("click", () => {
    const sqlText = lastRawSql || lastQueryState?.sql || document.getElementById("sql-code").textContent;
    navigator.clipboard?.writeText(sqlText).catch(() => {});
    const lbl = document.getElementById("copy-text");
    lbl.textContent = "Copied!";
    setTimeout(() => {
      lbl.textContent = "Copy Query";
    }, 1800);
  });

  document.getElementById("btn-export-csv").addEventListener("click", () => {
    if (!lastQueryState || !lastQueryState.columns?.length) return;
    exportRowsToCsv(lastQueryState.columns, lastQueryState.rows || []);
  });

  document.getElementById("btn-toggle-chart").addEventListener("click", (e) => {
    const box = document.getElementById("auto-chart-container");
    const isHidden = box.classList.toggle("hidden");
    e.currentTarget.textContent = isHidden ? "Show Chart" : "Hide Chart";
  });

  document.getElementById("btn-refine-sql").addEventListener("click", submitRefinement);
  document.getElementById("refine-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") submitRefinement();
  });

  document.getElementById("engine-mode-select").addEventListener("change", (e) => {
    switchEngineMode(e.target.value);
  });

  document.getElementById("btn-open-guide").addEventListener("click", openGuideModal);
  document.getElementById("modal-guide-close").addEventListener("click", closeGuideModal);
  document.getElementById("btn-guide-start").addEventListener("click", closeGuideModal);
  document.getElementById("chk-guide-dont-show").addEventListener("change", (e) => {
    try {
      if (e.target.checked) {
        localStorage.setItem(GUIDE_HIDE_STORAGE_KEY, "1");
      } else {
        localStorage.removeItem(GUIDE_HIDE_STORAGE_KEY);
      }
    } catch {
    }
  });

  document.getElementById("btn-open-preview").addEventListener("click", openPreviewModal);
  document.getElementById("preview-db-select").addEventListener("change", (e) => {
    renderPreviewModalBody(e.target.value);
  });
  document.getElementById("btn-preview-use-db").addEventListener("click", () => {
    if (!getSchemaEntry(previewDb)) return;
    activeDb = previewDb;
    document.getElementById("db-select").value = activeDb;
    onActiveDbChanged();
    document.getElementById("btn-preview-use-db").classList.add("hidden");
  });
  document.getElementById("modal-close").addEventListener("click", () => {
    document.getElementById("modal-preview").classList.add("hidden");
  });

  document.getElementById("btn-open-add-db").addEventListener("click", () => switchAddOpen());
  document.getElementById("modal-add-close").addEventListener("click", () => {
    document.getElementById("modal-add-db").classList.add("hidden");
  });
  document.getElementById("btn-cancel-add-db").addEventListener("click", () => {
    document.getElementById("modal-add-db").classList.add("hidden");
  });
  document.getElementById("btn-submit-add-db").addEventListener("click", handleCreateCustomDb);
  document.getElementById("add-tab-btn-sqlite").addEventListener("click", () => switchAddTab("sqlite"));
  document.getElementById("add-tab-btn-sql").addEventListener("click", () => switchAddTab("sql"));
  document.getElementById("add-tab-btn-csv").addEventListener("click", () => switchAddTab("csv"));

  document.getElementById("btn-open-customize").addEventListener("click", openCustomizeDbModal);
  document.getElementById("modal-cust-close").addEventListener("click", () => {
    document.getElementById("modal-customize-db").classList.add("hidden");
  });
  document.getElementById("btn-cancel-cust-db").addEventListener("click", () => {
    document.getElementById("modal-customize-db").classList.add("hidden");
  });
  document.getElementById("cust-tab-btn-sql").addEventListener("click", () => switchCustTab("sql"));
  document.getElementById("cust-tab-btn-csv").addEventListener("click", () => switchCustTab("csv"));
  document.getElementById("cust-tab-btn-ddl").addEventListener("click", () => switchCustTab("ddl"));
  document.getElementById("btn-submit-cust-sql").addEventListener("click", handleCustSqlExecute);
  document.getElementById("btn-submit-cust-csv").addEventListener("click", handleCustCsvUpload);
  document.getElementById("btn-cust-reset-top").addEventListener("click", handleCustReset);
  document.getElementById("btn-cust-reset-bottom").addEventListener("click", handleCustReset);
  document.getElementById("btn-save-cust-notes").addEventListener("click", handleSaveGlossaryNotes);
  document.getElementById("cust-alert-success-close").addEventListener("click", () => {
    document.getElementById("cust-alert-success").classList.add("hidden");
  });
  document.getElementById("cust-alert-error-close").addEventListener("click", () => {
    document.getElementById("cust-alert-error").classList.add("hidden");
  });
  document.getElementById("btn-copy-ddl").addEventListener("click", () => {
    navigator.clipboard?.writeText(document.getElementById("cust-ddl-code").textContent).catch(() => {});
    const lbl = document.getElementById("copy-ddl-text");
    lbl.textContent = "Copied!";
    setTimeout(() => {
      lbl.textContent = "Copy DDL";
    }, 1800);
  });
  document.querySelectorAll(".snippet-btn").forEach((btn) => {
    btn.addEventListener("click", () => insertSqlSnippet(btn.getAttribute("data-snippet")));
  });

  document.getElementById("btn-delete-custom-db").addEventListener("click", () => {
    if (deleteCustomDb(activeDb)) {
      activeDb = "university";
      renderSchemaSelect();
    }
  });

  document.getElementById("btn-toggle-sql-console").addEventListener("click", () => {
    document.getElementById("modal-sql-console").classList.remove("hidden");
  });
  document.getElementById("modal-sql-close").addEventListener("click", () => {
    document.getElementById("modal-sql-console").classList.add("hidden");
  });
  document.getElementById("btn-run-custom").addEventListener("click", handleRunConsoleSql);

  document.getElementById("modal-webgpu-close").addEventListener("click", () => {
    document.getElementById("modal-webgpu-help").classList.add("hidden");
  });
  document.getElementById("btn-webgpu-dismiss").addEventListener("click", () => {
    document.getElementById("modal-webgpu-help").classList.add("hidden");
    engineMode = "brain1";
    document.getElementById("engine-mode-select").value = "brain1";
    if (!isModelReady("fast")) {
      setAiHeaderStatus("", "", false);
    }
  });
  document.getElementById("btn-webgpu-use-cloud").addEventListener("click", () => {
    document.getElementById("modal-webgpu-help").classList.add("hidden");
    const next = cloudApiAvailable ? "cloud" : "auto";
    engineMode = next;
    document.getElementById("engine-mode-select").value = next;
    if (!isModelReady("fast")) {
      setAiHeaderStatus("", "", false);
    }
  });

  window.addEventListener("click", (e) => {
    if (e.target === document.getElementById("modal-guide")) closeGuideModal();
    if (e.target === document.getElementById("modal-preview")) document.getElementById("modal-preview").classList.add("hidden");
    if (e.target === document.getElementById("modal-add-db")) document.getElementById("modal-add-db").classList.add("hidden");
    if (e.target === document.getElementById("modal-customize-db")) document.getElementById("modal-customize-db").classList.add("hidden");
    if (e.target === document.getElementById("modal-sql-console")) document.getElementById("modal-sql-console").classList.add("hidden");
    if (e.target === document.getElementById("modal-webgpu-help")) document.getElementById("modal-webgpu-help").classList.add("hidden");
  });

  window.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (!document.getElementById("modal-guide").classList.contains("hidden")) {
      closeGuideModal();
    }
    for (const id of [
      "modal-preview",
      "modal-add-db",
      "modal-customize-db",
      "modal-sql-console",
      "modal-webgpu-help",
    ]) {
      document.getElementById(id).classList.add("hidden");
    }
  });
}

function shouldAutoShowGuide() {
  try {
    return localStorage.getItem(GUIDE_HIDE_STORAGE_KEY) !== "1";
  } catch {
    return true;
  }
}

function openGuideModal() {
  const modal = document.getElementById("modal-guide");
  const chk = document.getElementById("chk-guide-dont-show");
  if (chk) {
    try {
      chk.checked = localStorage.getItem(GUIDE_HIDE_STORAGE_KEY) === "1";
    } catch {
      chk.checked = false;
    }
  }
  if (modal) modal.classList.remove("hidden");
}

function closeGuideModal() {
  const modal = document.getElementById("modal-guide");
  const chk = document.getElementById("chk-guide-dont-show");
  if (chk) {
    try {
      if (chk.checked) {
        localStorage.setItem(GUIDE_HIDE_STORAGE_KEY, "1");
      } else {
        localStorage.removeItem(GUIDE_HIDE_STORAGE_KEY);
      }
    } catch {
    }
  }
  if (modal) modal.classList.add("hidden");
}

function switchAddOpen() {
  document.getElementById("add-db-error").classList.add("hidden");
  document.getElementById("modal-add-db").classList.remove("hidden");
}

function switchEngineMode(nextMode) {
  if (!nextMode || nextMode === engineMode) return;
  engineMode = nextMode;
  const llmTarget = getTargetLlmMode(engineMode);
  if (llmTarget) {
    startBackgroundAiLoad(llmTarget, {
      showNoticeOnMissing: !cloudApiAvailable,
      openHelpModalOnMissing: engineMode === "fast",
    });
  } else if (!isModelReady("fast")) {
    setAiHeaderStatus("", "", false);
  }
}

async function init() {
  bindEvents();
  if (shouldAutoShowGuide()) {
    openGuideModal();
  }
  const cloudProbePromise = startCloudHealthProbe().catch(() => {});
  try {
    await initSqlEngine("./data/schemas.json");
    renderSchemaSelect();
    const firstEntry = getSchemaEntry(activeDb);
    if (firstEntry?.starter_questions?.[0]) {
      const firstStarter = firstEntry.starter_questions[0];
      document.getElementById("query-input").value = firstStarter.question;
      startLiveQueryTimer();
      const execRes = runQuery(activeDb, firstStarter.sql, { readOnly: true });
      lastQueryState = {
        db: activeDb,
        question: firstStarter.question,
        sql: firstStarter.sql,
        columns: execRes.columns,
        rows: execRes.rows,
      };
      renderExecutionOutput(firstStarter.sql, execRes, {
        source: "Fast-Path",
        brain1Ms: null,
        ttftMs: null,
        genMs: null,
        tokensPerSec: null,
      });
    }
    initBrain1Worker(setBrain1HeaderStatus).catch(() => {});
    await cloudProbePromise;
    const initialLlm = getTargetLlmMode(engineMode);
    if (initialLlm) {
      startBackgroundAiLoad(initialLlm, { showNoticeOnMissing: !cloudApiAvailable });
    }
  } catch (err) {
    setAiHeaderStatus("SQLite Init Failed", "bg-rose-50 text-rose-800 border-rose-300");
    console.error(err);
  }
}

window.addEventListener("DOMContentLoaded", init);
