import {
  prebuiltAppConfig,
  CreateServiceWorkerMLCEngine,
  CreateWebWorkerMLCEngine,
} from "https://esm.run/@mlc-ai/web-llm@0.2.87";

const CONTEXT_WINDOW_SIZE = 2048;
const SW_KEEP_ALIVE_MS = 10000;
const SW_MAX_MISSED_HEARTBEAT = 3;

const MODEL_CATALOG = {
  fast: {
    f16: "Qwen2.5-Coder-0.5B-Instruct-q4f16_1-MLC",
    f32: "Qwen2.5-Coder-0.5B-Instruct-q4f32_1-MLC",
    badge: "WebLLM 0.5B",
    shortLabel: "0.5B",
  },
};

const CLOUD_HEALTH_TIMEOUT_MS = 2000;
const CLOUD_REQUEST_TIMEOUT_MS = 16000;

const SYSTEM_BASE_INSTRUCTIONS = [
  "You are an expert SQLite query compiler.",
  "Translate the user's question into one executable SQLite SELECT query using ONLY the tables and columns in the active schema.",
  "Follow every unit-scale and semantic note in the Glossary strictly.",
  "Start directly with SELECT or WITH and end with a single semicolon. No markdown, no comments, no explanation.",
].join(" ");

const staticPromptCache = new Map();

let engine = null;
let engineKind = null;
let loadedModeKey = null;
let loadedModelId = null;
let loadPromise = null;
let dedicatedWorker = null;
let gpuProbeResult = null;

export async function probeWebGpuCapabilities() {
  if (gpuProbeResult) return gpuProbeResult;
  if (typeof navigator === "undefined" || !("gpu" in navigator) || !navigator.gpu) {
    gpuProbeResult = { available: false, shaderF16: false };
    return gpuProbeResult;
  }
  try {
    let adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    }
    if (!adapter) {
      gpuProbeResult = { available: false, shaderF16: false };
      return gpuProbeResult;
    }
    const shaderF16 = Boolean(adapter.features && adapter.features.has("shader-f16"));
    gpuProbeResult = { available: true, shaderF16 };
    return gpuProbeResult;
  } catch {
    gpuProbeResult = { available: false, shaderF16: false };
    return gpuProbeResult;
  }
}

export async function checkWebGpuSupport() {
  const caps = await probeWebGpuCapabilities();
  return caps.available;
}

export function getModeDescriptor(modeKey = "fast", shaderF16 = true) {
  const cfg = MODEL_CATALOG.fast;
  return {
    id: shaderF16 ? cfg.f16 : cfg.f32,
    badge: cfg.badge,
    shortLabel: cfg.shortLabel,
  };
}

export function formatCloudSourceBadge(provider) {
  if (provider === "gemini") return "Cloud API (Gemini)";
  if (provider === "cloudflare") return "Cloud API (CF AI)";
  return "Cloud API";
}

export async function probeCloudApiHealth(timeoutMs = CLOUD_HEALTH_TIMEOUT_MS) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch("./api/llm/health", {
      method: "GET",
      signal: controller.signal,
    });
    if (!resp.ok) {
      return { available: false, geminiConfigured: false, cfAiBound: false };
    }
    const contentType = resp.headers.get("content-type") || "";
    if (!contentType.includes("application/json")) {
      return { available: false, geminiConfigured: false, cfAiBound: false };
    }
    const data = await resp.json();
    const available = Boolean(data?.ok && (data.gemini_configured || data.cf_ai_bound));
    return {
      available,
      geminiConfigured: Boolean(data?.gemini_configured),
      cfAiBound: Boolean(data?.cf_ai_bound),
      geminiModel: data?.gemini_model || null,
      cfModel: data?.cf_model || null,
    };
  } catch {
    return { available: false, geminiConfigured: false, cfAiBound: false };
  } finally {
    clearTimeout(timer);
  }
}

async function callCloudLlmApi({ schemaEntry, systemPrompt, userPrompt }) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), CLOUD_REQUEST_TIMEOUT_MS);
  const tStart = performance.now();
  try {
    const resp = await fetch("./api/llm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        db_id: String(schemaEntry?.db_id || "default"),
        is_custom: Boolean(schemaEntry?.is_custom),
        system_prompt: systemPrompt,
        user_prompt: userPrompt,
      }),
      signal: controller.signal,
    });
    const data = await resp.json().catch(() => null);
    if (!resp.ok || !data?.sql) {
      const msg = data?.error || `Cloud API unavailable (${resp.status})`;
      throw new Error(msg);
    }
    const genMs = Number((performance.now() - tStart).toFixed(1));
    return {
      sql: cleanGeneratedSql(data.sql),
      provider: data.provider || "cloudflare",
      model: data.model || "",
      latencyMs: Number(data.latency_ms ?? genMs),
      fallbackUsed: Boolean(data.fallback_used),
      genMs,
      ttftMs: null,
      tokensPerSec: null,
    };
  } finally {
    clearTimeout(timer);
  }
}

export async function generateSqlWithCloudApi({ schemaEntry, question, groundingContext = "" }) {
  const systemPrompt = buildSchemaSystemPrompt(schemaEntry, question, groundingContext);
  return callCloudLlmApi({
    schemaEntry,
    systemPrompt,
    userPrompt: `Question: ${question}\nSQL:`,
  });
}

export async function repairSqlWithCloudApi({
  schemaEntry,
  question,
  failedSql,
  sqliteError,
  groundingContext = "",
}) {
  const systemPrompt = buildSchemaSystemPrompt(schemaEntry, question, groundingContext);
  const userPrompt = [
    `Question: ${question}`,
    `Failed SQL: ${failedSql}`,
    `SQLite Error: ${sqliteError}`,
    "Fix the SQLite error using only valid schema tables and columns. Output ONLY the corrected SQL:",
  ].join("\n");
  return callCloudLlmApi({
    schemaEntry,
    systemPrompt,
    userPrompt,
  });
}

export async function refineSqlWithCloudApi({
  schemaEntry,
  question,
  previousSql,
  correction,
  groundingContext = "",
}) {
  const systemPrompt = buildSchemaSystemPrompt(schemaEntry, `${question} ${correction}`, groundingContext);
  const userPrompt = [
    `Original Question: ${question}`,
    `Previous SQL: ${previousSql}`,
    `Requested Change: ${correction}`,
    "Output ONLY the revised SQLite SQL:",
  ].join("\n");
  return callCloudLlmApi({
    schemaEntry,
    systemPrompt,
    userPrompt,
  });
}

export function isModelReady(modeKey) {
  return Boolean(engine && loadedModeKey === modeKey);
}

export function getActiveModelInfo() {
  return {
    modeKey: loadedModeKey || "fast",
    modelId: loadedModelId || MODEL_CATALOG.fast.f16,
    shaderF16: gpuProbeResult ? gpuProbeResult.shaderF16 : true,
  };
}

export function cleanGeneratedSql(rawText) {
  let txt = String(rawText || "");
  txt = txt.replace(/<think>[\s\S]*?<\/think>/gi, "").trim();
  const fenceMatch = txt.match(/```(?:sql)?\s*([\s\S]*?)```/i);
  if (fenceMatch) {
    txt = fenceMatch[1].trim();
  } else {
    txt = txt.replace(/```sql/gi, "").replace(/```/g, "").trim();
  }
  const sqlPrefix = txt.match(/^(?:SQL|Query)\s*:\s*([\s\S]+)$/i);
  if (sqlPrefix) {
    txt = sqlPrefix[1].trim();
  }
  const lines = txt.split(/\r?\n/).filter((ln) => !ln.trim().startsWith("--"));
  txt = lines.join("\n").trim();
  const kwMatch = txt.match(/(?:^|\n)\s*((?:WITH|SELECT|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|PRAGMA|EXPLAIN)\b[\s\S]*)/i);
  if (kwMatch) {
    txt = kwMatch[1].trim();
  }
  const semiIdx = txt.indexOf(";");
  if (semiIdx !== -1) {
    txt = txt.slice(0, semiIdx).trim();
  }
  return txt;
}

function compactDdlText(ddl) {
  return String(ddl || "")
    .replace(/--[^\n]*/g, "")
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/[ \t]+/g, " ")
    .replace(/\n\s*\n+/g, "\n")
    .trim();
}

function selectPrunedTables(schemaEntry, question) {
  const tables = schemaEntry?.tables || {};
  const allNames = Object.keys(tables);
  if (allNames.length <= 6) return allNames;

  const qNorm = String(question || "").toLowerCase();
  const qTokens = new Set(qNorm.split(/[^a-z0-9_]+/).filter((t) => t.length >= 2));
  const seedTables = new Set();

  for (const tName of allNames) {
    const tLow = tName.toLowerCase();
    const singular = tLow.endsWith("ies")
      ? `${tLow.slice(0, -3)}y`
      : tLow.endsWith("s")
      ? tLow.slice(0, -1)
      : tLow;
    if (qTokens.has(tLow) || qTokens.has(singular) || qNorm.includes(tLow.replace(/_/g, " "))) {
      seedTables.add(tName);
      continue;
    }
    const cols = tables[tName]?.columns || [];
    for (const [colName] of cols) {
      const cLow = colName.toLowerCase();
      if (cLow !== "id" && (qTokens.has(cLow) || qNorm.includes(cLow.replace(/_/g, " ")))) {
        seedTables.add(tName);
        break;
      }
    }
  }

  if (seedTables.size === 0) {
    return allNames.slice(0, 6);
  }

  const expanded = new Set(seedTables);
  const fks = schemaEntry?.foreign_keys || {};
  for (const [childTbl, fkList] of Object.entries(fks)) {
    for (const [parentTbl] of fkList || []) {
      if (seedTables.has(childTbl)) expanded.add(parentTbl);
      if (seedTables.has(parentTbl)) expanded.add(childTbl);
    }
  }
  return allNames.filter((t) => expanded.has(t));
}

function buildCompactDdlForTables(schemaEntry, selectedTableNames) {
  const allTables = schemaEntry?.tables || {};
  const selectedSet = new Set(selectedTableNames);
  const fks = schemaEntry?.foreign_keys || {};
  const statements = [];

  for (const tName of selectedTableNames) {
    const tInfo = allTables[tName];
    if (!tInfo) continue;
    const pk = tInfo.primary_key;
    const colParts = (tInfo.columns || []).map(([cName, cType]) => {
      const pkTag = pk && cName === pk ? " PRIMARY KEY" : "";
      return `${cName} ${cType}${pkTag}`;
    });
    for (const [parentTbl, fromCol, toCol] of fks[tName] || []) {
      if (selectedSet.has(parentTbl)) {
        colParts.push(`FOREIGN KEY (${fromCol}) REFERENCES ${parentTbl}(${toCol})`);
      }
    }
    statements.push(`CREATE TABLE ${tName} (${colParts.join(", ")});`);
  }
  return statements.join("\n");
}

function buildJoinPathsBlock(schemaEntry, selectedTableNames) {
  const selectedSet = new Set(selectedTableNames);
  const fks = schemaEntry?.foreign_keys || {};
  const edges = [];
  for (const tName of selectedTableNames) {
    for (const [parentTbl, fromCol, toCol] of fks[tName] || []) {
      if (selectedSet.has(parentTbl)) {
        edges.push(`- ${tName}.${fromCol} = ${parentTbl}.${toCol}`);
      }
    }
  }
  return edges.length > 0 ? `\nJoin Paths:\n${edges.join("\n")}` : "";
}

export function getSelectedTablesForPrompt(schemaEntry, question = "") {
  const allNames = Object.keys(schemaEntry?.tables || {});
  if (allNames.length <= 6) return allNames;
  return selectPrunedTables(schemaEntry, question);
}

export function buildSchemaSystemPrompt(schemaEntry, question = "", groundingContext = "") {
  const allNames = Object.keys(schemaEntry?.tables || {});
  const glossaryLines = (schemaEntry?.glossary || []).map((g) => `- ${g}`).join("\n");
  const glossaryBlock = glossaryLines ? `\nGlossary:\n${glossaryLines}` : "";
  const sampleBlock = groundingContext ? `\nSample Rows & Categorical Values:\n${groundingContext}` : "";

  if (allNames.length <= 6) {
    const joinBlock = buildJoinPathsBlock(schemaEntry, allNames);
    const cacheKey = `${schemaEntry.db_id}|${schemaEntry.ddl}|${joinBlock}|${glossaryBlock}|${sampleBlock}`;
    if (staticPromptCache.has(cacheKey)) {
      return staticPromptCache.get(cacheKey);
    }
    const prompt = `${SYSTEM_BASE_INSTRUCTIONS}\nDatabase: ${schemaEntry.db_id}\nSchema:\n${compactDdlText(schemaEntry.ddl)}${joinBlock}${glossaryBlock}${sampleBlock}`;
    staticPromptCache.set(cacheKey, prompt);
    return prompt;
  }

  const chosenTables = getSelectedTablesForPrompt(schemaEntry, question);
  const prunedDdl = buildCompactDdlForTables(schemaEntry, chosenTables);
  const joinBlock = buildJoinPathsBlock(schemaEntry, chosenTables);
  return `${SYSTEM_BASE_INSTRUCTIONS}\nDatabase: ${schemaEntry.db_id}\nSchema:\n${prunedDdl}${joinBlock}${glossaryBlock}${sampleBlock}`;
}

function buildEngineConfig(onProgress) {
  return {
    appConfig: {
      ...prebuiltAppConfig,
      cacheBackend: "cache",
    },
    initProgressCallback: (report) => {
      if (onProgress) onProgress(report);
    },
  };
}

async function createEngineWithSwFallback(modelId, onProgress) {
  const engineConfig = buildEngineConfig(onProgress);
  const chatOpts = { context_window_size: CONTEXT_WINDOW_SIZE };

  if (typeof navigator !== "undefined" && "serviceWorker" in navigator && window.isSecureContext) {
    try {
      await navigator.serviceWorker.register("./llm_sw.js", { type: "module", scope: "./" });
      await Promise.race([
        navigator.serviceWorker.ready,
        new Promise((_, reject) => setTimeout(() => reject(new Error("SW timeout")), 4500)),
      ]);
      const swEngine = await CreateServiceWorkerMLCEngine(
        modelId,
        engineConfig,
        chatOpts,
        SW_KEEP_ALIVE_MS
      );
      if (typeof swEngine.missedHeartbeat === "number") {
        swEngine.missedHeartbeat = Math.min(swEngine.missedHeartbeat, SW_MAX_MISSED_HEARTBEAT);
      }
      engineKind = "service_worker";
      return swEngine;
    } catch {
    }
  }

  if (dedicatedWorker) {
    dedicatedWorker.terminate();
  }
  dedicatedWorker = new Worker(new URL("./llm_worker.js", import.meta.url), { type: "module" });
  const wwEngine = await CreateWebWorkerMLCEngine(
    dedicatedWorker,
    modelId,
    engineConfig,
    chatOpts
  );
  engineKind = "web_worker";
  return wwEngine;
}

function isDisconnectedWorkerError(err) {
  const msg = String(err?.message || err || "").toLowerCase();
  return (
    msg.includes("missedheartbeat") ||
    msg.includes("heartbeat") ||
    msg.includes("service worker") ||
    msg.includes("worker") ||
    msg.includes("disconnected") ||
    msg.includes("terminated") ||
    msg.includes("not loaded") ||
    msg.includes("channel closed")
  );
}

export async function ensureModelLoaded(modeKey = "fast", onProgress = null) {
  const caps = await probeWebGpuCapabilities();
  if (!caps.available) {
    throw new Error("WebGPU is unavailable in this browser. Manual SQL Console, CSV/SQLite uploads, Fast-Path, and starter queries remain active.");
  }

  const desc = getModeDescriptor(modeKey, caps.shaderF16);
  if (engine && loadedModeKey === modeKey && loadedModelId === desc.id) {
    if (engineKind === "service_worker" && typeof engine.missedHeartbeat === "number" && engine.missedHeartbeat >= SW_MAX_MISSED_HEARTBEAT) {
      engine = null;
      loadedModeKey = null;
      loadedModelId = null;
    } else {
      return engine;
    }
  }

  if (loadPromise && loadedModeKey === modeKey) {
    return loadPromise;
  }
  if (loadPromise) {
    try {
      await loadPromise;
    } catch {
    }
  }

  loadedModeKey = modeKey;
  loadedModelId = desc.id;

  loadPromise = (async () => {
    try {
      const chatOpts = { context_window_size: CONTEXT_WINDOW_SIZE };
      if (engine && typeof engine.reload === "function") {
        if (onProgress) engine.setInitProgressCallback?.((report) => onProgress(report));
        await engine.reload(desc.id, chatOpts);
      } else {
        engine = await createEngineWithSwFallback(desc.id, onProgress);
      }
      return engine;
    } catch (err) {
      loadedModeKey = null;
      loadedModelId = null;
      engine = null;
      throw err;
    } finally {
      loadPromise = null;
    }
  })();

  return loadPromise;
}

async function runStreamingCompletion(modeKey, messages, onToken, onProgress = null) {
  let activeEngine = await ensureModelLoaded(modeKey, onProgress);

  const executeOnce = async (targetEngine) => {
    const tStart = performance.now();
    let ttftMs = null;
    let fullText = "";
    let chunkCount = 0;

    const chunks = await targetEngine.chat.completions.create({
      messages,
      stream: true,
      temperature: 0,
      max_tokens: 180,
      stop: [";\n", ";\r\n"],
    });

    for await (const chunk of chunks) {
      const delta = chunk?.choices?.[0]?.delta?.content || "";
      if (!delta) continue;
      if (ttftMs === null) {
        ttftMs = Number((performance.now() - tStart).toFixed(1));
      }
      chunkCount += 1;
      fullText += delta;
      const cleanedSoFar = cleanGeneratedSql(fullText);
      if (onToken) {
        onToken(cleanedSoFar || fullText.trim());
      }
    }

    const genMs = Number((performance.now() - tStart).toFixed(1));
    const sql = cleanGeneratedSql(fullText);
    const approxTokens = Math.max(chunkCount, Math.ceil(fullText.length / 4));
    const tokensPerSec = genMs > 0 ? Number(((approxTokens / genMs) * 1000).toFixed(1)) : 0;

    return {
      sql,
      rawText: fullText,
      ttftMs: ttftMs ?? genMs,
      genMs,
      tokensPerSec,
    };
  };

  try {
    return await executeOnce(activeEngine);
  } catch (err) {
    if (!isDisconnectedWorkerError(err)) {
      throw err;
    }
    engine = null;
    loadedModeKey = null;
    loadedModelId = null;
    activeEngine = await ensureModelLoaded(modeKey, onProgress);
    return executeOnce(activeEngine);
  }
}

export async function generateSqlWithWebLlm({
  modeKey,
  schemaEntry,
  question,
  groundingContext = "",
  onToken,
  onProgress,
}) {
  const systemPrompt = buildSchemaSystemPrompt(schemaEntry, question, groundingContext);
  const messages = [
    { role: "system", content: systemPrompt },
    { role: "user", content: `Question: ${question}\nSQL:` },
  ];
  return runStreamingCompletion(modeKey, messages, onToken, onProgress);
}

export async function repairSqlWithWebLlm({
  modeKey,
  schemaEntry,
  question,
  failedSql,
  sqliteError,
  groundingContext = "",
  onToken,
}) {
  const systemPrompt = buildSchemaSystemPrompt(schemaEntry, question, groundingContext);
  const messages = [
    { role: "system", content: systemPrompt },
    {
      role: "user",
      content: [
        `Question: ${question}`,
        `Failed SQL: ${failedSql}`,
        `SQLite Error: ${sqliteError}`,
        "Fix the SQLite error using only valid schema tables and columns. Output ONLY the corrected SQL:",
      ].join("\n"),
    },
  ];
  return runStreamingCompletion(modeKey, messages, onToken);
}

export async function refineSqlWithWebLlm({
  modeKey,
  schemaEntry,
  question,
  previousSql,
  correction,
  groundingContext = "",
  onToken,
  onProgress,
}) {
  const systemPrompt = buildSchemaSystemPrompt(schemaEntry, `${question} ${correction}`, groundingContext);
  const messages = [
    { role: "system", content: systemPrompt },
    {
      role: "user",
      content: [
        `Original Question: ${question}`,
        `Previous SQL: ${previousSql}`,
        `Requested Change: ${correction}`,
        "Output ONLY the revised SQLite SQL:",
      ].join("\n"),
    },
  ];
  return runStreamingCompletion(modeKey, messages, onToken, onProgress);
}
