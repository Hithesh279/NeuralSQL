const MAX_BODY_BYTES = 32768;
const GEMINI_TIMEOUT_MS = 12000;
const GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions";
const DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite";
const DEFAULT_CF_MODEL = "@cf/qwen/qwen2.5-coder-32b-instruct";
const FALLBACK_CF_MODEL = "@cf/openai/gpt-oss-20b";
const BUILTIN_DBS = new Set([
  "hr",
  "ecommerce",
  "university",
  "banking",
  "healthcare",
  "airlines",
  "cinema",
  "motorsport",
  "enterprise_saas",
]);

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });
}

export function cleanSqlOutput(rawText) {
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
  return txt.trim();
}

export function extractWorkersAiText(result) {
  if (!result) return "";
  if (typeof result === "string") return result;
  if (typeof result.response === "string") return result.response;
  if (typeof result.choices?.[0]?.message?.content === "string") {
    return result.choices[0].message.content;
  }
  if (typeof result.output_text === "string") return result.output_text;
  if (Array.isArray(result.output)) {
    const parts = [];
    for (const item of result.output) {
      if (!item || item.type === "reasoning") continue;
      if (typeof item.text === "string") {
        parts.push(item.text);
        continue;
      }
      if (Array.isArray(item.content)) {
        for (const chunk of item.content) {
          if (!chunk || chunk.type === "reasoning") continue;
          if (typeof chunk.text === "string") {
            parts.push(chunk.text);
          }
        }
      }
    }
    return parts.join("\n").trim();
  }
  return "";
}

async function readBoundedJson(request) {
  const contentLen = Number(request.headers.get("content-length") || "0");
  if (Number.isFinite(contentLen) && contentLen > MAX_BODY_BYTES) {
    return { errorStatus: 413, error: "Request body exceeds 32 KB limit." };
  }
  const rawText = await request.text();
  const byteLen = new TextEncoder().encode(rawText).byteLength;
  if (byteLen > MAX_BODY_BYTES) {
    return { errorStatus: 413, error: "Request body exceeds 32 KB limit." };
  }
  let parsed;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    return { errorStatus: 400, error: "Invalid JSON request body." };
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return { errorStatus: 400, error: "Request body must be a JSON object." };
  }
  const dbId = typeof parsed.db_id === "string" ? parsed.db_id.trim().toLowerCase() : "";
  const isCustom = typeof parsed.is_custom === "boolean" ? parsed.is_custom : Boolean(parsed.is_custom);
  const systemPrompt = typeof parsed.system_prompt === "string" ? parsed.system_prompt.trim() : "";
  const userPrompt = typeof parsed.user_prompt === "string" ? parsed.user_prompt.trim() : "";
  if (!dbId || !systemPrompt || !userPrompt || typeof parsed.is_custom !== "boolean") {
    return { errorStatus: 400, error: "Missing required fields: db_id, is_custom, system_prompt, user_prompt." };
  }
  return {
    data: {
      dbId,
      isCustom,
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userPrompt },
      ],
    },
  };
}

async function invokeGeminiOnce(apiKey, model, messages, includeReasoningEffort) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), GEMINI_TIMEOUT_MS);
  try {
    const body = {
      model,
      messages,
      max_tokens: 250,
    };
    if (includeReasoningEffort) {
      body.reasoning_effort = "none";
    }
    const resp = await fetch(GEMINI_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    const text = await resp.text();
    return { status: resp.status, ok: resp.ok, text };
  } finally {
    clearTimeout(timer);
  }
}

async function callGemini(env, messages) {
  const apiKey = env?.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error("Gemini not configured");
  }
  const model = env.GEMINI_MODEL || DEFAULT_GEMINI_MODEL;
  let res = await invokeGeminiOnce(apiKey, model, messages, true);
  if (!res.ok && res.status === 400 && /reasoning_effort/i.test(res.text)) {
    res = await invokeGeminiOnce(apiKey, model, messages, false);
  }
  if (!res.ok) {
    throw new Error("Gemini request failed");
  }
  const payload = JSON.parse(res.text);
  const rawContent = payload?.choices?.[0]?.message?.content || "";
  const sql = cleanSqlOutput(rawContent);
  if (!sql) {
    throw new Error("Gemini returned empty SQL");
  }
  return { sql, provider: "gemini", model };
}

async function runCfModelWithRetry(ai, model, messages) {
  try {
    return await ai.run(model, {
      messages,
      max_tokens: 250,
      temperature: 0,
    });
  } catch (err) {
    const msg = String(err?.message || err || "");
    if (/temperature/i.test(msg)) {
      return ai.run(model, {
        messages,
        max_tokens: 250,
      });
    }
    throw err;
  }
}

async function callCloudflareAi(env, messages, initialFallbackUsed) {
  if (!env?.AI || typeof env.AI.run !== "function") {
    throw new Error("Workers AI unavailable");
  }
  const primaryModel = env.CF_AI_MODEL || DEFAULT_CF_MODEL;
  let usedModel = primaryModel;
  let fallbackUsed = initialFallbackUsed;
  let rawResult;

  try {
    rawResult = await runCfModelWithRetry(env.AI, primaryModel, messages);
  } catch {
    if (primaryModel === FALLBACK_CF_MODEL) {
      throw new Error("Workers AI failed");
    }
    usedModel = FALLBACK_CF_MODEL;
    fallbackUsed = true;
    rawResult = await runCfModelWithRetry(env.AI, FALLBACK_CF_MODEL, messages);
  }

  const sql = cleanSqlOutput(extractWorkersAiText(rawResult));
  if (!sql) {
    throw new Error("Workers AI returned empty SQL");
  }
  return {
    sql,
    provider: "cloudflare",
    model: usedModel,
    fallbackUsed,
  };
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname !== "/api/llm" && url.pathname !== "/api/llm/health") {
      return env.ASSETS.fetch(request);
    }

    if (url.pathname === "/api/llm/health") {
      if (request.method !== "GET") {
        return jsonResponse({ error: "Method not allowed" }, 405);
      }
      return jsonResponse({
        ok: true,
        gemini_configured: Boolean(env?.GEMINI_API_KEY),
        cf_ai_bound: Boolean(env?.AI),
        gemini_model: env?.GEMINI_MODEL || DEFAULT_GEMINI_MODEL,
        cf_model: env?.CF_AI_MODEL || DEFAULT_CF_MODEL,
      });
    }

    if (request.method !== "POST") {
      return jsonResponse({ error: "Method not allowed" }, 405);
    }

    const parsed = await readBoundedJson(request);
    if (parsed.errorStatus) {
      return jsonResponse({ error: parsed.error }, parsed.errorStatus);
    }

    const { dbId, isCustom, messages } = parsed.data;
    const t0 = Date.now();
    const allowGemini = !isCustom && BUILTIN_DBS.has(dbId) && Boolean(env?.GEMINI_API_KEY);
    let fallbackUsed = false;

    if (allowGemini) {
      try {
        const gemRes = await callGemini(env, messages);
        return jsonResponse({
          sql: gemRes.sql,
          provider: gemRes.provider,
          model: gemRes.model,
          latency_ms: Math.max(1, Date.now() - t0),
          fallback_used: false,
        });
      } catch {
        fallbackUsed = true;
      }
    }

    try {
      const cfRes = await callCloudflareAi(env, messages, fallbackUsed);
      return jsonResponse({
        sql: cfRes.sql,
        provider: cfRes.provider,
        model: cfRes.model,
        latency_ms: Math.max(1, Date.now() - t0),
        fallback_used: cfRes.fallbackUsed,
      });
    } catch {
      return jsonResponse(
        { error: "Upstream rate limit or provider unavailable" },
        503
      );
    }
  },
};
