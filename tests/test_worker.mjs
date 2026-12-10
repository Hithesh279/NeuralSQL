import assert from "node:assert/strict";
import worker, { cleanSqlOutput, extractWorkersAiText } from "../web_static/_worker.js";

function makeRequest(url, options = {}) {
  return new Request(url, options);
}

async function testAssetsPassthrough() {
  let assetCalls = 0;
  const env = {
    ASSETS: {
      async fetch(req) {
        assetCalls += 1;
        return new Response(`asset:${new URL(req.url).pathname}`, { status: 200 });
      },
    },
  };
  const resp = await worker.fetch(makeRequest("https://example.pages.dev/js/app.js"), env);
  assert.equal(assetCalls, 1);
  assert.equal(await resp.text(), "asset:/js/app.js");
}

async function testHealthEndpoint() {
  const env = {
    GEMINI_API_KEY: "AIzaFakeSecretShouldNeverBeReturned",
    AI: { async run() { return {}; } },
  };
  const resp = await worker.fetch(makeRequest("https://example.pages.dev/api/llm/health"), env);
  assert.equal(resp.status, 200);
  const body = await resp.json();
  assert.equal(body.ok, true);
  assert.equal(body.gemini_configured, true);
  assert.equal(body.cf_ai_bound, true);
  assert.equal(body.gemini_model, "gemini-3.5-flash-lite");
  assert.equal(body.cf_model, "@cf/qwen/qwen2.5-coder-32b-instruct");
  assert.equal(JSON.stringify(body).includes("AIza"), false);
}

async function testOversizedBodyRejected() {
  const hugePrompt = "a".repeat(33 * 1024);
  const resp = await worker.fetch(
    makeRequest("https://example.pages.dev/api/llm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        db_id: "university",
        is_custom: false,
        system_prompt: "sys",
        user_prompt: hugePrompt,
      }),
    }),
    {}
  );
  assert.equal(resp.status, 413);
}

async function testBuiltinCallsGeminiWithCleanParams() {
  const origFetch = globalThis.fetch;
  let capturedPayload = null;
  let capturedHeaders = null;
  let aiCalled = false;

  globalThis.fetch = async (url, init) => {
    assert.equal(url, "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions");
    capturedHeaders = init.headers;
    capturedPayload = JSON.parse(init.body);
    return new Response(
      JSON.stringify({
        choices: [
          {
            message: {
              content: "<think>checking</think>\n```sql\nSELECT name FROM instructors;\n```",
            },
          },
        ],
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
  };

  try {
    const env = {
      GEMINI_API_KEY: "AIzaFakeGeminiKey",
      AI: {
        async run() {
          aiCalled = true;
          return { response: "SELECT 1" };
        },
      },
    };
    const resp = await worker.fetch(
      makeRequest("https://example.pages.dev/api/llm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          db_id: "university",
          is_custom: false,
          system_prompt: "Schema DDL",
          user_prompt: "Question: List instructors",
        }),
      }),
      env
    );
    assert.equal(resp.status, 200);
    const data = await resp.json();
    assert.equal(data.provider, "gemini");
    assert.equal(data.model, "gemini-3.5-flash-lite");
    assert.equal(data.fallback_used, false);
    assert.equal(data.sql, "SELECT name FROM instructors;");
    assert.equal(aiCalled, false);
    assert.equal(capturedHeaders.Authorization, "Bearer AIzaFakeGeminiKey");
    assert.equal(capturedPayload.reasoning_effort, "none");
    assert.equal(capturedPayload.max_tokens, 250);
    assert.equal("temperature" in capturedPayload, false);
    assert.equal("top_p" in capturedPayload, false);
    assert.equal("top_k" in capturedPayload, false);
    assert.deepEqual(
      capturedPayload.messages.map((m) => m.role),
      ["system", "user"]
    );
  } finally {
    globalThis.fetch = origFetch;
  }
}

async function testCustomSkipsGeminiAndCallsWorkersAi() {
  const origFetch = globalThis.fetch;
  let fetchCalled = false;
  let capturedModel = null;
  let capturedInputs = null;

  globalThis.fetch = async () => {
    fetchCalled = true;
    throw new Error("Gemini should not be called for custom DBs");
  };

  try {
    const env = {
      GEMINI_API_KEY: "AIzaFakeGeminiKey",
      AI: {
        async run(model, inputs) {
          capturedModel = model;
          capturedInputs = inputs;
          return { response: "```sql\nSELECT * FROM custom_tbl;\n```" };
        },
      },
    };
    const resp = await worker.fetch(
      makeRequest("https://example.pages.dev/api/llm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          db_id: "my_private_csv",
          is_custom: true,
          system_prompt: "Private schema",
          user_prompt: "Question: Show rows",
        }),
      }),
      env
    );
    assert.equal(resp.status, 200);
    const data = await resp.json();
    assert.equal(fetchCalled, false);
    assert.equal(data.provider, "cloudflare");
    assert.equal(data.model, "@cf/qwen/qwen2.5-coder-32b-instruct");
    assert.equal(data.fallback_used, false);
    assert.equal(data.sql, "SELECT * FROM custom_tbl;");
    assert.equal(capturedModel, "@cf/qwen/qwen2.5-coder-32b-instruct");
    assert.equal(capturedInputs.temperature, 0);
    assert.equal(capturedInputs.max_tokens, 250);
  } finally {
    globalThis.fetch = origFetch;
  }
}

async function testGemini429FailsOverToWorkersAiChoicesShape() {
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    return new Response("Quota exceeded for AIzaSecretKeyInUpstreamBody", { status: 429 });
  };

  try {
    const env = {
      GEMINI_API_KEY: "AIzaSecretKeyInUpstreamBody",
      AI: {
        async run() {
          return {
            choices: [
              {
                message: {
                  content: "SELECT COUNT(*) FROM employees;",
                },
              },
            ],
          };
        },
      },
    };
    const resp = await worker.fetch(
      makeRequest("https://example.pages.dev/api/llm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          db_id: "hr",
          is_custom: false,
          system_prompt: "HR schema",
          user_prompt: "Count employees",
        }),
      }),
      env
    );
    assert.equal(resp.status, 200);
    const data = await resp.json();
    assert.equal(data.provider, "cloudflare");
    assert.equal(data.fallback_used, true);
    assert.equal(data.sql, "SELECT COUNT(*) FROM employees;");
  } finally {
    globalThis.fetch = origFetch;
  }
}

async function testUpstreamErrorsSanitizedWithoutLeakingKeys() {
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    return new Response("Denied with key AIzaLeakedToken12345 at https://internal.url", { status: 500 });
  };

  try {
    const env = {
      GEMINI_API_KEY: "AIzaLeakedToken12345",
      AI: {
        async run() {
          throw new Error("CF failure mentioning AIzaLeakedToken12345");
        },
      },
    };
    const resp = await worker.fetch(
      makeRequest("https://example.pages.dev/api/llm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          db_id: "hr",
          is_custom: false,
          system_prompt: "HR schema",
          user_prompt: "Count employees",
        }),
      }),
      env
    );
    assert.equal(resp.status, 503);
    const raw = await resp.text();
    assert.equal(raw.includes("AIza"), false);
    assert.equal(raw.includes("internal.url"), false);
    const data = JSON.parse(raw);
    assert.equal(data.error, "Upstream rate limit or provider unavailable");
  } finally {
    globalThis.fetch = origFetch;
  }
}

function testWorkersAiResponseShapes() {
  assert.equal(extractWorkersAiText({ response: "SELECT 1" }), "SELECT 1");
  assert.equal(
    extractWorkersAiText({ choices: [{ message: { content: "SELECT 2" } }] }),
    "SELECT 2"
  );
  assert.equal(extractWorkersAiText({ output_text: "SELECT 3" }), "SELECT 3");
  assert.equal(
    extractWorkersAiText({
      output: [
        { type: "reasoning", text: "hidden chain of thought" },
        {
          type: "message",
          content: [
            { type: "reasoning", text: "ignored" },
            { type: "output_text", text: "SELECT 4;" },
          ],
        },
      ],
    }),
    "SELECT 4;"
  );
  assert.equal(
    cleanSqlOutput("<think>thought</think>\n```sql\nSELECT 5;\n```"),
    "SELECT 5;"
  );
}

await testAssetsPassthrough();
await testHealthEndpoint();
await testOversizedBodyRejected();
await testBuiltinCallsGeminiWithCleanParams();
await testCustomSkipsGeminiAndCallsWorkersAi();
await testGemini429FailsOverToWorkersAiChoicesShape();
await testUpstreamErrorsSanitizedWithoutLeakingKeys();
testWorkersAiResponseShapes();
console.log("ALL _worker.js MOCK TESTS PASSED (8/8)");
