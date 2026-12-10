importScripts("https://cdn.jsdelivr.net/pyodide/v0.27.5/full/pyodide.js");

const PYODIDE_INDEX_URL = "https://cdn.jsdelivr.net/pyodide/v0.27.5/full/";
const BRAIN1_FILES = [
  "preprocessor.py",
  "ast_grammar.py",
  "synthesizers.py",
  "router.py",
  "sandbox_audit.py",
  "schema_descriptions.json",
  "brain1_entry.py",
];

let pyodideInstance = null;
let brain1Module = null;
let initPromise = null;

function postStatus(state, text) {
  self.postMessage({ type: "status", state, text });
}

async function fetchBrain1Sources() {
  return Promise.all(
    BRAIN1_FILES.map(async (filename) => {
      const url = new URL(`../py/${filename}`, self.location.href).href;
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Failed to fetch ${filename} (${resp.status})`);
      }
      const content = await resp.text();
      return [filename, content];
    })
  );
}

async function initRuntime() {
  if (brain1Module) {
    return brain1Module;
  }
  if (initPromise) {
    return initPromise;
  }

  initPromise = (async () => {
    postStatus("loading", "Brain #1: Loading");
    const sourcesPromise = fetchBrain1Sources();
    const pyodide = await loadPyodide({ indexURL: PYODIDE_INDEX_URL });
    pyodideInstance = pyodide;

    await pyodide.loadPackage(["sqlite3", "micropip"]);
    postStatus("loading", "Brain #1: sqlglot");
    const micropip = pyodide.pyimport("micropip");
    const [, loaded] = await Promise.all([micropip.install("sqlglot"), sourcesPromise]);

    pyodide.FS.mkdirTree("/py");
    for (const [filename, content] of loaded) {
      pyodide.FS.writeFile(`/py/${filename}`, content, { encoding: "utf8" });
    }

    pyodide.runPython('import sys; sys.path.insert(0, "/py") if "/py" not in sys.path else None');
    const mod = pyodide.pyimport("brain1_entry");
    mod.init_brain1("/py");
    brain1Module = mod;
    postStatus("ready", "Brain #1 Ready");
    return brain1Module;
  })();

  try {
    return await initPromise;
  } catch (err) {
    initPromise = null;
    postStatus("error", "Brain #1 Error");
    throw err;
  }
}

self.addEventListener("message", async (event) => {
  const msg = event.data || {};
  if (msg.type === "init") {
    try {
      await initRuntime();
    } catch (err) {
      self.postMessage({ type: "status", state: "error", text: err?.message || "Brain #1 Init Error" });
    }
    return;
  }

  if (msg.type === "run") {
    try {
      const mod = await initRuntime();
      const rawJson = mod.run_brain1_query(JSON.stringify(msg.payload || {}));
      const parsed = JSON.parse(String(rawJson));
      self.postMessage({ type: "result", id: msg.id, ok: true, data: parsed });
    } catch (err) {
      self.postMessage({
        type: "result",
        id: msg.id,
        ok: false,
        error: err?.message || String(err),
      });
    }
  }
});
