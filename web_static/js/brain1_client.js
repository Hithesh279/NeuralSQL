let worker = null;
let ready = false;
let currentStatus = { state: "idle", text: "Brain #1: Idle" };
let initPromise = null;
let initResolve = null;
let initReject = null;
let statusListener = null;
let reqSeq = 0;
const pendingRuns = new Map();

function notifyStatus(state, text) {
  currentStatus = { state, text };
  if (statusListener) {
    statusListener(currentStatus);
  }
}

function resetWorkerState(errMsg) {
  ready = false;
  if (worker) {
    worker.terminate();
    worker = null;
  }
  for (const [, entry] of pendingRuns.entries()) {
    entry.reject(new Error(errMsg || "Brain #1 worker terminated."));
  }
  pendingRuns.clear();
  if (initReject) {
    initReject(new Error(errMsg || "Brain #1 worker failed."));
    initResolve = null;
    initReject = null;
  }
  initPromise = null;
}

function attachWorkerHandlers(w) {
  w.addEventListener("message", (event) => {
    const msg = event.data || {};
    if (msg.type === "status") {
      ready = msg.state === "ready";
      notifyStatus(msg.state, msg.text || "Brain #1: Loading");
      if (msg.state === "ready" && initResolve) {
        initResolve(true);
        initResolve = null;
        initReject = null;
      } else if (msg.state === "error" && initReject) {
        initReject(new Error(msg.text || "Brain #1 worker failed to load."));
        initResolve = null;
        initReject = null;
        initPromise = null;
      }
      return;
    }

    if (msg.type === "result") {
      const pending = pendingRuns.get(msg.id);
      if (!pending) return;
      pendingRuns.delete(msg.id);
      if (msg.ok) {
        pending.resolve(msg.data);
      } else {
        pending.reject(new Error(msg.error || "Brain #1 execution error."));
      }
    }
  });

  w.addEventListener("error", (err) => {
    const msg = err?.message || "Brain #1 worker crashed.";
    notifyStatus("error", "Brain #1 Error");
    resetWorkerState(msg);
  });
}

export function isBrain1Ready() {
  return ready;
}

export function getBrain1Status() {
  return currentStatus;
}

export function initBrain1Worker(onStatus = null) {
  if (onStatus) {
    statusListener = onStatus;
  }
  if (ready && worker) {
    if (statusListener) statusListener(currentStatus);
    return Promise.resolve(true);
  }
  if (initPromise) {
    if (statusListener) statusListener(currentStatus);
    return initPromise;
  }

  initPromise = new Promise((resolve, reject) => {
    initResolve = resolve;
    initReject = reject;
  });

  notifyStatus("loading", "Brain #1: Loading");
  if (worker) {
    worker.terminate();
  }
  worker = new Worker(new URL("./brain1_worker.js", import.meta.url));
  attachWorkerHandlers(worker);
  worker.postMessage({ type: "init" });
  return initPromise;
}

export async function runBrain1Query(payload, onStatus = null) {
  await initBrain1Worker(onStatus);
  if (!worker) {
    throw new Error("Brain #1 worker is unavailable.");
  }
  const id = ++reqSeq;
  return new Promise((resolve, reject) => {
    pendingRuns.set(id, { resolve, reject });
    worker.postMessage({ type: "run", id, payload });
  });
}
