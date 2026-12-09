import { ServiceWorkerMLCEngineHandler } from "https://esm.run/@mlc-ai/web-llm@0.2.87";

new ServiceWorkerMLCEngineHandler();

self.addEventListener("install", () => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});
