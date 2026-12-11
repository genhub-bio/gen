import { createGenViewer } from "./gen_actions.js";

let viewer;
const timed = async (label, work) => {
  const started = performance.now();
  const value = await work();
  postMessage({ type: "log", label, ms: Math.round(performance.now() - started) });
  return value;
};

onmessage = async ({ data }) => {
  try {
    if (data.type === "init") {
      viewer = await timed("load wasm", () => createGenViewer({ serverUrl: data.serverUrl }));
      postMessage({ type: "ready" });
    } else {
      const { call, args, id } = data;
      const value = await timed(call, () => viewer[call](...args));
      postMessage({ type: "result", id, value });
    }
  } catch (error) {
    postMessage({ type: "error", id: data.id, message: String(error && error.message || error) });
  }
};
