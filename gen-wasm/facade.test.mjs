import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import { readFile } from "node:fs/promises";

const SERVER_URL = "https://genhub.example";
const originalGlobals = new Map(
  ["self", "__genViewerWasmFactory"].map((name) => [
    name,
    Object.getOwnPropertyDescriptor(globalThis, name),
  ]),
);

const facadeSource = await readFile(new URL("./facade.mjs", import.meta.url), "utf8");
const facadeModuleSource = `const createGenViewerWasm = (...args) =>
  globalThis.__genViewerWasmFactory(...args);\n${facadeSource}`;
const facadeModuleUrl = `data:text/javascript;base64,${Buffer.from(
  facadeModuleSource,
).toString("base64")}`;
const facade = await import(facadeModuleUrl);

afterEach(() => {
  for (const [name, descriptor] of originalGlobals) {
    if (descriptor === undefined) {
      delete globalThis[name];
    } else {
      Object.defineProperty(globalThis, name, descriptor);
    }
  }
});

const wasmResponse = (response, requests = []) => ({
  stringToNewUTF8: (request) => {
    requests.push(JSON.parse(request));
    return 1;
  },
  _genhub_viewer_command: () => 2,
  UTF8ToString: () => JSON.stringify(response),
  _genhub_free_string: () => {},
  _free: () => {},
});

const installBrowser = ({
  wasmFactory = async () => wasmResponse({ ok: true, result: { viewerId: 1 } }),
} = {}) => {
  globalThis.self = { location: { origin: SERVER_URL } };
  globalThis.__genViewerWasmFactory = wasmFactory;
};

const createClient = (options = {}) =>
  facade.createGenViewer({
    serverUrl: SERVER_URL,
    locateFile: (path) => `https://genhub.example/viewer/${path}`,
    ...options,
  });

const assertSafeRejection = async (promise, expectedMessage, secretValues = []) => {
  await assert.rejects(promise, (error) => {
    assert.ok(error instanceof facade.GenViewerError);
    assert.equal(error.name, "GenViewerError");
    assert.equal(error.message, expectedMessage);
    assert.equal(Object.hasOwn(error, "cause"), false);

    const serializedError = JSON.stringify({
      name: error.name,
      message: error.message,
      stack: error.stack,
    });
    for (const secretValue of secretValues) {
      assert.equal(error.message.includes(secretValue), false);
      assert.equal(error.stack.includes(secretValue), false);
      assert.equal(serializedError.includes(secretValue), false);
    }
    return true;
  });
};

test("test_create_gen_viewer_rejects_other_origins", async () => {
  installBrowser();

  await assertSafeRejection(
    facade.createGenViewer({ serverUrl: "https://other.example" }),
    "GenHub's application URL must match the browser origin",
  );
  await assertSafeRejection(
    facade.createGenViewer({
      serverUrl:
        "https://private-user:private-password@invalid.example?sig=private-signature",
    }),
    "GenHub's application URL must match the browser origin",
    ["private-user", "private-password", "private-signature"],
  );
});

test("test_open_viewer_sends_the_server_url_and_locates_the_renamed_wasm", async () => {
  const requests = [];
  let wasmOptions;
  installBrowser({
    wasmFactory: async (options) => {
      wasmOptions = options;
      return wasmResponse({ ok: true, result: { viewerId: 7 } }, requests);
    },
  });
  const viewer = await createClient();

  assert.deepEqual(await viewer.openViewer({ namespace: "alice", slug: "sample" }), {
    viewerId: 7,
  });
  assert.deepEqual(requests, [
    { namespace: "alice", slug: "sample", serverUrl: SERVER_URL, command: "openViewer" },
  ]);
  assert.equal(
    wasmOptions.locateFile("gen_browser_actions.wasm", ""),
    "https://genhub.example/viewer/gen_actions.wasm",
  );
  await assertSafeRejection(
    viewer.openViewer(null),
    "A graph command requires an options object",
  );
});

test("test_render_viewer_decodes_the_png", async () => {
  installBrowser({
    wasmFactory: async () =>
      wasmResponse({ ok: true, result: { png: Buffer.from([137, 80, 78, 71]).toString("base64") } }),
  });
  const viewer = await createClient();

  assert.deepEqual(
    Array.from(await viewer.renderViewer(1, { width: 10, height: 10 })),
    [137, 80, 78, 71],
  );
});

test("test_viewer_methods_sanitize_wasm_response_errors", async () => {
  const rawError =
    "Read failed at https://storage.example/graph?X-Amz-Signature=remote-secret with Bearer private-token";
  const safeError =
    "Read failed at https://storage.example/graph?[redacted] with Bearer [redacted]";
  installBrowser({
    wasmFactory: async () => wasmResponse({ ok: false, error: rawError }),
  });
  const viewer = await createClient();

  await assertSafeRejection(viewer.openViewer({ namespace: "alice", slug: "sample" }), safeError, [
    "remote-secret",
    "private-token",
  ]);
  await assertSafeRejection(viewer.searchViewer(1, "thrA"), safeError, [
    "remote-secret",
    "private-token",
  ]);
});

test("test_startup_failures_are_generic_and_runtime_callbacks_are_not_forwarded", async () => {
  const secretValues = ["runtime-secret", "cause-secret"];
  const rawError = new Error(`WASM startup failed with ${secretValues[0]}`, {
    cause: new Error(secretValues[1]),
  });
  let wasmOptions;
  installBrowser({
    wasmFactory: async (options) => {
      wasmOptions = options;
      throw rawError;
    },
  });
  const onAbort = () => {
    throw new Error("The raw Emscripten callback should not be forwarded");
  };

  await assertSafeRejection(
    createClient({ onAbort, preRun: [onAbort] }),
    "Gen could not complete the graph command",
    secretValues,
  );
  assert.deepEqual(Object.keys(wasmOptions).sort(), ["locateFile", "serverUrl"]);
});

test("test_unexpected_wasm_runtime_exceptions_are_generic", async () => {
  const secretValues = ["runtime-secret", "resource-secret"];
  installBrowser({
    wasmFactory: async () => ({
      stringToNewUTF8: () => 1,
      _genhub_viewer_command: () => {
        throw new Error(
          `runtime failed with ${secretValues[0]} at https://storage.example/file?sig=${secretValues[1]}`,
        );
      },
      _genhub_free_string: () => {},
      _free: () => {},
    }),
  });
  const viewer = await createClient();

  await assertSafeRejection(
    viewer.zoomViewerIn(1),
    "Gen could not complete the graph command",
    secretValues,
  );
});
