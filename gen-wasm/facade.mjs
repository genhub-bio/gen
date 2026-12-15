const genViewerWasmFactory = createGenViewerWasm;
const genericViewerError = "Gen could not complete the graph command";
const safeViewerErrors = new WeakSet();

const sanitizeViewerMessage = (message) =>
  message
    .replace(/[\u0000-\u001f\u007f]/gu, " ")
    .replace(/\bBearer\s+[^\s]+/giu, "Bearer [redacted]")
    .replace(/\b(?:https?|gcs):\/\/[^\s"'<>]+/giu, (value) => {
      try {
        const url = new URL(value);
        const pathname = url.pathname.replace(
          /(\/dolt\/)[^/]+(?=\/(?:publish|abort)(?:\/|$))/giu,
          "$1[redacted]",
        );
        const hasPrivateUrlData =
          url.search || url.hash || url.username || url.password;
        if (!hasPrivateUrlData && pathname === url.pathname) {
          return value;
        }

        const origin =
          url.origin === "null" ? `${url.protocol}//${url.host}` : url.origin;
        return origin + pathname + (hasPrivateUrlData ? "?[redacted]" : "");
      } catch {
        return "[remote resource]";
      }
    })
    .replace(
      /((?:capability|access[_-]?token|token|credential|signature|sig|api[_-]?key|password)=)[^&\s]+/giu,
      "$1[redacted]",
    )
    .trim() || genericViewerError;

export class GenViewerError extends Error {
  constructor(message) {
    super(
      typeof message === "string"
        ? sanitizeViewerMessage(message)
        : genericViewerError,
    );
    this.name = "GenViewerError";
    safeViewerErrors.add(this);
  }
}

const exposeSafeErrors = (operation) => async (...args) => {
  try {
    return await operation(...args);
  } catch (error) {
    if (safeViewerErrors.has(error)) {
      throw error;
    }
    throw new GenViewerError(genericViewerError);
  }
};

const requireOptions = (options) => {
  if (typeof options !== "object" || options === null || Array.isArray(options)) {
    throw new GenViewerError(
      "A graph command requires an options object",
    );
  }
  return options;
};

const base64ToBytes = (encoded) => {
  const binary = atob(encoded);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return bytes;
};

/**
 * Loads the Gen graph viewer. Gen reads the graph from cloud storage with a scoped read
 * capability and draws it, so call it from a worker: the reads block while they wait.
 */
export const createGenViewer = exposeSafeErrors(async (options = {}) => {
  if (
    !options ||
    typeof options.serverUrl !== "string" ||
    new URL(options.serverUrl).origin !== options.serverUrl ||
    options.serverUrl !== self.location.origin
  ) {
    throw new GenViewerError(
      "GenHub's application URL must match the browser origin",
    );
  }
  const serverUrl = options.serverUrl;
  const wasm = await genViewerWasmFactory({
    serverUrl,
    locateFile: (path, prefix) => {
      const wasmPath = path.endsWith("gen_browser_actions.wasm")
        ? "gen_actions.wasm"
        : path;
      return options.locateFile
        ? options.locateFile(wasmPath, prefix)
        : new URL(wasmPath, prefix || import.meta.url).href;
    },
  });

  const run = (command, body) => {
    const request = JSON.stringify({ ...body, command });
    const requestPointer = wasm.stringToNewUTF8(request);
    let responsePointer = 0;
    try {
      responsePointer = wasm._genhub_viewer_command(requestPointer);
      if (responsePointer === 0) {
        throw new GenViewerError(genericViewerError);
      }
      const response = JSON.parse(wasm.UTF8ToString(responsePointer));
      if (response.ok !== true) {
        throw new GenViewerError(
          typeof response.error === "string" ? response.error : genericViewerError,
        );
      }
      return response.result;
    } finally {
      if (responsePointer !== 0) wasm._genhub_free_string(responsePointer);
      wasm._free(requestPointer);
    }
  };

  return {
    /** Opens a block group by `blockGroupId`, or a sample's by `collection` and `sample`. */
    openViewer: exposeSafeErrors(async (action) =>
      run("openViewer", { ...requireOptions(action), serverUrl }),
    ),
    closeViewer: exposeSafeErrors(async (viewerId) =>
      run("closeViewer", { viewerId }),
    ),
    /** PNG bytes of the graph; `fullViewport` keeps the interactive frame's layout. */
    renderViewer: exposeSafeErrors(async (viewerId, view) => {
      const { png } = run("renderViewer", { ...requireOptions(view), viewerId });
      return base64ToBytes(png);
    }),
    viewerHitRegions: exposeSafeErrors(async (viewerId, view) =>
      run("viewerHitRegions", { ...requireOptions(view), viewerId }),
    ),
    moveViewer: exposeSafeErrors(async (viewerId, dx, dy) =>
      run("moveViewer", { viewerId, dx, dy }),
    ),
    zoomViewerIn: exposeSafeErrors(async (viewerId) =>
      run("zoomViewerIn", { viewerId }),
    ),
    zoomViewerOut: exposeSafeErrors(async (viewerId) =>
      run("zoomViewerOut", { viewerId }),
    ),
    clickViewer: exposeSafeErrors(async (viewerId, col, row) =>
      run("clickViewer", { viewerId, col, row }),
    ),
    setViewerDetail: exposeSafeErrors(async (viewerId, detail) =>
      run("setViewerDetail", { viewerId, detail }),
    ),
    nextViewerPage: exposeSafeErrors(async (viewerId) =>
      run("nextViewerPage", { viewerId }),
    ),
    previousViewerPage: exposeSafeErrors(async (viewerId) =>
      run("previousViewerPage", { viewerId }),
    ),
    listViewerTracks: exposeSafeErrors(async (viewerId) =>
      run("listViewerTracks", { viewerId }),
    ),
    setViewerTrack: exposeSafeErrors(async (viewerId, kind, id, enabled) =>
      run("setViewerTrack", { viewerId, kind, id, enabled }),
    ),
    searchViewer: exposeSafeErrors(async (viewerId, query) =>
      run("searchViewer", { viewerId, query }),
    ),
    selectViewerMatch: exposeSafeErrors(async (viewerId, index) =>
      run("selectViewerMatch", { viewerId, index }),
    ),
  };
});

export default createGenViewer;
