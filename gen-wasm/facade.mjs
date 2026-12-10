const genActionsWasmFactory = createGenActionsWasm;
const genericActionError = "Gen repository action failed";
const safeActionErrors = new WeakSet();

const sanitizeRepositoryActionMessage = (message) =>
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
    .trim() || genericActionError;

export class GenRepositoryActionError extends Error {
  constructor(message) {
    super(
      typeof message === "string"
        ? sanitizeRepositoryActionMessage(message)
        : genericActionError,
    );
    this.name = "GenRepositoryActionError";
    safeActionErrors.add(this);
  }
}

const exposeSafeErrors = (operation) => async (...args) => {
  try {
    return await operation(...args);
  } catch (error) {
    if (safeActionErrors.has(error)) {
      throw error;
    }
    throw new GenRepositoryActionError(genericActionError);
  }
};

const requireAction = (action) => {
  if (typeof action !== "object" || action === null || Array.isArray(action)) {
    throw new GenRepositoryActionError(
      "A repository action requires an options object",
    );
  }
  return action;
};

const repositoryPath = (namespace, slug) =>
  `/api/repos/${encodeURIComponent(namespace)}/${encodeURIComponent(slug)}`;

const readJson = async (url, errorMessage) => {
  const response = await fetch(url, {
    credentials: "same-origin",
    cache: "no-store",
    redirect: "error",
  });
  if (!response.ok) throw new GenRepositoryActionError(errorMessage);
  return response.json();
};

const currentUser = async (serverUrl) => {
  const user = await readJson(
    new URL("/api/user", serverUrl),
    "Sign in to GenHub before changing this repository",
  );
  if (
    typeof user !== "object" ||
    user === null ||
    typeof user.name !== "string" ||
    typeof user.username !== "string"
  ) {
    throw new GenRepositoryActionError(
      "GenHub did not return the signed-in user identity",
    );
  }
  return {
    committer: user.name,
    email: `${user.username}@users.noreply.genhub.bio`,
  };
};

const repositoryDetails = async (serverUrl, namespace, slug) => {
  const path = repositoryPath(namespace, slug);
  const repository = await readJson(
    new URL(path, serverUrl),
    "Could not read the repository details",
  );
  if (typeof repository !== "object" || repository === null) {
    throw new GenRepositoryActionError("GenHub returned invalid repository details");
  }
  const branches = await readJson(
    new URL(`${path}/branches`, serverUrl),
    "Could not check the repository branches",
  );
  if (
    !Array.isArray(branches) ||
    !branches.every((branch) => typeof branch === "string")
  ) {
    throw new GenRepositoryActionError("GenHub returned an invalid branch list");
  }
  return {
    defaultBranch:
      typeof repository.default_branch === "string"
        ? repository.default_branch
        : "main",
    initialized: repository.initialized === true,
    branches,
  };
};

export const createGenActions = exposeSafeErrors(async (options = {}) => {
  if (
    !options ||
    typeof options.serverUrl !== "string" ||
    options.serverUrl.length === 0
  ) {
    throw new GenRepositoryActionError("GenHub's application URL is required");
  }

  let appUrl;
  try {
    appUrl = new URL(options.serverUrl);
  } catch {
    throw new GenRepositoryActionError(
      "GenHub's application URL must match the browser origin",
    );
  }
  const serverUrl = appUrl.origin;
  if (
    !new Set(["http:", "https:"]).has(appUrl.protocol) ||
    options.serverUrl !== serverUrl ||
    serverUrl !== self.location.origin
  ) {
    throw new GenRepositoryActionError(
      "GenHub's application URL must match the browser origin",
    );
  }

  const user = await currentUser(serverUrl);
  const wasm = await genActionsWasmFactory({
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

  const run = async (command, action) => {
    const actionOptions = requireAction(action);
    const request = JSON.stringify({
      ...actionOptions,
      command,
      serverUrl,
      ...user,
    });
    const requestPointer = wasm.stringToNewUTF8(request);
    let responsePointer = 0;
    try {
      responsePointer = wasm._genhub_repository_command(requestPointer);
      if (responsePointer === 0) {
        throw new GenRepositoryActionError(
          "Gen could not complete the repository action",
        );
      }
      const response = JSON.parse(wasm.UTF8ToString(responsePointer));
      if (response.ok !== true || !response.result) {
        throw new GenRepositoryActionError(
          typeof response.error === "string"
            ? response.error
            : genericActionError,
        );
      }
      return response.result;
    } finally {
      if (responsePointer !== 0) wasm._genhub_free_string(responsePointer);
      wasm._free(requestPointer);
    }
  };

  return {
    initializeRepository: exposeSafeErrors(async (action) => {
      const actionOptions = requireAction(action);
      const details = await repositoryDetails(
        serverUrl,
        actionOptions.namespace,
        actionOptions.slug,
      );
      if (details.initialized || details.branches.length > 0) {
        throw new GenRepositoryActionError(
          "Only an empty repository can be initialized",
        );
      }
      if (
        actionOptions.branch &&
        actionOptions.branch !== details.defaultBranch
      ) {
        throw new GenRepositoryActionError(
          "Repository initialization must use its configured default branch",
        );
      }
      return run("initializeRepository", {
        ...actionOptions,
        branch: details.defaultBranch,
      });
    }),
    createRepositoryBranch: exposeSafeErrors((action) =>
      run("createRepositoryBranch", action),
    ),
    mergeRepositoryBranches: exposeSafeErrors((action) =>
      run("mergeRepositoryBranches", action),
    ),
  };
});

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
    throw new GenRepositoryActionError(
      "GenHub's application URL must match the browser origin",
    );
  }
  const serverUrl = options.serverUrl;
  const wasm = await genActionsWasmFactory({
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
        throw new GenRepositoryActionError("Gen could not complete the graph command");
      }
      const response = JSON.parse(wasm.UTF8ToString(responsePointer));
      if (response.ok !== true) {
        throw new GenRepositoryActionError(
          typeof response.error === "string" ? response.error : genericActionError,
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
      run("openViewer", { ...requireAction(action), serverUrl }),
    ),
    closeViewer: exposeSafeErrors(async (viewerId) =>
      run("closeViewer", { viewerId }),
    ),
    /** PNG bytes of the graph; `fullViewport` keeps the interactive frame's layout. */
    renderViewer: exposeSafeErrors(async (viewerId, view) => {
      const { png } = run("renderViewer", { ...requireAction(view), viewerId });
      return base64ToBytes(png);
    }),
    viewerHitRegions: exposeSafeErrors(async (viewerId, view) =>
      run("viewerHitRegions", { ...requireAction(view), viewerId }),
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

export default createGenActions;
