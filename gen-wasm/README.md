# Browser graph viewer

`gen-browser-actions` builds gen's graph viewer as a JavaScript module and WebAssembly for
GenHub's repository pages. It uses the same lazy graph controller and PNG rasterizer as
`gen view` and the Jupyter widget. The viewer opens a repository directly from cloud storage
through `open_browser_graph`, with a scoped read capability from GenHub, and reads only the
parts of the graph it draws. It does not clone the repository or run notebook Python.

Build the module with the same Pyodide Emscripten environment as the browser gen wheel:

```sh
gen-python/build-browser-actions.sh /path/to/output
```

Set `PYODIDE_XBUILDENV_PATH` to the cross-build environment. If Emscripten is installed
separately, set `EMSDK` to its directory; otherwise the build uses the SDK inside the selected
Pyodide release. Both layouts require Emscripten 5.0.3.

The output directory contains `gen_actions.js` and `gen_actions.wasm`. The reads block while
they wait for storage, so load the module in a worker:

```js
import { createGenViewer } from "./gen_actions.js";

const client = await createGenViewer({
  serverUrl: self.location.origin,
  locateFile: (path) => new URL(`./${path}`, import.meta.url).href,
});
const { viewerId } = await client.openViewer({
  namespace: "alice",
  slug: "sample",
  collection: "main",
  sample: "design",
});
const png = await client.renderViewer(viewerId, { width: 960, height: 540 });
```

`openViewer` opens a block group by `blockGroupId`, or each block group of a sample as a page
by `collection` and `sample`. The client then has commands to render, list hit regions, pan,
zoom, click, change the detail level, step between pages, list and switch annotation tracks,
search, select a search match and close. Each command runs inside the module and returns JSON;
`renderViewer` returns PNG bytes. Methods reject with `GenViewerError`, whose message has URLs
with query strings, bearer tokens and signed parameters redacted. Unexpected startup and runtime
failures get a generic message.

## Graph comparisons

Pass a `diff` selection to `openViewer` to draw a change instead of a single graph. The viewer
supports the same commands, each disconnected region is its own page, and the PNG includes the
change legend.

```js
const { viewerId } = await client.openViewer({
  namespace: "alice",
  slug: "sample",
  diff: {
    collection: "main", sample: "design", blockGroup: "chr1",
    sourceBranch: "analysis", targetBranch: "main",
  },
});
```

This shows the source branch since the merge base. For a single commit, replace both branch
fields with `operation` containing the commit hash. The baseline is its first parent, or the
empty graph for a root commit. An optional `change` field selects `added`, `removed` or
`modified` when multiple entries share a name.

For a sample comparison, supply `baseSample` in place of the revision fields. The selected
`sample` is the query. Both graphs come from the same collection on the branch passed to
`openViewer`.

## Tests

```sh
cargo test -p gen-browser-actions
node --test gen-wasm/facade.test.mjs
```

`viewer-test/` is a manual browser harness for the built module.
