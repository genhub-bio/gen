# Graph viewer test page

A manual harness for `createGenViewer`. It loads the wasm module in a worker, opens a block
group through a read capability, renders PNG frames and times pan, zoom and detail changes.

1. Build `gen_actions.js` and `gen_actions.wasm` with `gen-python/build-browser-actions.sh`.
2. Copy them with `index.html` and `worker.mjs` into a directory the GenHub dev server serves
   (for example `frontend/public/viewer-test/`). The page must share GenHub's origin.
3. `probe.py '<openViewer options as JSON>' <screenshot prefix>` drives it with Playwright,
   for example `{"namespace":"admin","slug":"big-repo","collection":"big-repo","sample":"default"}`.
