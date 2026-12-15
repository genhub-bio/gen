# Graph viewer test page

A manual harness for `createGenViewer`. It loads the wasm module in a worker, opens a block
group through a read capability, renders PNG frames and times pan, zoom and detail changes.

1. Build `gen_actions.js` and `gen_actions.wasm` with `gen-python/build-browser-actions.sh`.
2. Copy them with `index.html` and `worker.mjs` into a directory the GenHub dev server serves
   (for example `frontend/public/viewer-test/`). The page must share GenHub's origin.
3. `probe.py '<openViewer options as JSON>' <screenshot prefix> [region query]` drives it with Playwright,
   for example `{"namespace":"admin","slug":"big-repo","collection":"big-repo","sample":"default"}`.
   With a query it also runs a region search, shows the first match and saves
   `<prefix>-search.png`.
4. In the page, type a region (`chr1:100-200`), annotation, accession or path name in the box
   and press search. The first match is shown and every match gets a button; one on another
   block group of the sample is marked with its name and must be opened from that page.
5. Annotation groups and files of the open page appear as checkboxes above the frame. Groups
   start ticked and files start unticked, because a file doesn't record which sample it was
   written against. Ticking one switches that track, redraws and repeats the last search, which
   covers only the ticked tracks. `probe.py` also times the render after switching each track,
   and with a query prints what the search finds with every track off, each one on alone, and
   all on.
