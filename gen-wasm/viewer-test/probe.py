import sys
import json
import time
from playwright.sync_api import sync_playwright

open_args = json.loads(sys.argv[1])
out = sys.argv[2]
query = sys.argv[3] if len(sys.argv) > 3 else None
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1300, "height": 800})
    page.on("pageerror", lambda e: print("pageerror:", str(e)[:300]))
    page.on(
        "console", lambda m: m.type == "error" and print("console error:", m.text[:200])
    )
    page.goto("http://localhost:5173/viewer-test/index.html")
    try:
        result = page.evaluate("(args) => window.run(args)", open_args)
        print(
            "opened",
            result["opened"]["pageName"],
            result["opened"]["pageCount"],
            "png bytes",
            result["bytes"],
        )
        viewer_id = result["opened"]["viewerId"]
        page.screenshot(path=f"{out}-0.png")
        steps = [
            ("moveViewer", [viewer_id, 20, 0]),
            ("zoomViewerIn", [viewer_id]),
            ("moveViewer", [viewer_id, -10, 3]),
            ("zoomViewerOut", [viewer_id]),
            ("setViewerDetail", [viewer_id, "full"]),
        ]
        for index, (name, args) in enumerate(steps, 1):
            started = time.time()
            page.evaluate("([n,a]) => window.viewer.call(n, ...a)", [name, args])
            png = page.evaluate(
                """async (id) => (await window.viewer.call('renderViewer', id, {cols:120, rows:30, scale:1, fullViewport:true})).length""",
                viewer_id,
            )
            print(
                f"{name}+render: {round((time.time() - started) * 1000)} ms, {png} bytes"
            )
            if index in (2, 5):
                page.evaluate(
                    """async (id) => { const png = await window.viewer.call('renderViewer', id, {cols:120, rows:30, scale:1, fullViewport:true}); document.getElementById('frame').src = URL.createObjectURL(new Blob([png], {type:'image/png'})); }""",
                    viewer_id,
                )
                page.wait_for_timeout(300)
                page.screenshot(path=f"{out}-{index}.png")
        tracks = page.evaluate("() => window.listTracks()")
        print("tracks:", [(t["kind"], t["name"], t["enabled"]) for t in tracks])
        for track in tracks:
            for enabled in (False, True):
                started = time.time()
                page.evaluate(
                    "([k, i, e]) => window.viewer.call('setViewerTrack', %d, k, i, e)"
                    % viewer_id,
                    [track["kind"], track["id"], enabled],
                )
                size = page.evaluate(
                    "async (id) => (await window.viewer.call('renderViewer', id, {cols:120, rows:30, scale:1, fullViewport:true})).length",
                    viewer_id,
                )
                print(
                    f"track {track['name']!r} {'on' if enabled else 'off'}+render: "
                    f"{round((time.time() - started) * 1000)} ms, {size} bytes"
                )
            page.evaluate(
                "([v, k, i, e]) => window.viewer.call('setViewerTrack', v, k, i, e)",
                [viewer_id, track["kind"], track["id"], track["enabled"]],
            )
        if query:

            def switch(track, enabled):
                page.evaluate(
                    "([v, k, i, e]) => window.viewer.call('setViewerTrack', v, k, i, e)",
                    [viewer_id, track["kind"], track["id"], enabled],
                )

            def found():
                return page.evaluate(
                    """async ([v, q]) => {
                        try { return (await window.viewer.call('searchViewer', v, q)).matches.map((m) => m.label); }
                        catch (error) { return error.message; }
                    }""",
                    [viewer_id, query],
                )

            for track in tracks:
                switch(track, False)
            print(f"search {query!r}, every track off: {found()}")
            for track in tracks:
                switch(track, True)
                print(f"search {query!r}, only {track['name']!r} on: {found()}")
                switch(track, False)
            for track in tracks:
                switch(track, True)
            page.evaluate("() => window.listTracks()")
            started = time.time()
            matches = page.evaluate("(q) => window.search(q)", query)
            print(
                f"search {query!r}, every track on: {round((time.time() - started) * 1000)} ms, "
                f"{len(matches)} matches:",
                [match["label"] for match in matches],
            )
            page.wait_for_timeout(300)
            page.screenshot(path=f"{out}-search.png")
    except Exception as error:
        print("FAILED", str(error)[:800])
    print(page.inner_text("#log"))
    browser.close()
