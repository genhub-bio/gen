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
        if query:
            started = time.time()
            matches = page.evaluate("(q) => window.search(q)", query)
            print(
                f"search {query!r}: {round((time.time() - started) * 1000)} ms, {len(matches)} matches:",
                [match["label"] for match in matches],
            )
            page.wait_for_timeout(300)
            page.screenshot(path=f"{out}-search.png")
    except Exception as error:
        print("FAILED", str(error)[:800])
    print(page.inner_text("#log"))
    browser.close()
