"""Browser test of the AIXRay web app (headless Chrome through Playwright).

Not part of the pytest suite, because it needs a browser:

    python tests/e2e_ui.py [--aixray build/dev/aixray] [--shots DIR]

Starts the server on a free port and checks, in a real browser:
- unsaved edits are not replaced without a confirmation (example, reproducer);
- clearing benchmark runs asks first;
- tabs follow the ARIA tabs pattern and work from the keyboard;
- diagnostics are buttons that jump to their line;
- leaving the page with edits is blocked (until a new manifest is loaded);
- at 375 px wide nothing overflows the page sideways;
- text colours meet WCAG AA contrast (4.5:1) against their backgrounds.
Exits 1 on the first failed check.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from playwright.sync_api import Dialog, Page, sync_playwright

ROOT = Path(__file__).resolve().parents[2]

CONTRAST_JS = """
() => {
  const lum = (c) => {
    const m = c.match(/rgba?\\(([^)]+)\\)/); if (!m) return null;
    const [r, g, b, a = 1] = m[1].split(',').map(Number);
    return { a, l: [r, g, b].map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; })
      .reduce((s, v, i) => s + v * [0.2126, 0.7152, 0.0722][i], 0) };
  };
  const bgOf = (e) => {
    for (let n = e; n; n = n.parentElement) {
      const b = lum(getComputedStyle(n).backgroundColor);
      if (b && b.a > 0.5) return b.l;
    }
    return 1;
  };
  const bad = [];
  for (const e of document.querySelectorAll('body *')) {
    const s = getComputedStyle(e);
    if (s.visibility === 'hidden' || s.display === 'none' || !e.offsetParent && e.tagName !== 'BODY') continue;
    const own = [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
    if (!own || parseFloat(s.opacity) < 1) continue;
    if (e.closest('button:disabled')) continue;  // disabled controls are exempt (WCAG 1.4.3)
    const fg = lum(s.color); if (!fg) continue;
    const bg = bgOf(e);
    const ratio = (Math.max(fg.l, bg) + 0.05) / (Math.min(fg.l, bg) + 0.05);
    const what = `${e.tagName.toLowerCase()}.${e.className} "${e.textContent.trim().slice(0, 30)}"`;
    if (ratio < 4.5) bad.push(`${what} ${ratio.toFixed(2)}`);
  }
  return bad;
}
"""


def check(cond: bool, what: str) -> None:
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        raise SystemExit(1)


def start_server(aixray: Path) -> tuple[subprocess.Popen[str], str]:
    proc = subprocess.Popen(
        [sys.executable, "-m", "aixray.ui", "--port", "0", "--no-browser", "--aixray", str(aixray)],
        cwd=ROOT / "python",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    deadline = time.time() + 20
    while time.time() < deadline:
        line = proc.stdout.readline()
        m = re.search(r"http://127\.0\.0\.1:\d+/\S*", line)
        if m:
            return proc, m.group(0)
    proc.kill()
    raise SystemExit("server did not start")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aixray", default=str(ROOT / "build/dev/aixray"))
    ap.add_argument("--shots", default="")
    args = ap.parse_args()
    proc, url = start_server(Path(args.aixray))
    dialogs: list[str] = []
    answer = {"accept": False}

    def on_dialog(d: Dialog) -> None:
        dialogs.append(d.message)
        if answer["accept"]:
            d.accept()
        else:
            d.dismiss()

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome")
            page: Page = browser.new_page(viewport={"width": 1280, "height": 860})
            page.on("dialog", on_dialog)
            page.goto(url)
            page.wait_for_selector("text=Ready.")

            # --- unsaved edits ---------------------------------------------------
            original = page.input_value("#manifest")
            page.select_option("#example-select", label="matmul_relu")
            check(not dialogs, "loading an example over an unedited manifest does not ask")
            loaded = page.input_value("#manifest")
            check(loaded != original, "the example was loaded")
            page.fill("#manifest", loaded + " ")
            page.select_option("#example-select", label="mlp_block")
            check(
                len(dialogs) == 1 and "edits will be lost" in dialogs[0], "editing, then loading an example asks first"
            )
            check(page.input_value("#manifest") == loaded + " ", "declining keeps the edits")
            answer["accept"] = True
            page.select_option("#example-select", label="mlp_block")
            check(page.input_value("#manifest") != loaded + " ", "accepting replaces the manifest")
            answer["accept"] = False
            dialogs.clear()

            # --- keyboard-only tabs ----------------------------------------------
            page.focus("#tab-validate")
            page.keyboard.press("ArrowRight")
            check(page.get_attribute("#tab-run", "aria-selected") == "true", "ArrowRight selects the next tab")
            check(page.evaluate("document.activeElement.id") == "tab-run", "focus follows the selected tab")
            check(page.is_visible("#panel-run") and not page.is_visible("#panel-validate"), "its panel is shown")
            page.keyboard.press("End")
            check(page.get_attribute("#tab-benchmark", "aria-selected") == "true", "End selects the last tab")
            page.keyboard.press("ArrowRight")
            check(page.get_attribute("#tab-validate", "aria-selected") == "true", "ArrowRight wraps to the first")
            tabindex = page.eval_on_selector_all(".tab", "ts => ts.map(t => t.tabIndex)")
            check(tabindex == [0, -1, -1, -1, -1], "only the selected tab is in the Tab order")
            outline = page.evaluate("getComputedStyle(document.activeElement).outlineStyle")
            check(outline not in ("none", ""), "the focused tab has a visible outline")

            # --- diagnostics are keyboard-accessible buttons ---------------------
            bad = page.input_value("#manifest").replace('"matmul"', '"matmull"', 1)
            page.fill("#manifest", bad)
            page.keyboard.press("Tab")  # leave the editor
            page.focus("#tab-validate")
            page.keyboard.press("Enter")
            page.click('[data-action="validate"]')
            page.wait_for_selector("button.diag")
            n = page.locator("button.diag").count()
            check(n >= 1, f"diagnostics with a line are buttons ({n})")
            page.focus("button.diag")
            page.keyboard.press("Enter")
            check(page.evaluate("document.activeElement.id") == "manifest", "Enter on a diagnostic jumps to the editor")
            sel = page.evaluate(
                "(() => { const e = document.querySelector('#manifest'); "
                "return e.value.slice(e.selectionStart, e.selectionEnd); })()"
            )
            check("matmull" in sel, "and selects the offending line")
            if args.shots:
                page.screenshot(path=f"{args.shots}/desktop-diagnostics.png")

            # --- clearing benchmark runs asks first ------------------------------
            answer["accept"] = True
            page.select_option("#example-select", label="matmul_relu")
            answer["accept"] = False
            dialogs.clear()
            page.click("#tab-benchmark")
            page.fill('#panel-benchmark [data-field="iterations"]', "3")
            page.fill('#panel-benchmark [data-field="warmup"]', "1")
            page.click('[data-action="benchmark"]')
            page.wait_for_selector("text=MEASURED")
            page.get_by_role("button", name="+ Baseline", exact=True).click()
            check(page.inner_text("#baseline-count") == "1 run", "a run was added to the baseline")
            page.click("#clear-baseline")
            check(len(dialogs) == 1 and "Clear the 1 baseline run" in dialogs[0], "Clear asks before discarding runs")
            check(page.inner_text("#baseline-count") == "1 run", "declining keeps the runs")
            answer["accept"] = True
            page.click("#clear-baseline")
            check(page.inner_text("#baseline-count") == "0 runs", "accepting clears them")
            answer["accept"] = False
            dialogs.clear()
            page.click("#clear-current")
            check(not dialogs, "clearing an empty set does not ask")

            # --- contrast --------------------------------------------------------
            low: list[Any] = page.evaluate(CONTRAST_JS)
            check(not low, "text contrast is at least 4.5:1" + ("" if not low else ": " + "; ".join(low[:8])))

            # --- narrow screen ---------------------------------------------------
            page.set_viewport_size({"width": 375, "height": 800})
            page.click("#tab-compare")
            page.click('[data-action="compare"]')
            page.wait_for_selector(".verdict")
            overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            check(overflow <= 0, f"no sideways scrolling at 375 px (overflow {overflow}px)")
            clipped = page.evaluate(
                "(() => { const n = document.querySelector('.tabs'); const r = n.getBoundingClientRect();"
                " return [...n.children].filter(t => t.getBoundingClientRect().right > r.right + 1 &&"
                " n.scrollWidth <= n.clientWidth).length; })()"
            )
            check(clipped == 0, "every tab is visible or reachable by scrolling the tab bar")
            page.focus("#tab-compare")
            page.keyboard.press("End")
            in_view = page.evaluate(
                "(() => { const t = document.querySelector('#tab-benchmark').getBoundingClientRect();"
                " const n = document.querySelector('.tabs').getBoundingClientRect();"
                " return t.left >= n.left - 1 && t.right <= n.right + 1; })()"
            )
            check(in_view, "the last tab scrolls into view when selected from the keyboard")
            page.click("#tab-compare")
            text_w = page.evaluate("document.querySelector('.verdict .text').getBoundingClientRect().width")
            box_w = page.evaluate("document.querySelector('.verdict').getBoundingClientRect().width")
            check(text_w > 0.6 * box_w, f"the verdict text is not squeezed ({text_w:.0f} of {box_w:.0f}px)")
            graph_gap = page.evaluate(
                "document.querySelector('.graph').getBoundingClientRect().height"
                " - document.querySelector('.graph svg').getBoundingClientRect().height"
            )
            check(graph_gap < 60, f"the graph card has no large blank area ({graph_gap:.0f}px)")
            low = page.evaluate(CONTRAST_JS)
            check(not low, "contrast also holds on the compare result" + ("" if not low else ": " + "; ".join(low[:8])))
            if args.shots:
                page.screenshot(path=f"{args.shots}/narrow-compare.png", full_page=True)

            # --- leaving with unsaved edits asks --------------------------------
            # Headless Chrome under Playwright never shows the native "Leave site?"
            # prompt (not even for a minimal page), so check that the handler
            # cancels the event when, and only when, there are unsaved edits.
            leave = (
                "(() => { const e = new Event('beforeunload', {cancelable: true});"
                " window.dispatchEvent(e); return e.defaultPrevented; })()"
            )
            page.fill("#manifest", page.input_value("#manifest") + " ")
            check(page.evaluate(leave), "leaving with unsaved edits is blocked (browser asks)")
            page.click("#download-manifest-btn")
            check(page.evaluate(leave), "Save does not clear the protection (the download may not complete)")
            answer["accept"] = True
            page.select_option("#example-select", label="mlp_block")
            answer["accept"] = False
            check(not page.evaluate(leave), "a freshly loaded manifest can be left without asking")
            browser.close()
        print("all browser checks passed")
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
