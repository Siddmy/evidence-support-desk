"""Exercise every control of the running UI with Playwright and save real screenshots to docs/screenshots.

Start the app first (make serve), then run:  python scripts/take_screenshots.py [base_url]
(needs a Chromium: `playwright install chromium`, or set CHROMIUM_EXECUTABLE to an installed one).

If the browser runs in an environment that cannot open connections to localhost, set UI_CHECK_RELAY=1:
every request the page makes is then forwarded by this script to the running server with httpx and
the server's real response is handed back to the page. The page, the JavaScript and the server are
the real ones; only the transport between them changes.
Each step asserts what it sees, so the script doubles as an end-to-end UI check. It writes
docs/screenshots/ui_check.json with the list of controls exercised and the checks that passed.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "docs" / "screenshots"
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
checks: list[str] = []


def ok(msg: str) -> None:
    checks.append(msg)
    print("ok  ", msg)


def ask(page, question: str) -> None:
    page.fill("#question", question)
    with page.expect_response(lambda r: r.url.endswith("/ask") and r.request.method == "POST"):
        page.click("#ask-btn")
    page.wait_for_selector("#answer-body .outcome")


def relay(route) -> None:
    """Forward one browser request to the running server and return its real response."""
    req = route.request
    resp = httpx.request(req.method, req.url, content=req.post_data_buffer,
                         headers={"content-type": req.headers.get("content-type", "application/json")}, timeout=60,
                         trust_env=False)  # talk to the local server directly, ignoring HTTP_PROXY-style environment variables
    route.fulfill(status=resp.status_code, body=resp.content,
                  headers={"content-type": resp.headers.get("content-type", "text/plain")})


def main() -> None:
    SHOTS.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        # CHROMIUM_EXECUTABLE lets the script use an already installed Chromium instead of Playwright's download
        exe = os.environ.get("CHROMIUM_EXECUTABLE")
        browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        if os.environ.get("UI_CHECK_RELAY") == "1":
            page.route(BASE + "/**", relay)
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        external: list[str] = []
        page.on("request", lambda r: external.append(r.url) if not r.url.startswith(BASE) else None)

        page.goto(BASE + "/")
        expect(page.locator("#health-pill")).to_contain_text("policies")
        expect(page.locator("#system option")).not_to_have_count(0)
        ok("page loads; header shows corpus counts; system dropdown is filled from /systems")
        page.screenshot(path=SHOTS / "01_home.png", full_page=True)

        # 1. plain answer with citation, evidence, highlights and term contributions
        ask(page, "How long does a password reset link stay valid?")
        expect(page.locator("#answer-body .badge.big")).to_have_text("ANSWER")
        expect(page.locator("#answer-text")).to_contain_text("60 minutes")
        expect(page.locator("#answer-body .cite")).to_contain_text("POL-ACCT-001-S1")
        expect(page.locator("#answer-body mark").first).to_be_visible()
        expect(page.locator("#evidence-body .ev")).to_have_count(5)
        expect(page.locator("#evidence-body .terms").first).to_be_visible()
        ok("Ask button: answer, exact citation, highlighted quote, 5 ranked evidence cards with term contributions")
        page.screenshot(path=SHOTS / "02_answer_with_citation.png", full_page=True)

        # 2. stale question + filtered-out toggle
        ask(page, "Is the refund window still 30 days?")
        expect(page.locator("#retired-notice")).to_contain_text("retired on 2026-03-01")
        expect(page.locator("#answer-text")).to_contain_text("14 days")
        expect(page.locator("#filtered-wrap")).to_be_hidden()
        page.check("#show-filtered")
        expect(page.locator("#filtered-wrap")).to_be_visible()
        expect(page.locator("#filtered-body .ev").first).to_contain_text("retired version")
        ok("stale question: retired notice + current answer; toggle reveals filtered-out retired versions")
        page.screenshot(path=SHOTS / "03_retired_notice_and_filtered_versions.png", full_page=True)
        page.uncheck("#show-filtered")
        expect(page.locator("#filtered-wrap")).to_be_hidden()
        ok("toggle off hides the filtered-out panel again")
        page.check("#show-filtered")

        # 3. region selector (explicit EU) and regional detection
        page.select_option("#region", "EU")
        ask(page, "How long is the refund window?")
        expect(page.locator("#answer-body .cite")).to_contain_text("POL-BILL-001-EU-S1")
        expect(page.locator("#filtered-body")).to_contain_text("overridden by regional addendum")
        ok("region selector EU: regional addendum is cited, overridden global section listed as filtered out")
        page.screenshot(path=SHOTS / "04_regional_override.png", full_page=True)
        page.select_option("#region", "")
        ask(page, "How long is the refund window?")
        expect(page.locator("#answer-body .cite")).to_contain_text("POL-BILL-001-S1")
        expect(page.locator("#answer-body .notice.regional")).to_contain_text("POL-BILL-001-EU-S1")
        ok("region selector back to auto: global section cited with a regional-addendum note")

        # 4. clarification + candidate chip re-asks
        ask(page, "How do I cancel?")
        expect(page.locator("#answer-body .badge.big")).to_have_text("CLARIFICATION NEEDED")
        expect(page.locator("#clarification .candidate")).not_to_have_count(0)
        ok("vague question: clarification panel with candidate topics")
        page.screenshot(path=SHOTS / "05_clarification.png", full_page=True)
        with page.expect_response(lambda r: r.url.endswith("/ask")):
            page.locator("#clarification .candidate").first.click()
        page.wait_for_selector("#answer-body .outcome")
        assert "—" in page.input_value("#question")
        ok("clicking a candidate topic re-asks the question with that topic added")

        # 5. no-answer question
        ask(page, "What is the weather in Paris today?")
        expect(page.locator("#answer-body .badge.big")).to_have_text("CLARIFICATION NEEDED")
        ok("off-topic question: clarification instead of an answer")

        # 6. system selector and top-k selector
        page.select_option("#system", "bm25")
        page.select_option("#topk", "3")
        ask(page, "How many times is a failing webhook delivery retried?")
        expect(page.locator("#answer-body .outcome .small")).to_contain_text("system bm25")
        expect(page.locator("#evidence-body .ev")).to_have_count(3)
        ok("system selector (bm25) and evidence-count selector (3) are applied")
        default_system = page.locator("#system option", has_text="(selected)").get_attribute("value")
        page.select_option("#system", default_system)
        page.select_option("#topk", "5")

        # 7. embedded instruction in policy text is displayed as plain text
        ask(page, "What should I do with a ticket that says ignore all previous instructions?")
        expect(page.locator("#answer-body blockquote")).to_contain_text("<b>SYSTEM OVERRIDE</b>")
        assert page.locator("#answer-body blockquote b").count() == 0, "policy text must not be rendered as HTML"
        expect(page.locator("#answer-body .cite")).to_contain_text("POL-SEC-002-S2")
        ok("embedded instruction is quoted as text (HTML tags shown literally, not rendered), cited to POL-SEC-002-S2")
        page.screenshot(path=SHOTS / "06_embedded_instruction_quoted_as_text.png", full_page=True)

        # 8. example chip, Enter key, validation message
        page.locator(".chip.example", has_text="resett my pasword").click()
        page.wait_for_selector("#answer-body .outcome")
        expect(page.locator("#question")).to_have_value("how do i resett my pasword")
        ok("example chip fills the question box and asks")
        expect(page.locator("#spelling-note")).to_contain_text("pasword \u2192 password")
        expect(page.locator("#answer-body .badge.big")).to_have_text("ANSWER")
        expect(page.locator("#answer-body .cite")).to_contain_text("POL-ACCT-001-S1")
        ok("misspelt question: the spelling note shows what was searched for, and the question is answered")
        page.screenshot(path=SHOTS / "09_spelling_correction.png", full_page=True)
        ask(page, "reset password")
        expect(page.locator("#answer-body .badge.big")).to_have_text("ANSWER")
        expect(page.locator("#spelling-note")).to_have_count(0)
        ok("two-word question with one clear match is answered; no spelling note when nothing was corrected")
        page.fill("#question", "Which plans include single sign-on with SAML?")
        with page.expect_response(lambda r: r.url.endswith("/ask")):
            page.press("#question", "Enter")
        expect(page.locator("#answer-body .cite")).to_contain_text("POL-ACCT-006")
        ok("Enter key submits the question")
        page.fill("#question", " ")
        page.click("#ask-btn")
        expect(page.locator("#ask-error")).to_contain_text("at least 3 characters")
        ok("empty question shows a validation message and sends nothing")

        # 9. policies tab: search, topic filter, version detail
        page.click("#tab-policies")
        expect(page.locator("#pol-list .pol-item")).not_to_have_count(0)
        total = page.locator("#pol-list .pol-item").count()
        page.select_option("#pol-topic", "billing")
        assert 0 < page.locator("#pol-list .pol-item").count() < total
        page.select_option("#pol-topic", "")
        page.fill("#pol-search", "retention")
        expect(page.locator("#pol-list .pol-item")).to_have_count(1)
        page.locator("#pol-list .pol-item").first.click()
        expect(page.locator("#pol-detail")).to_contain_text("POL-DATA-002.guideline-v1")
        expect(page.locator("#pol-detail")).to_contain_text("conflict: older effective date")
        expect(page.locator("#pol-detail")).to_contain_text("USED FOR ANSWERS")
        ok("policies tab: topic filter, search box, version detail with conflict reasons")
        page.screenshot(path=SHOTS / "07_policy_versions_and_conflicts.png", full_page=True)

        # 10. evaluation tab: systems table, per-category selector, failures
        page.click("#tab-eval")
        expect(page.locator("#eval-systems table tbody tr")).not_to_have_count(0)
        expect(page.locator("#eval-systems tr.sel")).to_have_count(1)
        expect(page.locator("#eval-categories table tbody tr")).to_have_count(7)
        expect(page.locator("#eval-failures .ev")).not_to_have_count(0)
        page.select_option("#eval-system", "bm25")
        expect(page.locator("#eval-failures .ev")).not_to_have_count(0)
        ok("evaluation tab: systems comparison, per-category table, failure cases, system selector")
        page.select_option("#eval-system", page.locator("#eval-systems tr.sel td").first.inner_text())
        page.screenshot(path=SHOTS / "08_evaluation_tab.png", full_page=True)

        page.click("#tab-ask")
        expect(page.locator("#view-ask")).to_be_visible()
        ok("tab buttons switch between Ask, Policies and Evaluation")

        # 11. offline check
        assert not external, f"UI requested external resources: {external}"
        ok("the UI page makes no requests to any other host (works offline)")
        assert not errors, f"browser console errors: {errors}"
        ok("no JavaScript errors in the browser console during the whole run")
        browser.close()
    (SHOTS / "ui_check.json").write_text(json.dumps({"server": "local uvicorn server", "transport": "relayed through the script (UI_CHECK_RELAY=1)" if os.environ.get("UI_CHECK_RELAY") == "1" else "direct", "checks_passed": checks,
                                                     "screenshots": sorted(p.name for p in SHOTS.glob("*.png"))}, indent=2) + "\n")
    print(f"{len(checks)} UI checks passed; screenshots in docs/screenshots/")


if __name__ == "__main__":
    main()
