"""Smoke-test Learn and Library on a developer server with Playwright Chromium."""
import argparse

from playwright.sync_api import expect, sync_playwright


def check(server):
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        # Exercise the editor without allowing project files to be written.
        page.route("**/api/tutorials", lambda route: route.abort())
        page.goto(server)
        active = page.locator("#tabs .stab.active .stab-title")
        expect(active).to_be_visible()
        page.click("#btn-learn")
        page.click('#learn [data-lesson="ring-resonator"] .learn-row-t')
        expect(active).to_contain_text("Ring resonators and coupling")
        slide = page.locator("#learn .ls-title")
        expect(slide).to_have_text("What is a ring resonator?")
        expect(page.locator("#canvas .spot-ring").first).to_be_visible()
        page.click("#learn .ls-next")
        expect(slide).to_have_text("Spectrum of a ring")
        expect(page.locator("#learn .ls-quiz")).to_be_visible()
        with page.expect_response("**/api/run", timeout=60000) as run:
            page.click("#learn .ls-act.run")
        assert run.value.json()["ok"]
        expect(page.locator("#history-run")).to_have_text("History (1)")
        page.click("#history-run")
        page.keyboard.press("ArrowRight")
        page.keyboard.press("Escape")
        expect(slide).to_have_text("Spectrum of a ring")
        page.click("#learn .ls-present")
        expect(page.locator("#rail")).to_be_hidden()
        expect(page.locator("#run-actions")).to_be_hidden()
        page.click("#learn .ls-present")
        page.click("#learn .ls-prev")
        expect(slide).to_have_text("What is a ring resonator?")
        page.click("#learn .ls-edit")
        expect(page.locator("#learn .lx-title")).to_have_value("What is a ring resonator?")
        page.click("#learn .ls-edit")
        page.click("#learn .ls-back")
        page.hover('#learn [data-lesson="ring-resonator"]')
        page.click('#learn [data-edit="ring-resonator"]')
        expect(page.locator("#learn .le-title")).to_have_value("What is a ring resonator?")
        page.click('#learn [data-do="close"]')
        page.click("#btn-library")
        card = page.locator(".gallery .gal-card")
        lab = page.locator(".gallery .lab-card")
        expect(lab).to_have_count(3)
        expect(card.first).to_be_visible()
        page.fill(".gallery input", "55_sky130_miller")
        expect(card).to_have_count(1)
        expect(lab).to_have_count(0)
        card.click()
        expect(active).to_have_text("Two-stage Miller op amp (SKY130)")
        page.keyboard.press("e")
        page.fill(".gallery input", "32_ring")
        page.click('.gallery [data-lesson="ring-resonator"]')
        expect(slide).to_have_text("What is a ring resonator?")
        page.click("#learn .ls-back")
        page.keyboard.press("e")
        page.fill(".gallery input", "equalization reopening")
        expect(lab).to_have_count(1)
        lab.click()
        expect(page.locator("#eq-lab")).to_be_visible()
        page.click("#eq-lab .rl-close")
        page.click('#learn [data-lab^="58_"]')
        expect(page.locator("#lock-lab")).to_be_visible()
        page.click("#lock-lab .rl-close")
        page.click('[data-panel="parts"]')
        expect(page.locator("#palette-search")).to_be_visible()
        expect(page.locator("#learn")).to_be_hidden()
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://localhost:8642")
    check(parser.parse_args().server)
