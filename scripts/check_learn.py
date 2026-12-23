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
        page.click('[data-panel="learn"]')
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
        # paging with the keys leaves the selected part where it is
        x = page.evaluate("selectInsts(['LAS']); sheet.instances.LAS.x")
        page.keyboard.press("ArrowLeft")
        expect(slide).to_have_text("What is a ring resonator?")
        assert page.evaluate("sheet.instances.LAS.x") == x
        page.click("#learn .ls-edit")
        expect(page.locator("#learn .lx-title")).to_have_value("What is a ring resonator?")
        page.click("#learn .ls-edit")
        page.click("#learn .ls-back")
        page.hover('#learn [data-lesson="ring-resonator"]')
        page.click('#learn [data-edit="ring-resonator"]')
        expect(page.locator("#learn .le-title")).to_have_value("What is a ring resonator?")
        page.click('#learn [data-do="close"]')
        page.click('[data-panel="library"]')
        card = page.locator("#library .lib-card")
        expect(page.locator("#library .lab-card")).to_have_count(0)
        expect(card.first).to_be_visible()
        page.fill("#library-search", "55_sky130_miller")
        expect(card).to_have_count(1)
        card.click()
        expect(active).to_have_text("Two-stage Miller op amp (SKY130)")
        page.keyboard.press("e")
        page.fill("#library-search", "32_ring")
        page.click('#library [data-lesson="ring-resonator"]')
        expect(slide).to_have_text("What is a ring resonator?")
        page.click("#learn .ls-back")
        # the guided experiments come first in Learn
        assert page.evaluate("document.querySelector('#learn button').matches('.lab-card')")
        expect(page.locator("#learn .lab-card")).to_have_count(21)
        page.click('#learn [data-lab^="13_"]')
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
