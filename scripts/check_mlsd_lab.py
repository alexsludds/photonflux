"""Play the sequence detection lab from start to finish with Playwright."""
import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def check(server, shots=None):
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(server)
        page.click('[data-panel="library"]')
        page.locator("#library .lab-card", has_text="Beyond the DFE").click()
        box = page.locator("#mlsd-lab")
        expect(box).to_be_visible()
        say, following = box.locator(".rl-say"), box.locator(".rl-next")

        def shot(name):
            page.wait_for_timeout(200)
            if shots:
                page.screenshot(path=str(Path(shots) / f"{name}.png"))

        def slide(knob, value):
            """Move a slider with the keyboard until it reads ``value``."""
            field = box.locator(f'[data-knob="{knob}"]')
            key = "Home"
            for _ in range(22):
                field.locator("input").press(key)
                page.evaluate("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
                if field.locator("output").inner_text() == value:
                    return
                key = "ArrowRight"
            raise AssertionError(f"{knob} never reached {value}")

        def done():
            expect(say).to_have_class("rl-say met")

        expect(following).to_be_hidden()
        shot("1-start")
        slide("gbd", "14 GBd")
        page.get_by_role("button", name="Residual ISI").click()
        expect(say).to_contain_text("There is some")
        page.get_by_role("button", name="Noise enhancement in the FFE").click()
        done()
        shot("1-done")
        following.click()

        slide("keep", "40%")
        done()
        shot("2-done")
        following.click()

        slide("keep", "100%")
        page.get_by_role("button", name="Decision errors propagate").click()
        done()
        shot("3-done")
        following.click()

        slide("detector", "MLSD")
        done()
        shot("4-done")
        following.click()

        slide("memory", "3 symbols")
        expect(say).to_contain_text("almost nothing")
        slide("memory", "2 symbols")
        done()
        shot("5-done")
        following.click()

        slide("loss", "20 dB")
        slide("gbd", "14 GBd")                    # passes 12.5 and 13 GBd on the way
        done()
        shot("6-done")
        page.emulate_media(color_scheme="light")
        shot("6-light")
        page.emulate_media(color_scheme="dark")
        page.set_viewport_size({"width": 390, "height": 844})
        shot("6-phone")
        assert page.evaluate("document.querySelector('#mlsd-lab').scrollWidth") <= 390
        page.set_viewport_size({"width": 1440, "height": 900})

        # the editor solves the link at the lab's rate, with the DFE in place of MLSD
        box.locator(".rl-edit").click()
        expect(box).to_be_hidden()
        page.wait_for_selector("#run-status.ok", timeout=600000)
        assert page.evaluate("state.globals.baud") == 14e9
        shot("7-editor")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://localhost:8642")
    parser.add_argument("--shots", help="also save screenshots to this directory")
    args = parser.parse_args()
    check(args.server, args.shots)
