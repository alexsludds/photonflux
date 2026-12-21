"""Play the ring locking lab from start to finish with Playwright."""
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
        page.locator("#lab-list .lab-card", has_text="Keeping a ring").click()
        box = page.locator("#lock-lab")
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
            for _ in range(15):
                field.locator("input").press(key)
                page.evaluate("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
                if field.locator("output").inner_text() == value:
                    return
                key = "ArrowRight"
            raise AssertionError(f"{knob} never reached {value}")

        def done():
            expect(say).to_have_class("rl-say met")

        expect(following).to_be_hidden()
        slide("drift", "3 K")
        expect(say).to_contain_text("Keep warming")
        slide("drift", "5 K")
        done()
        shot("1-drift")
        following.click()

        shot("2-sweep")
        page.get_by_text("The heater is slow to respond").click()
        expect(say).to_contain_text("Not here")
        slide("mw", "0.5 mW")
        shot("2-low-power")
        page.get_by_text("The light itself heats the ring").click()
        done()
        following.click()

        shot("3-lagging")
        slide("gain", "0.2")
        expect(say).to_contain_text("It holds")
        slide("gain", "10")
        done()
        shot("3-unlocked")
        following.click()

        shot("4-dim")
        page.get_by_text("It is holding the wrong level").click()
        done()
        following.click()

        shot("5-start")
        slide("gain", "0.2")
        slide("dither", "±0.1 mW")
        done()
        shot("5-done")
        following.click()

        shot("6-start")
        slide("mode", "Chase the eye")
        slide("mode", "Both")
        slide("gain", "1")
        slide("dither", "±0.05 mW")
        done()
        shot("6-done")
        page.set_viewport_size({"width": 390, "height": 844})
        shot("6-phone")
        assert page.evaluate("document.querySelector('#lock-lab').scrollWidth") <= 390
        page.set_viewport_size({"width": 1440, "height": 900})

        # the ring opens as an ordinary circuit and settles where the lab left it
        want = page.evaluate("""() => { const r = llRun({ ...LL_CHAPTERS[5].start, mode: "both", gain: 1, dither: .05 });
            return llSelf(llOptics, r.pm[r.endAt], r.options.mw * (1 - r.options.dim)); }""")
        box.locator(".rl-edit").click()
        expect(box).to_be_hidden()
        page.wait_for_selector("#run-status:text('done')", timeout=600000)
        got = page.evaluate("lastResult.traces.find(t => t.name === 'dT').values.at(-1)")
        assert abs(got - want) < 0.05, f"the editor's ring runs {got} K warm, the lab's {want} K"
        shot("7-editor")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://localhost:8642")
    parser.add_argument("--shots", help="also save screenshots to this directory")
    args = parser.parse_args()
    check(args.server, args.shots)
